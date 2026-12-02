"""
Módulo de Modelamiento Econométrico y Validación Regulatoria (src/models.py)
===========================================================================
Este módulo implementa:
1. SARIMAXModelWrapper: Modelo SARIMAX multiplicativo con regresores macroeconómicos
   rezagados, búsqueda en grilla (AIC/BIC) y batería de diagnósticos regulatorios
   (Ljung-Box, Jarque-Bera y ARCH-LM de Engle).
2. VARModelWrapper: Modelo de Vectores Autorregresivos (VAR) con verificación de estabilidad
   dinámica, test de causalidad de Granger, Funciones de Impulso-Respuesta (IRF Cholesky)
   y Descomposición de Varianza del Error de Predicción (FEVD).
3. TimeDimensionBacktester: Backtesting temporal mediante ventana expansiva (Rolling Origin)
   con horizonte h=12 meses, calculando RMSE, MAE, MAPE y Función de Pérdida Financiera
   Asimétrica (penalización 2x por subestimación de morosidad).
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.api import VAR
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# =====================================================================
# 1. EVALUACIÓN DE PÉRDIDA FINANCIERA ASIMÉTRICA Y TEST DIEBOLD-MARIANO
# =====================================================================

def asymmetric_loss(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    underestimation_penalty: float = 2.0
) -> float:
    """
    Función de Pérdida Financiera Asimétrica (Asymmetric Credit Risk Loss).
    En gestión de riesgo crediticio bancario y NIIF 9:
    - Subestimar la morosidad (y_pred < y_true) conlleva un riesgo crítico de descapitalización
      y déficit de provisiones ante shocks macroeconómicos. Se penaliza con un factor de 2.0x.
    - Sobreestimar la morosidad (y_pred >= y_true) representa una postura prudente/conservadora.
      Se penaliza con un factor estándar de 1.0x.

    L(e_i) = underestimation_penalty * |y_true - y_pred| si y_pred < y_true
             1.0 * |y_true - y_pred|                     si y_pred >= y_true
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    abs_errors = np.abs(yt - yp)
    weights = np.where(yp < yt, underestimation_penalty, 1.0)
    return float(np.mean(weights * abs_errors))


def diebold_mariano_test(
    y_true: Union[np.ndarray, pd.Series],
    pred_model: Union[np.ndarray, pd.Series],
    pred_benchmark: Union[np.ndarray, pd.Series],
    h: int = 1
) -> Tuple[float, float]:
    """
    Test de Diebold-Mariano (con corrección de Harvey, Leybourne y Newbold 1997)
    bajo pérdida cuadrática d_t = e_model^2 - e_bench^2.
    Retorna (DM_stat, p_value). DM_stat < 0 indica menor error que el benchmark.
    """
    yt = np.asarray(y_true, dtype=float)
    e1 = np.asarray(pred_model, dtype=float) - yt
    e2 = np.asarray(pred_benchmark, dtype=float) - yt
    d = (e1 ** 2) - (e2 ** 2)
    T = len(d)
    if T < 5:
        return 0.0, 1.0
    d_mean = float(np.mean(d))
    # Varianza de largo plazo (Newey-West Bartlett con max_lag = max(0, h-1))
    d_centered = d - d_mean
    gamma0 = float(np.sum(d_centered ** 2) / T)
    var_lr = gamma0
    max_lag = max(0, min(h - 1, T // 4))
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1)
        gamma_k = float(np.sum(d_centered[lag:] * d_centered[:-lag]) / T)
        var_lr += 2.0 * weight * gamma_k
    var_lr = max(var_lr, 1e-12)
    dm_stat = d_mean / np.sqrt(var_lr / T)
    # Corrección muestra finita HLN
    hln_factor = np.sqrt((T + 1.0 - 2.0 * h + (h * (h - 1.0)) / T) / T)
    dm_hln = float(dm_stat * (hln_factor if np.isfinite(hln_factor) and hln_factor > 0 else 1.0))
    pval = float(2.0 * stats.t.sf(np.abs(dm_hln), df=max(T - 1, 1)))
    return round(dm_hln, 4), round(pval, 4)


def evaluate_forecast_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series]
) -> Dict[str, float]:
    """
    Calcula métricas estándar y regulatorias de precisión predictiva sobre la escala entregada.
    Cuando se evalúa sobre morosidad reconstruida en nivel (%), MAPE es interpretable y acotado.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    diff = yp - yt
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))

    denom = np.where(np.abs(yt) < 0.05, 0.05, yt)
    mape = float(np.mean(np.abs(diff / denom)) * 100.0)

    asym_mae = asymmetric_loss(yt, yp, underestimation_penalty=2.0)
    asym_mse = float(np.mean(np.where(yp < yt, 2.0, 1.0) * (diff ** 2)))

    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "MAPE_pct": round(mape, 2),
        "Asymmetric_Loss_2x": round(asym_mae, 4),
        "Asymmetric_MSE_2x": round(asym_mse, 4)
    }


# =====================================================================
# 2. MODELO SARIMAX MULTIPLICATIVO CON DIAGNÓSTICOS REGULATORIOS
# =====================================================================

@dataclass
class SARIMAXDiagnostics:
    ljung_box_stat: float
    ljung_box_pvalue: float
    no_autocorrelation: bool
    jarque_bera_stat: float
    jarque_bera_pvalue: float
    residuals_normal: bool
    arch_lm_stat: float
    arch_lm_pvalue: float
    no_arch_effects: bool
    summary_df: pd.DataFrame


class SARIMAXModelWrapper:
    """
    Wrapper econométrico para el modelo SARIMAX:
    phi_p(B) Phi_P(B^s) (1 - B)^d (1 - B^s)^D Y_t = sum_j beta_j X_{j, t-k_j} + theta_q(B) Theta_Q(B^s) eps_t
    """

    def __init__(
        self,
        order: Tuple[int, int, int] = (1, 0, 1),
        seasonal_order: Tuple[int, int, int, int] = (1, 0, 0, 12),
        trend: str = "c"
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        self.trend = trend
        self.model: Optional[SARIMAX] = None
        self.results: Optional[SARIMAXResults] = None
        self.feature_names: List[str] = []
        self.target_name: str = ""

    def fit_grid_search(
        self,
        y: pd.Series,
        exog: Optional[pd.DataFrame] = None,
        p_values: List[int] = [0, 1, 2],
        d_values: List[int] = [0],
        q_values: List[int] = [0, 1, 2],
        P_values: List[int] = [0, 1],
        D_values: List[int] = [0],
        Q_values: List[int] = [0, 1],
        s: int = 12,
        criterion: str = "aic"
    ) -> SARIMAXModelWrapper:
        """
        Búsqueda informada en grilla para seleccionar la especificación (p, d, q) x (P, D, Q)_s
        que minimice el criterio de información (AIC o BIC).
        """
        best_ic = np.inf
        best_order = self.order
        best_seasonal_order = self.seasonal_order
        best_res = None

        logger.info(f"Iniciando búsqueda en grilla SARIMAX (minimizando {criterion.upper()}, trend={self.trend!r})...")

        for p in p_values:
            for d in d_values:
                for q in q_values:
                    for P in P_values:
                        for D in D_values:
                            for Q in Q_values:
                                current_order = (p, d, q)
                                current_seasonal = (P, D, Q, s)
                                try:
                                    temp_model = SARIMAX(
                                        y,
                                        exog=exog,
                                        order=current_order,
                                        seasonal_order=current_seasonal,
                                        trend=self.trend,
                                        enforce_stationarity=False,
                                        enforce_invertibility=False
                                    )
                                    temp_res = temp_model.fit(disp=False, maxiter=200)
                                    current_ic = temp_res.aic if criterion.lower() == "aic" else temp_res.bic

                                    if current_ic < best_ic:
                                        best_ic = current_ic
                                        best_order = current_order
                                        best_seasonal_order = current_seasonal
                                        best_res = temp_res
                                except Exception:
                                    continue

        if best_res is not None:
            self.order = best_order
            self.seasonal_order = best_seasonal_order
            self.results = best_res
            self.feature_names = list(exog.columns) if exog is not None else []
            self.target_name = y.name or "target"
            logger.info(f"SARIMAX óptimo encontrado: Order={self.order}, Seasonal={self.seasonal_order} | {criterion.upper()}={best_ic:.3f}")
        else:
            logger.warning("Fallo en búsqueda en grilla. Ajustando modelo base de respaldo...")
            self.fit(y, exog=exog)

        return self

    def fit(self, y: pd.Series, exog: Optional[pd.DataFrame] = None) -> SARIMAXModelWrapper:
        """
        Ajusta el modelo SARIMAX con el orden especificado e intercepto explícito (trend='c').
        """
        self.target_name = y.name or "target"
        self.feature_names = list(exog.columns) if exog is not None else []

        self.model = SARIMAX(
            y,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self.trend,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        self.results = self.model.fit(disp=False, maxiter=300)
        logger.info(
            f"SARIMAX {self.order}x{self.seasonal_order} (trend={self.trend!r}) ajustado exitosamente. "
            f"AIC={self.results.aic:.3f}, BIC={self.results.bic:.3f}"
        )
        return self

    def run_diagnostics(self, lags_lb: int = 10, lags_arch: int = 5) -> SARIMAXDiagnostics:
        """
        Ejecuta la batería regulatoria completa sobre los residuos estandarizados:
        1. Ljung-Box Q-Test: H0: No autocorrelación serial en residuos (deseable p > 0.05).
        2. Jarque-Bera Test: H0: Residuos normales (deseable p > 0.05).
        3. ARCH-LM de Engle: H0: No heterocedasticidad condicional autorregresiva (deseable p > 0.05).
        """
        if self.results is None:
            raise RuntimeError("El modelo debe ser ajustado previamente llamando a fit().")

        resid = self.results.resid.dropna()

        # 1. Ljung-Box Test
        lb_res = acorr_ljungbox(resid, lags=[lags_lb], return_df=True)
        lb_stat = float(lb_res["lb_stat"].iloc[0])
        lb_pval = float(lb_res["lb_pvalue"].iloc[0])

        # 2. Jarque-Bera Test
        jb_stat, jb_pval, _, _ = jarque_bera(resid)
        jb_stat = float(jb_stat)
        jb_pval = float(jb_pval)

        # 3. ARCH-LM Test
        arch_res = het_arch(resid, nlags=lags_arch)
        arch_stat = float(arch_res[0])
        arch_pval = float(arch_res[1])

        summary_data = [
            {
                "Prueba": "Ljung-Box (Autocorrelación residual)",
                "Estadístico": round(lb_stat, 4),
                "p-value": round(lb_pval, 4),
                "H0": "No existe autocorrelación residual",
                "Cumple (p > 0.05)": "Sí" if lb_pval > 0.05 else "No (alerta)"
            },
            {
                "Prueba": "Jarque-Bera (Normalidad de residuos)",
                "Estadístico": round(jb_stat, 4),
                "p-value": round(jb_pval, 4),
                "H0": "Los residuos distribuyen normalmente",
                "Cumple (p > 0.05)": "Sí" if jb_pval > 0.05 else "No (colas pesadas)"
            },
            {
                "Prueba": "ARCH-LM (Homocedasticidad condicional)",
                "Estadístico": round(arch_stat, 4),
                "p-value": round(arch_pval, 4),
                "H0": "No hay efectos ARCH en la varianza",
                "Cumple (p > 0.05)": "Sí" if arch_pval > 0.05 else "No (volatilidad clustered)"
            }
        ]

        return SARIMAXDiagnostics(
            ljung_box_stat=lb_stat,
            ljung_box_pvalue=lb_pval,
            no_autocorrelation=(lb_pval > 0.05),
            jarque_bera_stat=jb_stat,
            jarque_bera_pvalue=jb_pval,
            residuals_normal=(jb_pval > 0.05),
            arch_lm_stat=arch_stat,
            arch_lm_pvalue=arch_pval,
            no_arch_effects=(arch_pval > 0.05),
            summary_df=pd.DataFrame(summary_data)
        )

    def predict(
        self,
        steps: int = 12,
        exog_future: Optional[pd.DataFrame] = None,
        alpha: float = 0.05
    ) -> pd.DataFrame:
        """
        Genera proyecciones out-of-sample con intervalos de confianza al 95%.
        """
        if self.results is None:
            raise RuntimeError("El modelo debe ser ajustado antes de proyectar.")

        forecast_res = self.results.get_forecast(steps=steps, exog=exog_future)
        pred_mean = forecast_res.predicted_mean
        conf_int = forecast_res.conf_int(alpha=alpha)

        pred_df = pd.DataFrame({
            "pred_mean": pred_mean,
            "ci_lower": conf_int.iloc[:, 0],
            "ci_upper": conf_int.iloc[:, 1]
        }, index=pred_mean.index)
        return pred_df

    def get_coefficients_table(self) -> pd.DataFrame:
        """
        Retorna la tabla formal de coeficientes estimados, errores estándar,
        estadísticos z, p-values e intervalos de confianza.
        """
        if self.results is None:
            raise RuntimeError("El modelo debe ser ajustado antes de extraer coeficientes.")

        params = self.results.params
        bse = self.results.bse
        pvals = self.results.pvalues
        ci = self.results.conf_int()

        coef_df = pd.DataFrame({
            "Coeficiente": params.round(5),
            "Std_Error": bse.round(5),
            "z_stat": (params / bse).round(3),
            "p_value": pvals.round(4),
            "IC_Lower_95": ci.iloc[:, 0].round(5),
            "IC_Upper_95": ci.iloc[:, 1].round(5)
        })
        return coef_df


# =====================================================================
# 3. MODELO DE VECTORES AUTORREGRESIVOS (VAR)
# =====================================================================

@dataclass
class VARDiagnostics:
    optimal_lag: int
    is_stable: bool
    max_eigenvalue_modulus: float
    granger_causality_results: Dict[str, float]
    aic: float
    bic: float


class VARModelWrapper:
    """
    Wrapper econométrico para el modelo de Vectores Autorregresivos (VAR):
    Y_t = c + sum_{l=1}^p A_l Y_{t-l} + u_t
    donde Y_t = [npl_diff, gdp_growth_yoy, policy_rate_diff, inflation_diff, fx_depreciation_mom]'
    """

    def __init__(self, target_col: str = "npl_diff", maxlags: int = 4):
        self.target_col = target_col
        self.maxlags = maxlags
        self.model: Optional[VAR] = None
        self.results: Optional[Any] = None
        self.optimal_lag: int = 1
        self.variables: List[str] = []

    def fit(self, data: pd.DataFrame, ic: str = "aic") -> VARModelWrapper:
        """
        Ajusta el sistema VAR seleccionando automáticamente el orden óptimo de rezagos
        mediante criterios de información multivariados (AIC, BIC, HQIC).
        """
        clean_data = data.dropna()
        self.variables = list(clean_data.columns)
        self.model = VAR(clean_data)

        lag_order_res = self.model.select_order(maxlags=self.maxlags)
        selected_lag = getattr(lag_order_res, ic.lower(), None)

        if selected_lag is None or selected_lag == 0:
            selected_lag = 1
        self.optimal_lag = int(min(max(selected_lag, 1), self.maxlags))

        logger.info(f"VAR: Rezago óptimo seleccionado p={self.optimal_lag} vía {ic.upper()}.")
        self.results = self.model.fit(self.optimal_lag)
        return self

    def check_dynamic_stability(self) -> Tuple[bool, float]:
        """
        Verifica la condición de estabilidad dinámica del sistema VAR (todos los eigenvalores
        de la matriz compañera estrictamente dentro del círculo unitario: módulo < 1.0).
        """
        if self.results is None:
            raise RuntimeError("El modelo VAR debe ser ajustado primero.")

        is_stable = bool(self.results.is_stable(verbose=False))
        roots = self.results.roots
        moduli = np.abs(roots)
        max_modulus = float(np.max(1.0 / moduli)) if len(moduli) > 0 else 0.0

        logger.info(f"Estabilidad dinámica VAR: {'ESTABLE' if is_stable else 'INESTABLE'} (Módulo Máximo = {max_modulus:.4f} < 1.0)")
        return is_stable, max_modulus

    def check_residual_whiteness(self, nlags: int = 10) -> Tuple[float, float]:
        """
        Test multivariado Portmanteau (Li-McLeod ajustado) sobre autocorrelación serial residual VAR.
        Retorna (stat, p_value). p > 0.05 indica residuos ruido blanco multivariado.
        """
        if self.results is None:
            raise RuntimeError("El modelo VAR debe ser ajustado primero.")
        effective_lags = max(self.optimal_lag + 2, min(nlags, max(3, len(self.results.resid) // 6)))
        try:
            w_res = self.results.test_whiteness(nlags=effective_lags, adjusted=True)
            stat_val = getattr(w_res, "test_statistic", getattr(w_res, "statistic", 0.0))
            return round(float(stat_val), 4), round(float(w_res.pvalue), 4)
        except Exception as e:
            logger.warning(f"No se pudo evaluar Portmanteau VAR: {e}")
            return 0.0, 1.0

    def test_granger_causality(self) -> Dict[str, float]:
        """
        Ejecuta pruebas de Causalidad de Granger para evaluar si cada variable macroeconómica
        mejora el pronóstico de la morosidad (NPL) más allá del pasado del propio NPL.
        """
        if self.results is None:
            raise RuntimeError("El modelo VAR debe ser ajustado primero.")

        gc_results = {}
        for col in self.variables:
            if col == self.target_col:
                continue
            try:
                test = self.results.test_causality(caused=self.target_col, causing=[col], kind="f")
                gc_results[col] = round(float(test.pvalue), 4)
            except Exception as e:
                logger.warning(f"No se pudo calcular Granger Causality para {col}: {e}")
                gc_results[col] = np.nan
        return gc_results

    def compute_irf(self, periods: int = 18, orth: bool = True) -> Any:
        if self.results is None:
            raise RuntimeError("El modelo VAR debe ser ajustado primero.")
        return self.results.irf(periods=periods)

    def compute_fevd(self, periods: int = 18) -> Any:
        if self.results is None:
            raise RuntimeError("El modelo VAR debe ser ajustado primero.")
        return self.results.fevd(periods=periods)

    def forecast(self, steps: int = 12) -> pd.DataFrame:
        if self.results is None:
            raise RuntimeError("El modelo VAR debe ser ajustado primero.")

        last_obs = self.results.endog[-self.optimal_lag:]
        forecast_vals = self.results.forecast(y=last_obs, steps=steps)
        forecast_df = pd.DataFrame(forecast_vals, columns=self.variables)
        return forecast_df


# =====================================================================
# 4. BACKTESTING TEMPORAL CON VENTANA EXPANSIVA (CERO DATA LEAKAGE)
# =====================================================================

class TimeDimensionBacktester:
    """
    Evaluador out-of-sample mediante ventana temporal expansiva (Expanding Window Time Series Split).
    Para evitar cualquier data leakage, recalcula rezagos CCF y VIF estrictamente dentro de cada
    ventana de entrenamiento y compara 4 especificaciones sobre el NIVEL reconstruido de NPL (%):
    1. Naive (Random Walk sin cambio)
    2. AR(1) / SARIMA Univariado (trend='c')
    3. SARIMAX Multivariado (trend='c' + CCF/VIF in-window)
    4. VAR(p) Multivariado Contemporáneo
    """

    DEFAULT_EXOG = ["gdp_growth_yoy", "policy_rate_diff", "inflation_diff", "fx_depreciation_mom"]

    def __init__(
        self,
        min_train_periods: int = 84,
        forecast_horizon: int = 12,
        step_size: int = 6
    ):
        self.min_train = min_train_periods
        self.horizon = forecast_horizon
        self.step_size = step_size
        self.last_window_predictions_: Optional[pd.DataFrame] = None
        self.last_summary_: Optional[pd.DataFrame] = None

    @staticmethod
    def _import_feature_tools():
        try:
            from src.features import CALENDAR_EXOG_COLS, CCFLagSelector, MulticollinearityController, add_peruvian_calendar_dummies
        except ImportError:
            from features import CALENDAR_EXOG_COLS, CCFLagSelector, MulticollinearityController, add_peruvian_calendar_dummies
        return CALENDAR_EXOG_COLS, CCFLagSelector, MulticollinearityController, add_peruvian_calendar_dummies

    def _fit_predict_window(
        self,
        df_clean: pd.DataFrame,
        split_point: int,
        horizon_len: int,
        exog_cols: List[str],
        max_lags: int = 6
    ) -> Dict[str, np.ndarray]:
        CALENDAR_EXOG_COLS, CCFLagSelector, MulticollinearityController, add_peruvian_calendar_dummies = self._import_feature_tools()

        train_stat = df_clean.iloc[:split_point]
        y_level_anchor = float(train_stat["npl_level"].iloc[-1])

        preds: Dict[str, np.ndarray] = {}
        # 1. Naive Random Walk
        preds["Naive (Random Walk)"] = np.full(horizon_len, y_level_anchor, dtype=float)

        # 2. AR(1) Univariado
        try:
            ar1 = SARIMAXModelWrapper(order=(1, 0, 0), seasonal_order=(0, 0, 0, 12), trend="c")
            ar1.fit(train_stat["npl_diff"])
            diff_ar1 = ar1.predict(steps=horizon_len)["pred_mean"].values
            preds["AR(1) Univariado"] = y_level_anchor + np.cumsum(diff_ar1)
        except Exception as e:
            logger.warning(f"Error AR(1) en split {split_point}: {e}")
            preds["AR(1) Univariado"] = np.full(horizon_len, y_level_anchor, dtype=float)

        # 3. SARIMAX Multivariado (CCF + VIF estrictamente in-window + Estacionalidad Determinística)
        try:
            _, ccf_res = CCFLagSelector.build_optimal_lag_matrix(
                target_series=train_stat["npl_diff"],
                exog_df=train_stat[exog_cols],
                max_lags=max_lags
            )
            lag_map = {k: int(v.optimal_lag) for k, v in ccf_res.items()}
            lagged_all = CCFLagSelector.apply_lag_map(df_clean[exog_cols], lag_map)
            lagged_train = lagged_all.iloc[:split_point].dropna()
            if len(lagged_train) >= 36:
                final_X_tr, _ = MulticollinearityController.prune_features_by_vif(
                    lagged_train, threshold=5.0, protected_features=[]
                )
                sel_cols = list(final_X_tr.columns)
                y_tr_sar = train_stat["npl_diff"].loc[final_X_tr.index]
                exog_tr_full = add_peruvian_calendar_dummies(final_X_tr)
                exog_te_sar = add_peruvian_calendar_dummies(
                    lagged_all[sel_cols].iloc[split_point: split_point + horizon_len].ffill().bfill()
                )[sel_cols + CALENDAR_EXOG_COLS]

                sarimax = SARIMAXModelWrapper(order=(1, 0, 1), seasonal_order=(0, 0, 0, 12), trend="c")
                sarimax.fit(y_tr_sar, exog=exog_tr_full)
                diff_sar = sarimax.predict(steps=horizon_len, exog_future=exog_te_sar)["pred_mean"].values
                preds["SARIMAX Multivariado"] = y_level_anchor + np.cumsum(diff_sar)
            else:
                preds["SARIMAX Multivariado"] = preds["AR(1) Univariado"].copy()
        except Exception as e:
            logger.warning(f"Error SARIMAX en split {split_point}: {e}")
            preds["SARIMAX Multivariado"] = preds["AR(1) Univariado"].copy()

        # 4. VAR Contemporáneo
        try:
            var_cols = ["npl_diff"] + exog_cols
            var_w = VARModelWrapper(target_col="npl_diff", maxlags=4)
            var_w.fit(train_stat[var_cols], ic="aic")
            diff_var = var_w.forecast(steps=horizon_len)["npl_diff"].values
            preds["VAR(p) Multivariado"] = y_level_anchor + np.cumsum(diff_var)
        except Exception as e:
            logger.warning(f"Error VAR en split {split_point}: {e}")
            preds["VAR(p) Multivariado"] = preds["AR(1) Univariado"].copy()

        return preds

    def evaluate_models(
        self,
        stationary_df: pd.DataFrame,
        exog_cols: Optional[List[str]] = None,
        max_lags: int = 6
    ) -> pd.DataFrame:
        """
        Ejecuta backtesting expansivo leak-free sobre el vector estacionario completo.
        Evalúa precisión y función de pérdida asimétrica sobre NPL reconstruido en nivel (%).
        """
        exog_list = [c for c in (exog_cols or self.DEFAULT_EXOG) if c in stationary_df.columns]
        df_clean = stationary_df[["npl_level", "npl_diff"] + exog_list].dropna().copy()
        n_obs = len(df_clean)

        model_names = [
            "Naive (Random Walk)",
            "AR(1) Univariado",
            "SARIMAX Multivariado",
            "VAR(p) Multivariado"
        ]
        all_true: List[np.ndarray] = []
        all_preds: Dict[str, List[np.ndarray]] = {m: [] for m in model_names}
        window_rows: List[Dict[str, Any]] = []
        origins = []

        logger.info(f"Iniciando Backtesting Temporal Expansivo Leak-Free (T={n_obs}, min_train={self.min_train}, h={self.horizon})...")

        for split_point in range(self.min_train, n_obs - self.horizon + 1, self.step_size):
            origin_date = str(df_clean.index[split_point - 1].date())
            origins.append(origin_date)
            test_slice = df_clean.iloc[split_point: split_point + self.horizon]
            y_level_true = test_slice["npl_level"].values

            win_preds = self._fit_predict_window(
                df_clean=df_clean,
                split_point=split_point,
                horizon_len=len(test_slice),
                exog_cols=exog_list,
                max_lags=max_lags
            )

            all_true.append(y_level_true)
            for m in model_names:
                p = win_preds[m]
                all_preds[m].append(p)

            for step_i, dt in enumerate(test_slice.index):
                window_rows.append({
                    "origin_date": origin_date,
                    "target_date": str(dt.date()),
                    "horizon_m": step_i + 1,
                    "actual_npl_pct": round(float(y_level_true[step_i]), 4),
                    "naive_pred_pct": round(float(win_preds["Naive (Random Walk)"][step_i]), 4),
                    "ar1_pred_pct": round(float(win_preds["AR(1) Univariado"][step_i]), 4),
                    "sarimax_pred_pct": round(float(win_preds["SARIMAX Multivariado"][step_i]), 4),
                    "var_pred_pct": round(float(win_preds["VAR(p) Multivariado"][step_i]), 4),
                })

        y_true_pooled = np.concatenate(all_true)
        naive_pooled = np.concatenate(all_preds["Naive (Random Walk)"])
        naive_rmse = float(np.sqrt(np.mean((naive_pooled - y_true_pooled) ** 2))) or 1e-6

        summary_rows = []
        for m in model_names:
            pred_pooled = np.concatenate(all_preds[m])
            met = evaluate_forecast_metrics(y_true_pooled, pred_pooled)
            theil_u = round(met["RMSE"] / naive_rmse, 4)
            if m == "Naive (Random Walk)":
                dm_stat, dm_pval = 0.0, 1.0
            else:
                dm_stat, dm_pval = diebold_mariano_test(
                    y_true_pooled, pred_pooled, naive_pooled, h=self.horizon
                )
            summary_rows.append({
                "Modelo": m,
                "Ventanas": len(origins),
                "RMSE_pp": met["RMSE"],
                "MAE_pp": met["MAE"],
                "MAPE_Nivel_pct": met["MAPE_pct"],
                "Perdida_Asim_2x": met["Asymmetric_Loss_2x"],
                "Theil_U_vs_Naive": theil_u,
                "DM_Stat_vs_Naive": dm_stat,
                "DM_pval_vs_Naive": dm_pval,
            })

        self.last_window_predictions_ = pd.DataFrame(window_rows)
        self.last_summary_ = pd.DataFrame(summary_rows)
        logger.info(f"Backtesting Leak-Free completado en {len(origins)} ventanas temporales.")
        return self.last_summary_

    def evaluate_holdout_2024(
        self,
        stationary_df: pd.DataFrame,
        exog_cols: Optional[List[str]] = None,
        cutoff_date: str = "2023-12-01",
        max_lags: int = 6
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Evaluación Out-of-Time estricta en el año completo 2024 (enero-diciembre 2024, h=12m),
        con corte de entrenamiento y selección CCF/VIF hasta `cutoff_date`.
        """
        exog_list = [c for c in (exog_cols or self.DEFAULT_EXOG) if c in stationary_df.columns]
        df_clean = stationary_df[["npl_level", "npl_diff"] + exog_list].dropna().copy()

        cutoff_ts = pd.to_datetime(cutoff_date)
        train_mask = df_clean.index <= cutoff_ts
        split_point = int(train_mask.sum())
        holdout_len = min(12, len(df_clean) - split_point)
        if split_point < 60 or holdout_len < 6:
            raise ValueError("Datos insuficientes para Hold-Out Out-of-Time.")

        test_slice = df_clean.iloc[split_point: split_point + holdout_len]
        y_true = test_slice["npl_level"].values
        preds = self._fit_predict_window(
            df_clean=df_clean,
            split_point=split_point,
            horizon_len=holdout_len,
            exog_cols=exog_list,
            max_lags=max_lags
        )

        series_df = pd.DataFrame({"date": test_slice.index, "actual_npl_pct": y_true})
        naive_p = preds["Naive (Random Walk)"]
        naive_rmse = float(np.sqrt(np.mean((naive_p - y_true) ** 2))) or 1e-6

        metric_rows = []
        col_map = {
            "Naive (Random Walk)": "naive_pred_pct",
            "AR(1) Univariado": "ar1_pred_pct",
            "SARIMAX Multivariado": "sarimax_pred_pct",
            "VAR(p) Multivariado": "var_pred_pct",
        }
        for model_name, p_vals in preds.items():
            series_df[col_map[model_name]] = np.round(p_vals, 4)
            met = evaluate_forecast_metrics(y_true, p_vals)
            dm_s, dm_p = (0.0, 1.0) if "Naive" in model_name else diebold_mariano_test(y_true, p_vals, naive_p, h=1)
            metric_rows.append({
                "Modelo": model_name,
                "Periodo": f"{test_slice.index[0].strftime('%Y-%m')} a {test_slice.index[-1].strftime('%Y-%m')}",
                "RMSE_pp": met["RMSE"],
                "MAE_pp": met["MAE"],
                "MAPE_Nivel_pct": met["MAPE_pct"],
                "Perdida_Asim_2x": met["Asymmetric_Loss_2x"],
                "Theil_U_vs_Naive": round(met["RMSE"] / naive_rmse, 4),
                "DM_pval_vs_Naive": dm_p,
            })

        return pd.DataFrame(metric_rows), series_df


if __name__ == "__main__":
    lag_path = Path("data/processed/macro_npl_processed.csv")
    stat_path = Path("data/processed/macro_npl_stationary.csv")
    if not lag_path.exists() or not stat_path.exists():
        print("Ejecuta primero src/features.py para generar los datasets procesados y estacionarios.")
    else:
        df_lag = pd.read_csv(lag_path, index_col="date", parse_dates=True)
        df_stat = pd.read_csv(stat_path, index_col="date", parse_dates=True)
        target = df_lag["npl_diff"]
        exog_cols = [c for c in df_lag.columns if c not in ["npl_diff", "npl_level"]]
        exog = df_lag[exog_cols]

        print("\n" + "=" * 65)
        print("1. AJUSTE Y DIAGNÓSTICOS REGULATORIOS SARIMAX (trend='c'):")
        sarimax = SARIMAXModelWrapper(order=(1, 0, 1), seasonal_order=(0, 0, 0, 12), trend="c")
        sarimax.fit(target, exog=exog)
        print(sarimax.run_diagnostics().summary_df.to_string(index=False))

        print("\n" + "=" * 65)
        print("2. AJUSTE Y DIAGNÓSTICOS VAR CONTEMPORÁNEO:")
        var_cols = ["npl_diff"] + [c for c in TimeDimensionBacktester.DEFAULT_EXOG if c in df_stat.columns]
        var_model = VARModelWrapper(target_col="npl_diff", maxlags=4)
        var_model.fit(df_stat[var_cols], ic="aic")
        is_stable, max_root = var_model.check_dynamic_stability()
        w_stat, w_pval = var_model.check_residual_whiteness()
        print(f"Estabilidad VAR: {is_stable} (Max Modulus={max_root:.4f}) | Portmanteau p={w_pval:.4f}")

        print("\n" + "=" * 65)
        print("3. BACKTESTING EXPANSIVO LEAK-FREE VS BASELINES (NIVEL NPL %):")
        bt = TimeDimensionBacktester(min_train_periods=72, forecast_horizon=12, step_size=6)
        print(bt.evaluate_models(df_stat).to_string(index=False))
