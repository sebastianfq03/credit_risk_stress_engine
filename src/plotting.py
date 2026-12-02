"""
Generador de Figuras Econométricas y Regulatorias a 300 DPI (src/plotting.py)
Produce gráficos consistentes y de calidad editorial para README e Informe PDF.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf

logger = logging.getLogger(__name__)

BURGUNDY = "#7A121D"
DARK_SLATE = "#1F2937"
STEEL_BLUE = "#2B5B84"
AMBER = "#B45309"
EMERALD = "#15803D"
LIGHT_GRAY = "#E5E7EB"


def _set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.8,
        "grid.color": "#E5E7EB",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.grid": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def generate_all_figures(
    raw_df: pd.DataFrame,
    stationary_df: pd.DataFrame,
    metadata: Dict[str, Any],
    sarimax_wrapper: Any,
    var_wrapper: Any,
    backtest_df: pd.DataFrame,
    holdout_metrics_df: pd.DataFrame,
    holdout_series_df: pd.DataFrame,
    results_bundle: Dict[str, Any],
    figures_dir: str = "reports/figures",
) -> Dict[str, str]:
    _set_style()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1. Historical Macro & NPL Panel
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), sharex=True)
    covid_start, covid_end = pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-01")
    panels = [
        (axes[0, 0], "npl_consumer", "Morosidad Cartera Consumo (%)", BURGUNDY),
        (axes[0, 1], "gdp_index", "PBI Real Mensual BCRP (Índice 2007=100)", STEEL_BLUE),
        (axes[1, 0], "policy_rate", "Tasa de Referencia BCRP (%)", AMBER),
        (axes[1, 1], "inflation_12m", "Inflación Interanual Lima Metrop. (%)", DARK_SLATE),
    ]
    for ax, col, title, color in panels:
        if col in raw_df.columns:
            ax.plot(raw_df.index, raw_df[col], color=color, lw=1.8)
            ax.axvspan(covid_start, covid_end, color="#FEE2E2", alpha=0.45, label="COVID-19")
            ax.set_title(title, fontsize=10, fontweight="bold", color=DARK_SLATE)
            ax.tick_params(labelsize=8.5)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Panel Histórico Macroeconómico y Riesgo Crediticio Perú (BCRP + Morosidad Consumo)", fontsize=12, fontweight="bold", color=BURGUNDY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p1 = out_dir / "fig01_historical_macro_npl.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    paths["historical"] = str(p1)

    # 2. CCF Optimal Lags & Stationary NPL Diff
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    sel_lags = metadata.get("selected_lags", {})
    names_lbl = {
        "gdp_growth_yoy": "PBI YoY",
        "policy_rate_diff": "Δ Tasa BCRP",
        "inflation_diff": "Δ Inflación",
        "fx_depreciation_mom": "Deprec. FX",
    }
    labels = [names_lbl.get(k, k) for k in sel_lags.keys()]
    corrs = [sel_lags[k]["correlation"] for k in sel_lags.keys()]
    lags = [sel_lags[k]["optimal_lag"] for k in sel_lags.keys()]
    bar_colors = [BURGUNDY if c > 0 else STEEL_BLUE for c in corrs]
    bars = ax1.bar(labels, corrs, color=bar_colors, width=0.55, edgecolor="black", linewidth=0.6)
    ax1.axhline(0, color="black", lw=0.8)
    bartlett = 1.96 / np.sqrt(max(len(stationary_df), 1))
    ax1.axhline(bartlett, color="#6B7280", ls="--", lw=1.0, label=f"IC 95% Bartlett (±{bartlett:.2f})")
    ax1.axhline(-bartlett, color="#6B7280", ls="--", lw=1.0)
    for b, k_lag, c_val in zip(bars, lags, corrs):
        y_pos = c_val + (0.07 if c_val >= 0 else -0.10)
        ax1.text(b.get_x() + b.get_width() / 2, y_pos, f"k*={k_lag}m\nr={c_val:+.2f}", ha="center", va="center", fontsize=8.2, fontweight="bold")
    min_c = min(corrs) if corrs else -0.5
    max_c = max(corrs) if corrs else 0.5
    ax1.set_ylim(min(-0.65, min_c - 0.25), max(0.55, max_c + 0.28))
    ax1.set_title("Rezagos Causales Óptimos CCF (0–6 meses) vs Δ Morosidad", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8)

    ax2.plot(stationary_df.index, stationary_df["npl_diff"], color=BURGUNDY, lw=1.2, label="Δ Morosidad (pp/mes)")
    ax2.axhline(stationary_df["npl_diff"].mean(), color=DARK_SLATE, ls="--", lw=1.0, label="Media estacionaria")
    ax2.set_title("Serie Diferenciada Estacionaria Δ NPL_t (I(1) -> I(0))", fontsize=10, fontweight="bold")
    ax2.tick_params(labelsize=8.5)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p2 = out_dir / "fig02_ccf_lags_stationarity.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    paths["ccf_stationarity"] = str(p2)

    # 3. Backtesting Expanding Window + Hold-Out 2024 vs Baselines
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    y_idx = np.arange(len(backtest_df))
    w = 0.36
    ax1.barh(y_idx - w / 2, backtest_df["RMSE_pp"], height=w, color=STEEL_BLUE, label="RMSE (pp)")
    ax1.barh(y_idx + w / 2, backtest_df["Perdida_Asim_2x"], height=w, color=BURGUNDY, label="Pérdida Asimétrica 2x")
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(backtest_df["Modelo"], fontsize=8.5)
    ax1.invert_yaxis()
    for i, (rmse_v, asym_v) in enumerate(zip(backtest_df["RMSE_pp"], backtest_df["Perdida_Asim_2x"])):
        ax1.text(rmse_v + 0.01, i - w / 2, f"{rmse_v:.3f}", va="center", fontsize=8)
        ax1.text(asym_v + 0.01, i + w / 2, f"{asym_v:.3f}", va="center", fontsize=8)
    ax1.set_title("Backtesting Expansivo Leak-Free (h=12m) vs Baselines", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)

    dt_ho = pd.to_datetime(holdout_series_df["date"])
    ax2.plot(dt_ho, holdout_series_df["actual_npl_pct"], color="black", lw=2.3, marker="o", ms=4, label="Observado")
    ax2.plot(dt_ho, holdout_series_df["naive_pred_pct"], color="#6B7280", ls=":", lw=1.6, label="Naive (Random Walk)")
    ax2.plot(dt_ho, holdout_series_df["ar1_pred_pct"], color=AMBER, ls="--", lw=1.6, label="AR(1) Univariado")
    ax2.plot(dt_ho, holdout_series_df["sarimax_pred_pct"], color=BURGUNDY, lw=2.2, label="SARIMAX (trend='c')")
    ax2.plot(dt_ho, holdout_series_df["var_pred_pct"], color=STEEL_BLUE, ls="-.", lw=1.8, label="VAR(p) Multivariado")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax2.set_ylabel("Morosidad Consumo (%)")
    ax2.set_title("Validación Out-of-Time Estricta (Hold-Out 2024)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.8, loc="best")
    fig.tight_layout()
    p3 = out_dir / "fig03_backtest_and_holdout2024.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    paths["backtest"] = str(p3)

    # 4. SARIMAX Residual Diagnostics
    resid = sarimax_wrapper.results.resid.dropna()
    std_resid = (resid - resid.mean()) / (resid.std() + 1e-8)
    diag = sarimax_wrapper.run_diagnostics()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.5))
    axes[0, 0].plot(std_resid.index, std_resid, color=STEEL_BLUE, lw=1.0)
    axes[0, 0].axhline(0, color="black", lw=0.8)
    axes[0, 0].axhline(2.0, color=BURGUNDY, ls="--", lw=0.8)
    axes[0, 0].axhline(-2.0, color=BURGUNDY, ls="--", lw=0.8)
    axes[0, 0].set_title("Residuos Estandarizados SARIMAX", fontsize=9.5, fontweight="bold")

    axes[0, 1].hist(std_resid, bins=22, density=True, color=STEEL_BLUE, alpha=0.65, edgecolor="white")
    xs = np.linspace(-4, 4, 200)
    axes[0, 1].plot(xs, stats.norm.pdf(xs), color=BURGUNDY, lw=1.8, label=f"N(0,1) | JB p={diag.jarque_bera_pvalue:.3f}")
    axes[0, 1].set_title("Distribución Residual vs Normal Estándar", fontsize=9.5, fontweight="bold")
    axes[0, 1].legend(fontsize=8)

    stats.probplot(std_resid, dist="norm", plot=axes[1, 0])
    axes[1, 0].get_lines()[0].set_color(STEEL_BLUE)
    axes[1, 0].get_lines()[0].set_markersize(3.5)
    axes[1, 0].get_lines()[1].set_color(BURGUNDY)
    axes[1, 0].set_title(f"Gráfico Cuantil-Cuantil (ARCH-LM p={diag.arch_lm_pvalue:.3f})", fontsize=9.5, fontweight="bold")

    plot_acf(std_resid, lags=18, ax=axes[1, 1], color=BURGUNDY, vlines_kwargs={"colors": STEEL_BLUE})
    axes[1, 1].set_title(f"ACF Residual (Ljung-Box Q p={diag.ljung_box_pvalue:.3f})", fontsize=9.5, fontweight="bold")
    fig.suptitle("Auditoría Regulatoria de Residuos del Modelo SARIMAX", fontsize=12, fontweight="bold", color=BURGUNDY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p4 = out_dir / "fig04_sarimax_diagnostics.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    paths["diagnostics"] = str(p4)

    # 5. Stress Fan Chart & VAR Orthogonalized IRF
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    hist_tail = raw_df["npl_consumer"].iloc[-24:]
    ax1.plot(hist_tail.index, hist_tail.values, color="black", lw=2.0, label="Histórico Real (24m)")

    traj_df = pd.DataFrame.from_dict(results_bundle["trajectories"], orient="index")
    traj_df.index = pd.to_datetime(traj_df.index)
    anchor_dt = hist_tail.index[-1]
    anchor_val = float(hist_tail.iloc[-1])

    for col_prefix, label, color, ls in [
        ("base", "Base (Consenso BCRP)", EMERALD, "-"),
        ("adverse_moderate", "Adverso Moderado (Estanflación)", AMBER, "--"),
        ("adverse_severe", "Adverso Severo (Recesión)", BURGUNDY, "-"),
    ]:
        xs = pd.DatetimeIndex([anchor_dt]).append(traj_df.index)
        ys = np.concatenate([[anchor_val], traj_df[f"{col_prefix}_npl"].values])
        ax1.plot(xs, ys, color=color, ls=ls, lw=2.2, marker="o", ms=3.5, label=label)
        if col_prefix == "adverse_severe":
            ax1.fill_between(
                traj_df.index,
                traj_df[f"{col_prefix}_lower"],
                traj_df[f"{col_prefix}_upper"],
                color=BURGUNDY, alpha=0.14, label="IC 95% Adverso Severo"
            )
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%y"))
    ax1.set_ylabel("Morosidad Consumo (%)")
    ax1.set_title("Proyección de Estrés a 12 Meses (Fan Chart SARIMAX)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.8, loc="upper left")

    irf_obj = var_wrapper.compute_irf(periods=12)
    npl_idx = var_wrapper.variables.index("npl_diff")
    hor = np.arange(13)
    for var_col, lbl, col in [
        ("gdp_growth_yoy", "Shock PBI (+1 D.E.)", STEEL_BLUE),
        ("policy_rate_diff", "Shock Δ Tasa BCRP (+1 D.E.)", AMBER),
        ("fx_depreciation_mom", "Shock Deprec. FX (+1 D.E.)", BURGUNDY),
    ]:
        if var_col in var_wrapper.variables:
            imp_idx = var_wrapper.variables.index(var_col)
            resp = irf_obj.orth_irfs[:, npl_idx, imp_idx]
            ax2.plot(hor, resp, lw=2.0, marker="s", ms=3.5, color=col, label=lbl)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlabel("Meses posteriores al shock")
    ax2.set_ylabel("Respuesta en Δ Morosidad (pp)")
    ax2.set_title("Funciones Impulso-Respuesta Ortogonalizadas (VAR Cholesky)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p5 = out_dir / "fig05_stress_fanchart_and_irf.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    paths["fanchart_irf"] = str(p5)

    # 6. NIIF 9 Provisions & CET1 Impact
    imp_df = pd.DataFrame(results_bundle["impact_summary"])
    short_names = [s.replace("Escenario ", "").replace(" (", "\n(") for s in imp_df["scenario_name"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = [EMERALD, AMBER, BURGUNDY][:len(imp_df)]

    b1 = ax1.bar(short_names, imp_df["additional_provisions_required_mm"], color=colors, width=0.52, edgecolor="black", linewidth=0.6)
    ax1.axhline(0, color="black", lw=0.8)
    y_vals1 = imp_df["additional_provisions_required_mm"].values
    ax1.set_ylim(min(y_vals1.min() - 10.0, -24.0), max(y_vals1.max() + 14.0, 38.0))
    for b, bps in zip(b1, imp_df["delta_npl_bps"]):
        val = b.get_height()
        offset = 1.6 if val >= 0 else -1.8
        ax1.text(b.get_x() + b.get_width() / 2, val + offset, f"S/ {val:+.1f} MM\n({bps:+.0f} bps)", ha="center", va="bottom" if val >= 0 else "top", fontsize=8.2, fontweight="bold")
    ax1.set_ylabel("Provisiones Adicionales NIIF 9 (S/ MM)")
    ax1.set_title("Impacto en Provisiones Adicionales (S/ Millones)", fontsize=10, fontweight="bold")

    b2 = ax2.bar(short_names, imp_df["post_stress_cet1_ratio_pct"], color=colors, width=0.52, edgecolor="black", linewidth=0.6)
    ax2.axhline(imp_df["current_cet1_ratio_pct"].iloc[0], color=DARK_SLATE, ls="--", lw=1.4, label=f"CET1 Inicial ({imp_df['current_cet1_ratio_pct'].iloc[0]:.2f}%)")
    ax2.axhline(10.0, color="#DC2626", ls=":", lw=1.4, label="Límite Global Basilea/SBS (10.0%)")
    ax2.set_ylim(min(9.2, imp_df["post_stress_cet1_ratio_pct"].min() - 1.0), imp_df["post_stress_cet1_ratio_pct"].max() + 1.35)
    for b, hit in zip(b2, imp_df["capital_cet1_impact_bps"]):
        val = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.14, f"{val:.2f}%\n({hit:+.1f} bps)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_ylabel("Ratio CET1 Post-Estrés (%)")
    ax2.set_title("Solvencia Regulatoria CET1 Post-Estrés (Basilea III)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    p6 = out_dir / "fig06_niif9_capital_impact.png"
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    paths["capital_impact"] = str(p6)

    logger.info("6 figuras econométricas exportadas a 300 DPI en %s", out_dir)
    return paths
