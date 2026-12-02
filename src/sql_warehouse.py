"""
Almacén Dimensional Analítico en DuckDB (src/sql_warehouse.py)
Materializa dimensiones macroeconómicas, hechos de morosidad/NIIF 9 y vistas SQL
de gobernanza out-of-sample e impacto regulatorio Basilea III.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import duckdb
import pandas as pd

from src.stress_engine import DEFAULT_SCENARIOS

logger = logging.getLogger(__name__)


def _classify_regime(ts: pd.Timestamp) -> str:
    if pd.Timestamp("2020-03-01") <= ts <= pd.Timestamp("2021-12-01"):
        return "Pandemia COVID-19 / Reactivación"
    if ts >= pd.Timestamp("2022-01-01"):
        return "Ciclo Inflacionario y Ajuste BCRP"
    return "Régimen Pre-Pandemia"


def build_dim_fecha(raw_df: pd.DataFrame, traj_dates: pd.DatetimeIndex) -> pd.DataFrame:
    all_dates = pd.DatetimeIndex(sorted(set(raw_df.index).union(set(traj_dates))))
    return pd.DataFrame({
        "DATE_KEY": all_dates.date,
        "ANIO": all_dates.year,
        "MES": all_dates.month,
        "TRIMESTRE": all_dates.quarter,
        "PERIODO_YYYYMM": [dt.strftime("%Y%m") for dt in all_dates],
        "REGIMEN_MACRO": [_classify_regime(dt) for dt in all_dates],
    })


def build_dim_escenario() -> pd.DataFrame:
    order_map = {"base": 1, "adverse_moderate": 2, "adverse_severe": 3}
    rows = []
    for sc_id, sc in DEFAULT_SCENARIOS.items():
        rows.append({
            "ESCENARIO_ID": sc_id,
            "NOMBRE_ESCENARIO": sc.name,
            "GDP_GROWTH_YOY_META": float(sc.gdp_growth_yoy),
            "INFLACION_12M_META": float(sc.inflation_12m),
            "TASA_BCRP_DELTA_BPS": float(sc.policy_rate_change_bps),
            "FX_DEPRECIACION_PCT": float(sc.fx_depreciation_pct),
            "SEVERIDAD_ORDEN": order_map.get(sc_id, 99),
        })
    return pd.DataFrame(rows)


def materialize_credit_risk_warehouse(
    raw_df: pd.DataFrame,
    stationary_df: pd.DataFrame,
    results_bundle: Dict[str, Any],
    backtest_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    db_path: str = "data/processed/credit_risk_dw.duckdb",
    schema_sql_path: str = "sql/credit_risk_schema.sql",
) -> Dict[str, Any]:
    """
    Crea y puebla el Data Warehouse dimensional DuckDB verificando SQL reproducible.
    """
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    traj_dict = results_bundle["trajectories"]
    traj_dates = pd.to_datetime(list(traj_dict.keys()))

    dim_fecha = build_dim_fecha(raw_df, traj_dates)
    dim_escenario = build_dim_escenario()

    # Fact histórico panel macro
    stat_merge = stationary_df[
        [c for c in ["npl_diff", "gdp_growth_yoy", "policy_rate_diff", "inflation_diff", "fx_depreciation_mom"]
         if c in stationary_df.columns]
    ]
    merged_hist = raw_df.join(stat_merge, how="left")
    fact_panel = pd.DataFrame({
        "DATE_KEY": merged_hist.index.date,
        "NPL_CONSUMER": merged_hist["npl_consumer"].astype(float),
        "GDP_INDEX": merged_hist["gdp_index"].astype(float),
        "POLICY_RATE": merged_hist["policy_rate"].astype(float),
        "INFLATION_12M": merged_hist["inflation_12m"].astype(float),
        "FX_RATE": merged_hist["fx_rate"].astype(float),
        "GDP_GROWTH_YOY": merged_hist.get("gdp_growth_yoy"),
        "NPL_DIFF": merged_hist.get("npl_diff"),
        "POLICY_RATE_DIFF": merged_hist.get("policy_rate_diff"),
        "INFLATION_DIFF": merged_hist.get("inflation_diff"),
        "FX_DEPRECIATION_MOM": merged_hist.get("fx_depreciation_mom"),
    })

    # Fact proyecciones NIIF 9
    impact_by_name = {imp["scenario_name"]: imp for imp in results_bundle["impact_summary"]}
    port_mm = float(results_bundle.get("portfolio_size_mm", 5000.0))
    lgd_pct = float(results_bundle.get("lgd_pct", 75.0))
    rwa_pct = float(results_bundle.get("rwa_density_pct", 100.0))
    initial_npl = float(results_bundle["initial_npl_pct"])
    cet1_0 = float(results_bundle.get("current_cet1_ratio_pct", 12.5))

    proj_rows = []
    sorted_dates = sorted(traj_dict.keys())
    for sc_id, sc in DEFAULT_SCENARIOS.items():
        imp_ref = impact_by_name.get(sc.name, {})
        for h_idx, d_str in enumerate(sorted_dates, start=1):
            row_val = traj_dict[d_str]
            npl_h = float(row_val[f"{sc_id}_npl"])
            delta_bps_h = (npl_h - initial_npl) * 100.0
            add_prov_h = port_mm * ((npl_h - initial_npl) / 100.0) * (lgd_pct / 100.0)
            tot_prov_h = port_mm * (npl_h / 100.0) * (lgd_pct / 100.0)
            rwa_mm = max(port_mm * (rwa_pct / 100.0), 1e-6)
            cet1_hit_h = -(add_prov_h / rwa_mm) * 10000.0
            post_cet1_h = cet1_0 + cet1_hit_h / 100.0

            if h_idx == len(sorted_dates) and imp_ref:
                delta_bps_h = float(imp_ref["delta_npl_bps"])
                add_prov_h = float(imp_ref["additional_provisions_required_mm"])
                tot_prov_h = float(imp_ref["total_provisions_stressed_mm"])
                cet1_hit_h = float(imp_ref["capital_cet1_impact_bps"])
                post_cet1_h = float(imp_ref["post_stress_cet1_ratio_pct"])

            proj_rows.append({
                "ESCENARIO_ID": sc_id,
                "HORIZONTE_MES": h_idx,
                "DATE_KEY": pd.to_datetime(d_str).date(),
                "NPL_PROYECTADO": round(npl_h, 4),
                "NPL_CI_LOWER": float(row_val[f"{sc_id}_lower"]),
                "NPL_CI_UPPER": float(row_val[f"{sc_id}_upper"]),
                "PORTAFOLIO_MM": port_mm,
                "LGD_PCT": lgd_pct,
                "RWA_DENSITY_PCT": rwa_pct,
                "DELTA_NPL_BPS": round(delta_bps_h, 2),
                "PROVISIONES_ADICIONALES_MM": round(add_prov_h, 2),
                "PROVISIONES_TOTALES_MM": round(tot_prov_h, 2),
                "CET1_IMPACTO_BPS": round(cet1_hit_h, 2),
                "POST_STRESS_CET1_RATIO_PCT": round(post_cet1_h, 4),
            })
    fact_proj = pd.DataFrame(proj_rows)

    # Fact backtest modelos
    bt_rows = []
    for _, r in backtest_df.iterrows():
        bt_rows.append({
            "EVAL_TIPO": "EXPANDING_OOS",
            "MODELO": str(r["Modelo"]),
            "VENTANAS": int(r.get("Ventanas", 1)),
            "RMSE_PP": float(r["RMSE_pp"]),
            "MAE_PP": float(r["MAE_pp"]),
            "MAPE_NIVEL_PCT": float(r["MAPE_Nivel_pct"]),
            "PERDIDA_ASIM_2X": float(r["Perdida_Asim_2x"]),
            "THEIL_U_VS_NAIVE": float(r["Theil_U_vs_Naive"]),
            "DM_STAT_VS_NAIVE": float(r["DM_Stat_vs_Naive"]),
            "DM_PVAL_VS_NAIVE": float(r["DM_pval_vs_Naive"]),
        })
    for _, r in holdout_df.iterrows():
        bt_rows.append({
            "EVAL_TIPO": "HOLDOUT_2024",
            "MODELO": str(r["Modelo"]),
            "VENTANAS": 1,
            "RMSE_PP": float(r["RMSE_pp"]),
            "MAE_PP": float(r["MAE_pp"]),
            "MAPE_NIVEL_PCT": float(r["MAPE_Nivel_pct"]),
            "PERDIDA_ASIM_2X": float(r["Perdida_Asim_2x"]),
            "THEIL_U_VS_NAIVE": float(r["Theil_U_vs_Naive"]),
            "DM_STAT_VS_NAIVE": 0.0,
            "DM_PVAL_VS_NAIVE": float(r["DM_pval_vs_Naive"]),
        })
    fact_backtest = pd.DataFrame(bt_rows)

    con = duckdb.connect(str(db_file))
    try:
        con.register("_tmp_dim_fecha", dim_fecha)
        con.register("_tmp_dim_esc", dim_escenario)
        con.register("_tmp_fact_panel", fact_panel)
        con.register("_tmp_fact_proj", fact_proj)
        con.register("_tmp_fact_bt", fact_backtest)

        # Ejecutar DDL + Vistas desde el script SQL versionado (o crear tablas si hace falta)
        schema_file = Path(schema_sql_path)
        if schema_file.exists():
            ddl_text = schema_file.read_text(encoding="utf-8")
            # Reemplazar tablas vacías y cargar datos
            con.execute(ddl_text)

        con.execute("DELETE FROM DIM_FECHA_MACRO; INSERT INTO DIM_FECHA_MACRO SELECT * FROM _tmp_dim_fecha;")
        con.execute("DELETE FROM DIM_ESCENARIO_ESTRES; INSERT INTO DIM_ESCENARIO_ESTRES SELECT * FROM _tmp_dim_esc;")
        con.execute("DELETE FROM FACT_PANEL_MACRO_NPL; INSERT INTO FACT_PANEL_MACRO_NPL SELECT * FROM _tmp_fact_panel;")
        con.execute("DELETE FROM FACT_PROYECCIONES_NIIF9; INSERT INTO FACT_PROYECCIONES_NIIF9 SELECT * FROM _tmp_fact_proj;")
        con.execute("DELETE FROM FACT_BACKTEST_MODELOS; INSERT INTO FACT_BACKTEST_MODELOS SELECT * FROM _tmp_fact_bt;")

        basel_view_df = con.execute("SELECT * FROM VW_RESUMEN_CAPITAL_BASILEA_III").df()
        bt_view_df = con.execute("SELECT * FROM VW_BACKTEST_OUT_OF_SAMPLE").df()
        counts = {
            "dim_fecha_macro": int(con.execute("SELECT COUNT(*) FROM DIM_FECHA_MACRO").fetchone()[0]),
            "dim_escenario_estres": int(con.execute("SELECT COUNT(*) FROM DIM_ESCENARIO_ESTRES").fetchone()[0]),
            "fact_panel_macro_npl": int(con.execute("SELECT COUNT(*) FROM FACT_PANEL_MACRO_NPL").fetchone()[0]),
            "fact_proyecciones_niif9": int(con.execute("SELECT COUNT(*) FROM FACT_PROYECCIONES_NIIF9").fetchone()[0]),
            "fact_backtest_modelos": int(con.execute("SELECT COUNT(*) FROM FACT_BACKTEST_MODELOS").fetchone()[0]),
        }
    finally:
        con.close()

    logger.info(f"DuckDB Warehouse materializado en {db_file} | Conteos: {counts}")
    return {
        "db_path": str(db_file),
        "table_counts": counts,
        "basel_summary": basel_view_df.to_dict(orient="records"),
        "backtest_sql_view": bt_view_df.to_dict(orient="records"),
    }
