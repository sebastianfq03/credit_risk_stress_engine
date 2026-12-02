import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import CCFLagSelector, FinancialTransformations
from src.ingestion import BCRPClient, SBSLoader
from src.models import diebold_mariano_test
from src.sql_warehouse import materialize_credit_risk_warehouse
from src.stress_engine import BalanceSheetImpactEngine, DEFAULT_SCENARIOS


def test_bcrp_api_failure_and_panel_validation(tmp_path):
    client = BCRPClient(cache_dir=tmp_path)
    with patch.object(client.session, "get", side_effect=requests.RequestException("BCRP timeout")):
        with pytest.raises(RuntimeError, match="No se pudo obtener datos"):
            client.fetch_series("PD04722MM", start_date="2024-1", end_date="2024-12", use_cache=False)

    dates = pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"])
    bad_df = pd.DataFrame({
        "gdp_index": [100.0, np.nan, np.nan, np.nan],
        "policy_rate": [5.0, 5.0, 5.0, 5.0],
        "inflation_12m": [3.0, 3.0, 3.0, 3.0],
        "fx_rate": [3.7, 3.7, 3.7, 3.7],
    }, index=dates)
    with pytest.raises(ValueError, match="nulos|continuidad|NaN|missing"):
        client.validate_macro_panel(bad_df)


def test_ccf_lag_selection_no_lookahead_and_apply():
    dates = pd.date_range("2015-01-01", periods=120, freq="MS")
    rng = np.random.default_rng(42)
    gdp = pd.Series(rng.normal(0.0, 1.0, 120), index=dates, name="gdp_growth_yoy")
    npl_diff = -0.05 * gdp.shift(3).fillna(0.0) + pd.Series(rng.normal(0.0, 0.01, 120), index=dates)
    npl_diff.name = "npl_diff"

    exog_df = pd.DataFrame({"gdp_growth_yoy": gdp}, index=dates)
    _, ccf_train = CCFLagSelector.build_optimal_lag_matrix(npl_diff.iloc[:90], exog_df.iloc[:90], max_lags=6)
    lag_k = ccf_train["gdp_growth_yoy"].optimal_lag
    assert 1 <= lag_k <= 6
    lagged = CCFLagSelector.apply_lag_map(exog_df, {"gdp_growth_yoy": lag_k})
    assert list(lagged.columns) == [f"gdp_growth_yoy_lag{lag_k}"]


def test_macro_calibrated_npl_and_adverse_stress_direction(tmp_path):
    dates = pd.date_range("2015-01-01", periods=120, freq="MS")
    rng = np.random.default_rng(7)
    macro = pd.DataFrame({
        "gdp_index": 150.0 + np.arange(120) * 0.4 + rng.normal(0.0, 0.5, 120),
        "policy_rate": 4.5 + np.sin(np.arange(120) / 12.0),
        "inflation_12m": 3.0 + np.cos(np.arange(120) / 10.0) * 0.8,
        "fx_rate": 3.5 + np.arange(120) * 0.002,
    }, index=dates)
    loader = SBSLoader(raw_dir=tmp_path)
    npl = loader.generate_macro_calibrated_npl(macro_df=macro, save_csv=False)
    assert len(npl) == 120
    assert npl.between(2.5, 8.5).all()

    dm_stat, dm_pval = diebold_mariano_test(
        np.array([3.5, 3.6, 3.7, 3.8, 3.9, 4.0]),
        np.array([3.51, 3.59, 3.71, 3.79, 3.91, 4.01]),
        np.array([3.1, 3.1, 3.1, 3.1, 3.1, 3.1]),
        h=1
    )
    assert dm_stat < 0
    assert 0.0 <= dm_pval <= 1.0


def test_balance_sheet_rwa_density_and_cet1_identity():
    traj = pd.Series([3.6, 3.9, 4.2, 4.5])
    imp = BalanceSheetImpactEngine.calculate_impact(
        scenario_name="Severo Test",
        npl_trajectory=traj,
        initial_npl_pct=3.5,
        portfolio_size_mm=5000.0,
        lgd_pct=75.0,
        rwa_density_pct=75.0,
        current_cet1_ratio_pct=12.5,
    )
    # delta_npl = 1.0% -> delta_defaulted = 50 MM -> add_prov = 37.5 MM
    # rwa = 5000 * 0.75 = 3750 MM -> cet1_hit = -37.5/3750 * 10000 = -100 bps -> post CET1 = 11.50%
    assert imp.delta_npl_bps == pytest.approx(100.0)
    assert imp.additional_provisions_required_mm == pytest.approx(37.5)
    assert imp.capital_cet1_impact_bps == pytest.approx(-100.0)
    assert imp.post_stress_cet1_ratio_pct == pytest.approx(11.5)


def test_duckdb_warehouse_materialization_and_sql_views(tmp_path):
    dates = pd.date_range("2023-01-01", periods=15, freq="MS")
    raw_df = pd.DataFrame({
        "npl_consumer": np.linspace(3.2, 3.6, 15),
        "gdp_index": np.linspace(160.0, 165.0, 15),
        "policy_rate": np.full(15, 5.5),
        "inflation_12m": np.full(15, 3.0),
        "fx_rate": np.full(15, 3.75),
    }, index=dates)
    stat_df = FinancialTransformations.apply_standard_macro_transformations(raw_df).dropna()
    fut_dates = pd.date_range("2024-04-01", periods=2, freq="MS")
    traj = {}
    for i, d in enumerate(fut_dates):
        traj[str(d.date())] = {
            "base_npl": 3.55 + i * 0.02, "base_lower": 3.2, "base_upper": 3.9,
            "adverse_moderate_npl": 4.0 + i * 0.1, "adverse_moderate_lower": 3.6, "adverse_moderate_upper": 4.4,
            "adverse_severe_npl": 4.5 + i * 0.2, "adverse_severe_lower": 4.0, "adverse_severe_upper": 5.0,
        }
    imp_list = [
        BalanceSheetImpactEngine.calculate_impact(sc.name, pd.Series([3.57 if k == "base" else (4.1 if k == "adverse_moderate" else 4.7)]), 3.5).__dict__
        for k, sc in DEFAULT_SCENARIOS.items()
    ]
    results_bundle = {
        "initial_npl_pct": 3.5, "portfolio_size_mm": 5000.0, "lgd_pct": 75.0,
        "rwa_density_pct": 100.0, "current_cet1_ratio_pct": 12.5,
        "impact_summary": imp_list, "trajectories": traj,
    }
    bt_df = pd.DataFrame([
        {"Modelo": "Naive (Random Walk)", "Ventanas": 4, "RMSE_pp": 0.4, "MAE_pp": 0.3, "MAPE_Nivel_pct": 8.0, "Perdida_Asim_2x": 0.5, "Theil_U_vs_Naive": 1.0, "DM_Stat_vs_Naive": 0.0, "DM_pval_vs_Naive": 1.0}
    ])
    ho_df = bt_df.copy()
    audit = materialize_credit_risk_warehouse(
        raw_df=raw_df,
        stationary_df=stat_df,
        results_bundle=results_bundle,
        backtest_df=bt_df,
        holdout_df=ho_df,
        db_path=str(tmp_path / "test_cr.duckdb"),
        schema_sql_path=str(ROOT_DIR / "sql/credit_risk_schema.sql"),
    )
    assert len(audit["basel_summary"]) == 3
    assert audit["table_counts"]["fact_proyecciones_niif9"] == 6
