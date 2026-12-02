"""
Orquestador Principal End-to-End (run_pipeline.py)
Ejecuta:
1. Ingesta oficial BCRP API + SBS consumo calibrado macro + auditoría de continuidad
2. Ingeniería econométrica (ADF/KPSS, rezagos causales CCF <= 6m, VIF < 5.0)
3. Backtesting expansivo Leak-Free (Naive, AR(1), SARIMAX, VAR) + Hold-Out 2024
4. Motor de Stress Testing NIIF 9 / Basilea III + persistencia .joblib
5. Materialización DuckDB Dimensional Star Schema (sql/credit_risk_schema.sql)
6. Figuras 300 DPI + Dashboard HTML interactivo + Informe Técnico PDF (estilo PC3)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.ingestion import DataIngestionPipeline
from src.features import FeatureEngineeringPipeline
from src.models import TimeDimensionBacktester
from src.stress_engine import StressTester
from src.sql_warehouse import materialize_credit_risk_warehouse
from src.plotting import generate_all_figures
from src.html_dashboard_generator import generate_standalone_web_dashboard
from src.generate_pdf_report import CreditRiskPDFReportGenerator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CreditRiskPipeline")


def main() -> None:
    logger.info("=" * 80)
    logger.info("INICIANDO PIPELINE INTEGRAL DE STRESS TESTING CREDITICIO (NIIF 9 / BASILEA III)")
    logger.info("=" * 80)

    # 1. Ingesta y validación de continuidad
    ingestor = DataIngestionPipeline(raw_dir="data/raw")
    raw_df = ingestor.run(start_date_bcrp="2010-1", end_date_bcrp="2024-12", use_cache=True)

    # 2. Ingeniería econométrica (max_lags=6 para entrar al horizonte de 12 meses)
    feat_pipe = FeatureEngineeringPipeline()
    _, metadata = feat_pipe.run(vif_threshold=5.0, max_lags=6, save_artifacts=True)

    stationary_df = pd.read_csv(
        "data/processed/macro_npl_stationary.csv", index_col="date", parse_dates=True
    )

    # 3. Backtesting expansivo Leak-Free + Hold-Out Out-of-Time 2024 vs baselines
    backtester = TimeDimensionBacktester(min_train_periods=72, forecast_horizon=12, step_size=6)
    backtest_df = backtester.evaluate_models(stationary_df, max_lags=6)
    holdout_metrics_df, holdout_series_df = backtester.evaluate_holdout_2024(
        stationary_df, cutoff_date="2023-12-01", max_lags=6
    )

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    backtest_df.to_csv(out_dir / "backtest_results.csv", index=False)
    holdout_metrics_df.to_csv(out_dir / "holdout_2024_comparison.csv", index=False)
    holdout_series_df.to_csv(out_dir / "holdout_2024_series.csv", index=False)

    logger.info("\nBacktesting Expansivo Leak-Free:\n%s", backtest_df.to_string(index=False))
    logger.info("\nHold-Out Out-of-Time 2024:\n%s", holdout_metrics_df.to_string(index=False))

    # 4. Motor de Stress Testing NIIF 9 + Serialización
    tester = StressTester(use_cache=False)
    results_bundle = tester.run_all_scenarios(
        portfolio_size_mm=5000.0,
        lgd_pct=75.0,
        rwa_density_pct=100.0,
        current_cet1_ratio_pct=12.5,
        save_results=True,
    )

    # 5. Almacén Dimensional DuckDB
    sql_audit = materialize_credit_risk_warehouse(
        raw_df=raw_df,
        stationary_df=stationary_df,
        results_bundle=results_bundle,
        backtest_df=backtest_df,
        holdout_df=holdout_metrics_df,
        db_path="data/processed/credit_risk_dw.duckdb",
        schema_sql_path="sql/credit_risk_schema.sql",
    )

    # 6. Figuras 300 DPI + Dashboard HTML + Informe PDF PC3
    figure_paths = generate_all_figures(
        raw_df=raw_df,
        stationary_df=stationary_df,
        metadata=metadata,
        sarimax_wrapper=tester.sarimax_model,
        var_wrapper=tester.var_model,
        backtest_df=backtest_df,
        holdout_metrics_df=holdout_metrics_df,
        holdout_series_df=holdout_series_df,
        results_bundle=results_bundle,
        figures_dir="reports/figures",
    )

    html_path = generate_standalone_web_dashboard(
        output_path=Path("reports/dashboard_stress_testing_riesgo_credito.html")
    )

    pdf_gen = CreditRiskPDFReportGenerator(
        output_path="reports/Informe_Tecnico_Credit_Risk_Stress_Testing.pdf"
    )
    pdf_path = pdf_gen.build_report(
        metadata=metadata,
        sarimax_wrapper=tester.sarimax_model,
        var_wrapper=tester.var_model,
        backtest_df=backtest_df,
        holdout_df=holdout_metrics_df,
        results_bundle=results_bundle,
        sql_audit=sql_audit,
        figure_paths=figure_paths,
    )

    logger.info("=" * 80)
    logger.info("PIPELINE COMPLETADO EXITOSAMENTE | Dashboard: %s | PDF: %s", html_path, pdf_path)
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
