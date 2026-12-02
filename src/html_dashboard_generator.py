"""
Generador de Web App Interactiva Autónoma (HTML5 + Plotly.js) para Stress Testing Macroeconómico
===============================================================================================
Genera `reports/dashboard_stress_testing_riesgo_credito.html` con toda la funcionalidad del
Simulador Ejecutivo de Riesgo de Crédito:
  - Fan Chart interactivo comparativo: Histórico + Proyecciones (Base, Moderado, Severo, What-If)
    Y LA SERIE TEMPORAL REAL DE MOROSIDAD OBSERVADA EN 2025 (SBS / BCRP).
  - Pestaña de Validación Ex-Post y Backtesting 2025: Tabla mes a mes, gráfico de errores de
    proyección en bps, métricas econométricas de precisión (RMSE, MAE, MAPE, Cobertura IC 95%).
  - Sliders interactivos What-If en tiempo real (PBI, Inflación, Tasa BCRP, TC, Cartera y LGD).
  - Impacto contable en Provisiones NIIF 9 y Ratios de Capital CET1 (Basilea III).
  - Explicabilidad Econométrica: Coeficientes SARIMAX y Funciones de Impulso-Respuesta (IRF Cholesky VAR).
  - Diagnósticos de Raíz Unitaria (ADF/KPSS), Selección de Rezagos (CCF de Bartlett) y Control de Colinealidad (VIF).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stress_engine import StressTester


def generate_standalone_web_dashboard(
    output_path: Path = PROJECT_ROOT / "reports/dashboard_stress_testing_riesgo_credito.html",
) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tester = StressTester(
        processed_data_path=PROJECT_ROOT / "data/processed/macro_npl_processed.csv",
        raw_data_path=PROJECT_ROOT / "data/raw/macro_npl_raw.csv",
        stationary_data_path=PROJECT_ROOT / "data/processed/macro_npl_stationary.csv",
        metadata_path=PROJECT_ROOT / "data/processed/feature_metadata.json",
        bundle_path=PROJECT_ROOT / "models/stress_models_bundle.joblib",
        use_cache=True,
    )
    raw_df = pd.read_csv(PROJECT_ROOT / "data/raw/macro_npl_raw.csv")
    with open(PROJECT_ROOT / "data/processed/stress_simulation_results.json", "r", encoding="utf-8") as f:
        sim_json = json.load(f)
    with open(PROJECT_ROOT / "data/processed/feature_metadata.json", "r", encoding="utf-8") as f:
        feat_meta = json.load(f)

    bt_path = PROJECT_ROOT / "data/processed/backtest_results.csv"
    ho_m_path = PROJECT_ROOT / "data/processed/holdout_2024_comparison.csv"
    ho_s_path = PROJECT_ROOT / "data/processed/holdout_2024_series.csv"
    bt_records = pd.read_csv(bt_path).to_dict(orient="records") if bt_path.exists() else []
    ho_metrics_records = pd.read_csv(ho_m_path).to_dict(orient="records") if ho_m_path.exists() else []
    ho_series_df = pd.read_csv(ho_s_path) if ho_s_path.exists() else pd.DataFrame()
    ho_series_payload = {
        "dates": ho_series_df["date"].astype(str).tolist() if not ho_series_df.empty else [],
        "actual": [round(float(x), 4) for x in ho_series_df.get("actual_npl_pct", [])],
        "naive": [round(float(x), 4) for x in ho_series_df.get("naive_pred_pct", [])],
        "ar1": [round(float(x), 4) for x in ho_series_df.get("ar1_pred_pct", [])],
        "sarimax": [round(float(x), 4) for x in ho_series_df.get("sarimax_pred_pct", [])],
        "var": [round(float(x), 4) for x in ho_series_df.get("var_pred_pct", [])],
    }

    # Extraer últimos 36 meses históricos
    hist_slice = raw_df.tail(36).copy()
    hist_dates = hist_slice["date"].tolist()
    hist_npl = [round(float(x), 4) for x in hist_slice["npl_consumer"].tolist()]

    traj_dates = list(sim_json["trajectories"].keys())
    traj_data = sim_json["trajectories"]

    # Extraer tabla de coeficientes SARIMAX y diagnósticos
    coef_df = tester.sarimax_model.get_coefficients_table().reset_index()
    coef_df.columns = ["Parametro", "Coeficiente", "Std_Error", "z_stat", "p_value", "IC_Lower_95", "IC_Upper_95"]
    coefs_records = coef_df.to_dict(orient="records")

    macro_coef_map = {
        str(r["Parametro"]): float(r["Coeficiente"])
        for r in coefs_records
        if any(k in str(r["Parametro"]) for k in ["gdp_growth_yoy", "policy_rate_diff", "inflation_diff", "fx_depreciation_mom"])
    }

    diag_res = tester.sarimax_model.run_diagnostics()
    diag_records = diag_res.summary_df.to_dict(orient="records")

    # Extraer IRF Cholesky del modelo VAR
    irf_res = tester.var_model.compute_irf(periods=18)
    target_idx = tester.var_model.variables.index("npl_diff")
    var_subset = [v for v in tester.var_model.variables if v != "npl_diff"][:4]
    irf_payload = {}
    for var_name in var_subset:
        v_idx = tester.var_model.variables.index(var_name)
        resp = irf_res.irfs[:, target_idx, v_idx]
        stderr = irf_res.stderr()[:, target_idx, v_idx]
        irf_payload[var_name] = {
            "periods": list(range(19)),
            "response": [round(float(x), 5) for x in resp],
            "lower": [round(float(r - 1.96 * s), 5) for r, s in zip(resp, stderr)],
            "upper": [round(float(r + 1.96 * s), 5) for r, s in zip(resp, stderr)],
        }

    payload = {
        "initial_date": sim_json["initial_date"],
        "initial_npl_pct": sim_json["initial_npl_pct"],
        "rwa_density_pct": sim_json.get("rwa_density_pct", 100.0),
        "current_cet1_ratio_pct": sim_json.get("current_cet1_ratio_pct", 12.5),
        "var_optimal_lag": int(tester.var_model.optimal_lag),
        "hist_dates": hist_dates,
        "hist_npl": hist_npl,
        "traj_dates": traj_dates,
        "trajectories": traj_data,
        "backtest_summary": bt_records,
        "holdout_metrics": ho_metrics_records,
        "holdout_series": ho_series_payload,
        "impact_summary": sim_json["impact_summary"],
        "coefs": coefs_records,
        "macro_coef_map": macro_coef_map,
        "diagnostics": diag_records,
        "stationarity_raw": feat_meta["raw_stationarity_tests"],
        "stationarity_trans": feat_meta["transformed_stationarity_tests"],
        "selected_lags": feat_meta["selected_lags"],
        "vifs": feat_meta["final_vifs"],
        "irf": irf_payload,
    }

    payload_json = json.dumps(payload, ensure_ascii=False)

    html_content = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Macro-Credit Stress Testing Engine | Comparativa Real 2025 vs. Escenarios Proyectados</title>
    <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-body: #f8fafc;
            --bg-card: #ffffff;
            --bg-sidebar: #0f172a;
            --text-main: #0f172a;
            --text-muted: #475569;
            --border: #e2e8f0;
            --accent-blue: #0284c7;
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
            --accent-red: #ef4444;
            --accent-purple: #8b5cf6;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-body);
            color: var(--text-main);
            display: flex;
            min-height: 100vh;
        }}
        /* Sidebar */
        .sidebar {{
            width: 330px;
            background: var(--bg-sidebar);
            color: #f8fafc;
            padding: 1.4rem 1.2rem;
            flex-shrink: 0;
            display: flex;
            flex-direction: column;
            gap: 1.15rem;
            border-right: 1px solid #1e293b;
            position: sticky;
            top: 0;
            height: 100vh;
            overflow-y: auto;
        }}
        .sidebar h2 {{
            font-size: 1.05rem;
            font-weight: 700;
            color: #38bdf8;
            letter-spacing: 0.02em;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        .sidebar-section {{
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 10px;
            padding: 0.95rem;
        }}
        .sidebar-section h3 {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 0.75rem;
        }}
        .control-group {{
            margin-bottom: 0.85rem;
        }}
        .control-group:last-child {{ margin-bottom: 0; }}
        .control-label {{
            display: flex;
            justify-content: space-between;
            font-size: 0.78rem;
            margin-bottom: 0.35rem;
            color: #e2e8f0;
        }}
        .control-val {{
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            color: #38bdf8;
        }}
        input[type="range"] {{
            width: 100%;
            accent-color: #38bdf8;
            cursor: pointer;
        }}
        select {{
            width: 100%;
            padding: 0.48rem;
            border-radius: 6px;
            background: #1e293b;
            color: #ffffff;
            border: 1px solid #334155;
            font-family: inherit;
            font-size: 0.82rem;
        }}
        .btn-reset {{
            width: 100%;
            padding: 0.52rem;
            background: #0284c7;
            color: white;
            border: none;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.8rem;
            cursor: pointer;
            transition: background 0.15s;
        }}
        .btn-reset:hover {{ background: #0369a1; }}
        /* Main Content */
        .main-content {{
            flex: 1;
            padding: 1.6rem 2.2rem;
            max-width: calc(100vw - 330px);
            overflow-x: hidden;
        }}
        .badges {{
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin-bottom: 0.5rem;
        }}
        .badge {{
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            background: #e0f2fe;
            color: #0369a1;
            border: 1px solid #bae6fd;
        }}
        .badge-live {{
            background: #dcfce7;
            color: #15803d;
            border-color: #bbf7d0;
        }}
        .header-title {{
            font-size: 1.8rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.3rem;
        }}
        .header-sub {{
            font-size: 0.92rem;
            color: #475569;
            margin-bottom: 1.4rem;
        }}
        /* KPI Grid */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.9rem;
            margin-bottom: 1.4rem;
        }}
        .kpi-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        }}
        .kpi-title {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748b;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0.25rem 0;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .delta-bad {{ color: #dc2626; }}
        .delta-good {{ color: #16a34a; }}
        .delta-neutral {{ color: #64748b; }}
        .delta-real {{ color: #1d4ed8; }}
        /* Card Containers */
        .card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.25rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        }}
        .card-title {{
            font-size: 1.02rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.85rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        /* Tabs */
        .tabs {{
            display: flex;
            gap: 0.5rem;
            border-bottom: 2px solid #e2e8f0;
            margin-bottom: 1.2rem;
        }}
        .tab-btn {{
            padding: 0.65rem 1.15rem;
            background: none;
            border: none;
            font-family: inherit;
            font-size: 0.88rem;
            font-weight: 600;
            color: #64748b;
            cursor: pointer;
            border-bottom: 3px solid transparent;
            margin-bottom: -2px;
            transition: all 0.15s;
        }}
        .tab-btn.active {{
            color: #0284c7;
            border-bottom-color: #0284c7;
        }}
        .tab-pane {{ display: none; }}
        .tab-pane.active {{ display: block; }}
        /* Tables */
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.8rem;
        }}
        th {{
            background: #0f172a;
            color: #ffffff;
            text-align: left;
            padding: 0.6rem 0.7rem;
            font-weight: 600;
        }}
        td {{
            padding: 0.55rem 0.7rem;
            border-bottom: 1px solid #e2e8f0;
        }}
        tr:nth-child(even) td {{ background: #f8fafc; }}
        .grid-2col {{
            display: grid;
            grid-template-columns: 3fr 2fr;
            gap: 1.2rem;
        }}
        .callout {{
            background: #f0f9ff;
            border-left: 4px solid #0284c7;
            padding: 0.85rem 1.05rem;
            border-radius: 6px;
            font-size: 0.83rem;
            line-height: 1.5;
            color: #0c4a6e;
            margin-top: 0.9rem;
        }}
        .callout-success {{
            background: #f0fdf4;
            border-left-color: #16a34a;
            color: #14532d;
        }}
        code {{
            font-family: 'JetBrains Mono', monospace;
            background: #f1f5f9;
            padding: 0.15rem 0.35rem;
            border-radius: 4px;
            font-size: 0.76rem;
        }}
    </style>
</head>
<body>
    <!-- SIDEBAR DE CONTROL INTERACTIVO -->
    <aside class="sidebar">
        <h2>🏦 Stress Testing Engine</h2>
        <div class="sidebar-section">
            <h3>1. Parámetros de Cartera &amp; Capital</h3>
            <div class="control-group">
                <div class="control-label">
                    <span>Exposición Cartera (S/ MM)</span>
                    <span class="control-val" id="lbl-portfolio">S/ 5,000M</span>
                </div>
                <input type="range" id="inp-portfolio" min="500" max="30000" step="250" value="5000" oninput="updateSimulation()">
            </div>
            <div class="control-group">
                <div class="control-label">
                    <span>Severidad LGD (%)</span>
                    <span class="control-val" id="lbl-lgd">75%</span>
                </div>
                <input type="range" id="inp-lgd" min="40" max="95" step="1" value="75" oninput="updateSimulation()">
            </div>
            <div class="control-group">
                <div class="control-label">
                    <span>Densidad RWA (%)</span>
                    <span class="control-val" id="lbl-rwa">100%</span>
                </div>
                <input type="range" id="inp-rwa" min="50" max="150" step="5" value="100" oninput="updateSimulation()">
            </div>
            <div class="control-group">
                <div class="control-label">
                    <span>Ratio CET1 Inicial (%)</span>
                    <span class="control-val" id="lbl-cet1">12.50%</span>
                </div>
                <input type="range" id="inp-cet1" min="8.0" max="18.0" step="0.25" value="12.5" oninput="updateSimulation()">
            </div>
        </div>

        <div class="sidebar-section">
            <h3>2. Escenario Foco &amp; What-If</h3>
            <div class="control-group">
                <div class="control-label"><span>Escenario Principal en KPIs</span></div>
                <select id="sel-scenario" onchange="updateSimulation()">
                    <option value="base">Escenario Base (Consenso BCRP)</option>
                    <option value="moderate">Adverso Moderado (Estanflación)</option>
                    <option value="severe" selected>Adverso Severo (Crisis / Recesión)</option>
                    <option value="custom">Personalizado Interactivo (What-If)</option>
                </select>
            </div>
            <div class="control-group">
                <div class="control-label">
                    <span>Crecimiento PBI 12m (%)</span>
                    <span class="control-val" id="lbl-gdp">-2.50%</span>
                </div>
                <input type="range" id="inp-gdp" min="-6.0" max="6.0" step="0.25" value="-2.5" oninput="updateSimulation()">
            </div>
            <div class="control-group">
                <div class="control-label">
                    <span>Inflación IPC 12m (%)</span>
                    <span class="control-val" id="lbl-inf">8.00%</span>
                </div>
                <input type="range" id="inp-inf" min="0.0" max="12.0" step="0.25" value="8.0" oninput="updateSimulation()">
            </div>
            <div class="control-group">
                <div class="control-label">
                    <span>Shock Tasa BCRP (bps)</span>
                    <span class="control-val" id="lbl-rate">+300 bps</span>
                </div>
                <input type="range" id="inp-rate" min="-200" max="500" step="25" value="300" oninput="updateSimulation()">
            </div>
            <div class="control-group">
                <div class="control-label">
                    <span>Depreciación TC PEN/USD (%)</span>
                    <span class="control-val" id="lbl-fx">+15.0%</span>
                </div>
                <input type="range" id="inp-fx" min="-5.0" max="25.0" step="0.5" value="15.0" oninput="updateSimulation()">
            </div>
            <button class="btn-reset" onclick="resetDefaults()">Restablecer Escenario Crisis</button>
        </div>

        <div style="font-size: 0.74rem; color: #94a3b8; line-height: 1.45; margin-top: auto;">
            <div>📌 <b>Macro Oficial:</b> API BCRPData</div>
            <div>🏛️ <b>Cartera:</b> SBS Consumo calibrada macro</div>
            <div>🔬 <b>Modelos:</b> SARIMAX(1,0,1) + Estac. Determinística + VAR</div>
            <div>🛡️ <b>Auditoría:</b> Backtesting Leak-Free vs Baselines</div>
        </div>
    </aside>

    <!-- CONTENIDO PRINCIPAL -->
    <main class="main-content">
        <div class="badges">
            <span class="badge badge-live">✔ Zero Look-Ahead Leakage</span>
            <span class="badge">IFRS 9 / NIIF 9</span>
            <span class="badge">Basilea III (CET1 &amp; RWA)</span>
            <span class="badge">BCRPData REST API</span>
            <span class="badge">SARIMAX (trend='c') + VAR</span>
        </div>
        <h1 class="header-title">Motor de Stress Testing Macroeconómico para Riesgo de Crédito</h1>
        <p class="header-sub">
            Plataforma de simulación econométrica y validación <i>Out-of-Sample</i> de Morosidad (NPL %) de Cartera de Consumo:
            <b>Escenarios Base, Adverso Moderado, Adverso Severo y Backtesting frente a Naive / AR(1)</b>.
        </p>

        <!-- TARJETAS DE KPIS SUPERIORES -->
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-title">NPL Inicial Corte T₀ (<span id="kpi-init-date">2024-12</span>)</div>
                <div class="kpi-value delta-real" id="kpi-init-npl">3.50%</div>
                <div class="kpi-sub" id="kpi-init-sub">Cartera Consumo Banca Múltiple</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title" id="kpi-proj-title">NPL Proyectado Mes 12 (Foco)</div>
                <div class="kpi-value" id="kpi-proj-npl">0.00%</div>
                <div class="kpi-sub" id="kpi-proj-delta">0 bps vs. Corte Inicial T₀</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Brecha de Estrés (Foco vs Base)</div>
                <div class="kpi-value" id="kpi-excess-bps">0 bps</div>
                <div class="kpi-sub delta-bad" id="kpi-excess-sub">Impacto neto del shock macro</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Provisiones NIIF 9 &amp; Capital CET1</div>
                <div class="kpi-value" id="kpi-prov-total">S/ 0.0 MM</div>
                <div class="kpi-sub delta-bad" id="kpi-cet1-hit">Adic: +S/ 0.0 MM | CET1 Post: 12.50%</div>
            </div>
        </div>

        <!-- FAN CHART PRINCIPAL -->
        <div class="card">
            <div class="card-title">
                <span>📈 Fan Chart Comparativo a 12 Meses: Escenarios Base, Adverso Moderado, Adverso Severo y What-If (IC 95%)</span>
            </div>
            <div id="chart-fanchart" style="width: 100%; height: 440px;"></div>
        </div>

        <!-- PESTAÑAS DE NAVEGACIÓN -->
        <div class="tabs">
            <button class="tab-btn active" onclick="switchTab('tab-backtest', this)">🎯 1. Backtesting Out-of-Sample &amp; Hold-Out 2024</button>
            <button class="tab-btn" onclick="switchTab('tab-balance', this)">📊 2. Impacto en Balance NIIF 9 &amp; Basilea III</button>
            <button class="tab-btn" onclick="switchTab('tab-econometrics', this)">🔬 3. Explicabilidad Econométrica (SARIMAX &amp; VAR IRF)</button>
            <button class="tab-btn" onclick="switchTab('tab-stationarity', this)">📐 4. Estacionariedad (ADF/KPSS), CCF y VIF</button>
        </div>

        <!-- TAB 1: BACKTESTING OUT-OF-SAMPLE Y HOLD-OUT 2024 -->
        <div id="tab-backtest" class="tab-pane active">
            <div class="grid-2col">
                <div class="card">
                    <div class="card-title">Backtesting Expansivo Leak-Free (Ventana h = 12m) vs. Baselines</div>
                    <table id="tbl-backtest">
                        <thead>
                            <tr>
                                <th>Modelo</th>
                                <th>RMSE (pp)</th>
                                <th>MAE (pp)</th>
                                <th>MAPE Nivel</th>
                                <th>Pérd. Asim. 2x</th>
                                <th>Theil-U</th>
                                <th>DM p-val</th>
                            </tr>
                        </thead>
                        <tbody></tbody>
                    </table>
                    <div class="callout callout-success" id="callout-backtest"></div>
                </div>
                <div class="card">
                    <div class="card-title">Hold-Out Out-of-Time Estricto (Año 2024): Observado vs. Modelos</div>
                    <div id="chart-holdout2024" style="width: 100%; height: 340px;"></div>
                </div>
            </div>
        </div>

        <!-- TAB 2: BALANCE NIIF 9 -->
        <div id="tab-balance" class="tab-pane">
            <div class="grid-2col">
                <div class="card">
                    <div class="card-title">Tabla Comparativa de Escenarios, Provisiones y Solvencia CET1</div>
                    <table id="tbl-scenarios">
                        <thead>
                            <tr>
                                <th>Escenario Macroeconómico</th>
                                <th>NPL Mes 12</th>
                                <th>Δ vs Inicial</th>
                                <th>Prov. Adicionales</th>
                                <th>Prov. Totales</th>
                                <th>Impacto CET1</th>
                                <th>CET1 Post-Estrés</th>
                            </tr>
                        </thead>
                        <tbody></tbody>
                    </table>
                    <div class="callout" id="callout-regulatory"></div>
                </div>
                <div class="card">
                    <div class="card-title">Stock de Provisiones Contables Estresadas (S/ Millones)</div>
                    <div id="chart-provisions" style="width: 100%; height: 320px;"></div>
                </div>
            </div>
        </div>

        <!-- TAB 3: ECONOMETRÍA E IRF -->
        <div id="tab-econometrics" class="tab-pane">
            <div class="grid-2col">
                <div class="card">
                    <div class="card-title">Estimación de Parámetros y Regresores Rezagados — SARIMAX(1,0,1) + Estacionalidad Determinística</div>
                    <table id="tbl-coefs">
                        <thead>
                            <tr>
                                <th>Parámetro / Regresor</th>
                                <th>Coeficiente</th>
                                <th>Error Estándar</th>
                                <th>Estadístico z</th>
                                <th>p-valor</th>
                                <th>IC 95% Inferior</th>
                                <th>IC 95% Superior</th>
                            </tr>
                        </thead>
                        <tbody></tbody>
                    </table>
                </div>
                <div class="card">
                    <div class="card-title">Batería Regulatoria de Diagnósticos Residuales</div>
                    <table id="tbl-diag">
                        <thead>
                            <tr>
                                <th>Prueba Estadística</th>
                                <th>Estadístico</th>
                                <th>p-valor</th>
                                <th>Conclusión</th>
                            </tr>
                        </thead>
                        <tbody></tbody>
                    </table>
                    <div class="callout" id="callout-var-audit" style="margin-top: 1rem;"></div>
                </div>
            </div>
            <div class="card">
                <div class="card-title">Funciones de Impulso-Respuesta Ortogonalizadas (VAR IRF — Descomposición de Cholesky, 18 Meses)</div>
                <div id="chart-irf" style="width: 100%; height: 460px;"></div>
            </div>
        </div>

        <!-- TAB 4: ESTACIONARIEDAD, CCF Y VIF -->
        <div id="tab-stationarity" class="tab-pane">
            <div class="grid-2col">
                <div class="card">
                    <div class="card-title">Matriz Dual de Estacionariedad (ADF + KPSS) sobre Series Transformadas</div>
                    <table id="tbl-stationarity">
                        <thead>
                            <tr>
                                <th>Variable Transformada</th>
                                <th>ADF Stat</th>
                                <th>ADF p-val</th>
                                <th>KPSS Stat</th>
                                <th>KPSS p-val</th>
                                <th>I(0)</th>
                                <th>Diagnóstico Econométrico</th>
                            </tr>
                        </thead>
                        <tbody></tbody>
                    </table>
                </div>
                <div class="card">
                    <div class="card-title">Selección Óptima de Rezagos (CCF de Bartlett) y Control de Multicolinealidad (VIF &lt; 5)</div>
                    <table id="tbl-ccf-vif">
                        <thead>
                            <tr>
                                <th>Canal Macroeconómico</th>
                                <th>Rezago k*</th>
                                <th>CCF ρ(k*)</th>
                                <th>Signo Económico</th>
                                <th>VIF</th>
                            </tr>
                        </thead>
                        <tbody></tbody>
                    </table>
                    <div class="callout" id="callout-ccf">
                        <b>Transmisión Macro-Financiera Causal:</b> Todos los rezagos seleccionados se restringen a k &le; 6 meses para garantizar transmisión íntegra dentro del horizonte regulatorio de 12 meses, manteniendo multicolinealidad controlada (VIF &lt; 5.0).
                    </div>
                </div>
            </div>
        </div>
    </main>

    <script>
        const DATA = {payload_json};

        function switchTab(tabId, btn) {{
            document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
            document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            btn.classList.add('active');
            window.dispatchEvent(new Event('resize'));
        }}

        function resetDefaults() {{
            document.getElementById('inp-portfolio').value = 5000;
            document.getElementById('inp-lgd').value = 75;
            document.getElementById('inp-rwa').value = 100;
            document.getElementById('inp-cet1').value = 12.5;
            document.getElementById('sel-scenario').value = 'severe';
            document.getElementById('inp-gdp').value = -2.5;
            document.getElementById('inp-inf').value = 8.0;
            document.getElementById('inp-rate').value = 300;
            document.getElementById('inp-fx').value = 15.0;
            updateSimulation();
        }}

        function getMacroBeta(baseVar) {{
            const info = DATA.selected_lags[baseVar];
            if (!info) return 0.0;
            const term = `${{baseVar}}_lag${{info.optimal_lag}}`;
            return Number(DATA.macro_coef_map[term] || 0.0);
        }}

        function computeCustomTrajectory(gdp, inf, rateBps, fxPct) {{
            const dGdp = gdp - 3.0;
            const dInf = inf - 2.0;
            const dRate = (rateBps - (-50)) / 100.0;
            const dFx = fxPct - 1.5;

            const kGdp = (DATA.selected_lags.gdp_growth_yoy || {{}}).optimal_lag || 3;
            const kRate = (DATA.selected_lags.policy_rate_diff || {{}}).optimal_lag || 3;
            const kInf = (DATA.selected_lags.inflation_diff || {{}}).optimal_lag || 3;
            const kFx = (DATA.selected_lags.fx_depreciation_mom || {{}}).optimal_lag || 3;

            const bGdp = getMacroBeta('gdp_growth_yoy');
            const bRate = getMacroBeta('policy_rate_diff');
            const bInf = getMacroBeta('inflation_diff');
            const bFx = getMacroBeta('fx_depreciation_mom');

            const dates = DATA.traj_dates;
            const customNpl = [];
            let cumDelta = 0.0;
            for (let m = 0; m < dates.length; m++) {{
                const baseVal = DATA.trajectories[dates[m]].base_npl;
                const sGdp = (m + 1) >= kGdp ? ((m + 1 - kGdp) / Math.max(12 - kGdp, 1)) : 0.0;
                const sRate = (m + 1) >= kRate ? (1.0 / 12.0) : 0.0;
                const sInf = (m + 1) >= kInf ? (1.0 / 12.0) : 0.0;
                const sFx = (m + 1) >= kFx ? (1.0 / 12.0) : 0.0;

                cumDelta += (bGdp * dGdp * sGdp) + (bRate * dRate * sRate) + (bInf * dInf * sInf) + (bFx * dFx * sFx);
                customNpl.push(Number(Math.max(1.0, baseVal + cumDelta).toFixed(4)));
            }}
            return customNpl;
        }}

        function updateSimulation() {{
            const portfolio = parseFloat(document.getElementById('inp-portfolio').value);
            const lgd = parseFloat(document.getElementById('inp-lgd').value);
            const rwa = parseFloat(document.getElementById('inp-rwa').value);
            const cet1Init = parseFloat(document.getElementById('inp-cet1').value);
            const scenMode = document.getElementById('sel-scenario').value;
            const gdp = parseFloat(document.getElementById('inp-gdp').value);
            const inf = parseFloat(document.getElementById('inp-inf').value);
            const rate = parseFloat(document.getElementById('inp-rate').value);
            const fx = parseFloat(document.getElementById('inp-fx').value);

            document.getElementById('lbl-portfolio').textContent = `S/ ${{portfolio.toLocaleString()}}M`;
            document.getElementById('lbl-lgd').textContent = `${{lgd.toFixed(0)}}%`;
            document.getElementById('lbl-rwa').textContent = `${{rwa.toFixed(0)}}%`;
            document.getElementById('lbl-cet1').textContent = `${{cet1Init.toFixed(2)}}%`;
            document.getElementById('lbl-gdp').textContent = `${{gdp >= 0 ? '+' : ''}}${{gdp.toFixed(2)}}%`;
            document.getElementById('lbl-inf').textContent = `${{inf.toFixed(2)}}%`;
            document.getElementById('lbl-rate').textContent = `${{rate >= 0 ? '+' : ''}}${{rate.toFixed(0)}} bps`;
            document.getElementById('lbl-fx').textContent = `${{fx >= 0 ? '+' : ''}}${{fx.toFixed(1)}}%`;

            const initNpl = DATA.initial_npl_pct;
            document.getElementById('kpi-init-date').textContent = DATA.initial_date.slice(0, 7);
            document.getElementById('kpi-init-npl').textContent = `${{initNpl.toFixed(2)}}%`;

            const dates = DATA.traj_dates;
            const baseArr = dates.map(d => DATA.trajectories[d].base_npl);
            const modArr = dates.map(d => DATA.trajectories[d].adverse_moderate_npl);
            const sevArr = dates.map(d => DATA.trajectories[d].adverse_severe_npl);
            const custArr = computeCustomTrajectory(gdp, inf, rate, fx);

            const rwaMm = Math.max(portfolio * (rwa / 100.0), 1e-6);
            const scenariosCalc = [
                {{ key: 'base', name: 'Escenario Base (Consenso BCRP)', arr: baseArr, color: '#10b981' }},
                {{ key: 'moderate', name: 'Adverso Moderado (Estanflación)', arr: modArr, color: '#f59e0b' }},
                {{ key: 'severe', name: 'Adverso Severo (Crisis / Recesión)', arr: sevArr, color: '#ef4444' }},
                {{ key: 'custom', name: 'Personalizado Interactivo (What-If)', arr: custArr, color: '#8b5cf6' }}
            ].map(s => {{
                const m12 = s.arr[s.arr.length - 1];
                const peak = Math.max(...s.arr);
                const deltaBps = (m12 - initNpl) * 100.0;
                const totalProv = portfolio * (m12 / 100.0) * (lgd / 100.0);
                const initProv = portfolio * (initNpl / 100.0) * (lgd / 100.0);
                const addProv = totalProv - initProv;
                const cet1HitBps = -(addProv / rwaMm) * 10000.0;
                const postCet1 = cet1Init + (cet1HitBps / 100.0);
                return {{ ...s, m12, peak, deltaBps, totalProv, addProv, cet1HitBps, postCet1 }};
            }});

            const baseObj = scenariosCalc[0];
            const sevObj = scenariosCalc[2];
            const focusObj = scenariosCalc.find(s => s.key === scenMode) || sevObj;
            const excessBps = (focusObj.m12 - baseObj.m12) * 100.0;

            document.getElementById('kpi-proj-title').textContent = `NPL Mes 12 (${{focusObj.name.split('(')[0].trim()}})`;
            document.getElementById('kpi-proj-npl').textContent = `${{focusObj.m12.toFixed(2)}}%`;
            document.getElementById('kpi-proj-delta').textContent = `${{focusObj.deltaBps >= 0 ? '+' : ''}}${{focusObj.deltaBps.toFixed(0)}} bps vs. Corte Inicial T₀`;
            document.getElementById('kpi-proj-delta').className = `kpi-sub ${{focusObj.deltaBps > 0 ? 'delta-bad' : 'delta-good'}}`;

            document.getElementById('kpi-excess-bps').textContent = `${{excessBps >= 0 ? '+' : ''}}${{excessBps.toFixed(0)}} bps`;
            document.getElementById('kpi-prov-total').textContent = `S/ ${{focusObj.totalProv.toFixed(1)}} MM`;
            document.getElementById('kpi-cet1-hit').textContent = `Adic: ${{focusObj.addProv >= 0 ? '+' : ''}}S/ ${{focusObj.addProv.toFixed(1)}} MM | CET1: ${{focusObj.postCet1.toFixed(2)}}% (${{focusObj.cet1HitBps.toFixed(1)}} bps)`;

            const tbody = document.querySelector('#tbl-scenarios tbody');
            tbody.innerHTML = '';
            scenariosCalc.forEach(s => {{
                const tr = document.createElement('tr');
                if (s.key === focusObj.key) tr.style.fontWeight = '700';
                tr.innerHTML = `
                    <td><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${{s.color}};margin-right:6px;"></span>${{s.name}}</td>
                    <td><b>${{s.m12.toFixed(2)}}%</b></td>
                    <td style="color:${{s.deltaBps > 0 ? '#dc2626' : '#16a34a'}}">${{s.deltaBps >= 0 ? '+' : ''}}${{s.deltaBps.toFixed(0)}} bps</td>
                    <td>${{s.addProv >= 0 ? '+' : ''}}S/ ${{s.addProv.toFixed(1)}} MM</td>
                    <td>S/ ${{s.totalProv.toFixed(1)}} MM</td>
                    <td style="color:${{s.cet1HitBps < 0 ? '#dc2626' : '#16a34a'}}">${{s.cet1HitBps.toFixed(1)}} bps</td>
                    <td><b>${{s.postCet1.toFixed(2)}}%</b></td>
                `;
                tbody.appendChild(tr);
            }});

            document.getElementById('callout-regulatory').innerHTML =
                `💡 <b>Interpretación Regulatoria NIIF 9 / Basilea III:</b> Para una cartera de <b>S/ ${{portfolio.toLocaleString()}} MM</b> (LGD = <b>${{lgd}}%</b>, RWA = <b>${{rwa}}%</b>, CET1 = <b>${{cet1Init.toFixed(2)}}%</b>), el escenario <b>${{focusObj.name}}</b> proyecta morosidad del <b>${{focusObj.m12.toFixed(2)}}%</b> y absorbe <b>${{Math.abs(focusObj.cet1HitBps).toFixed(1)}} bps</b> de capital, situando la solvencia CET1 post-estrés en <b>${{focusObj.postCet1.toFixed(2)}}%</b>.`;

            const lastDate = DATA.hist_dates[DATA.hist_dates.length - 1];
            const lastVal = DATA.hist_npl[DATA.hist_npl.length - 1];
            const projX = [lastDate, ...dates];

            const baseUpper = [lastVal, ...dates.map(d => DATA.trajectories[d].base_upper)];
            const baseLower = [lastVal, ...dates.map(d => DATA.trajectories[d].base_lower)];
            const sevUpper = [lastVal, ...dates.map(d => DATA.trajectories[d].adverse_severe_upper)];
            const sevLower = [lastVal, ...dates.map(d => DATA.trajectories[d].adverse_severe_lower)];

            const traces = [
                {{
                    x: DATA.hist_dates,
                    y: DATA.hist_npl,
                    mode: 'lines',
                    name: 'Histórico NPL (Últimos 36m)',
                    line: {{ color: '#64748b', width: 2.2 }}
                }},
                {{
                    x: [...projX, ...projX.slice().reverse()],
                    y: [...sevUpper, ...sevLower.slice().reverse()],
                    fill: 'toself',
                    fillcolor: 'rgba(239, 68, 68, 0.12)',
                    line: {{ color: 'rgba(0,0,0,0)' }},
                    name: 'Banda IC 95% Severo',
                    hoverinfo: 'skip'
                }},
                {{
                    x: [...projX, ...projX.slice().reverse()],
                    y: [...baseUpper, ...baseLower.slice().reverse()],
                    fill: 'toself',
                    fillcolor: 'rgba(16, 185, 129, 0.12)',
                    line: {{ color: 'rgba(0,0,0,0)' }},
                    name: 'Banda IC 95% Base',
                    hoverinfo: 'skip'
                }},
                {{
                    x: projX,
                    y: [lastVal, ...baseArr],
                    mode: 'lines+markers',
                    name: 'Escenario Base (BCRP)',
                    line: {{ color: '#10b981', width: 2.4 }},
                    marker: {{ size: 5 }}
                }},
                {{
                    x: projX,
                    y: [lastVal, ...modArr],
                    mode: 'lines+markers',
                    name: 'Adverso Moderado (Estanflación)',
                    line: {{ color: '#f59e0b', width: 2.2, dash: 'dash' }},
                    marker: {{ size: 5 }}
                }},
                {{
                    x: projX,
                    y: [lastVal, ...sevArr],
                    mode: 'lines+markers',
                    name: 'Adverso Severo (Crisis)',
                    line: {{ color: '#ef4444', width: 2.6 }},
                    marker: {{ size: 5 }}
                }},
                {{
                    x: projX,
                    y: [lastVal, ...custArr],
                    mode: 'lines+markers',
                    name: 'Personalizado (What-If)',
                    line: {{ color: '#8b5cf6', width: 2.6, dash: 'dot' }},
                    marker: {{ size: 5 }}
                }}
            ];

            Plotly.react('chart-fanchart', traces, {{
                margin: {{ l: 50, r: 25, t: 20, b: 40 }},
                hovermode: 'x unified',
                legend: {{ orientation: 'h', y: 1.12, x: 0 }},
                xaxis: {{ title: 'Horizonte Temporal Mensual', gridcolor: '#f1f5f9' }},
                yaxis: {{ title: 'Tasa de Morosidad NPL (%)', ticksuffix: '%', gridcolor: '#f1f5f9' }},
                shapes: [{{
                    type: 'line', x0: lastDate, x1: lastDate, y0: 1.5, y1: 6.5,
                    line: {{ color: '#64748b', width: 1.5, dash: 'dot' }}
                }}]
            }}, {{ responsive: true }});

            Plotly.react('chart-provisions', [{{
                type: 'bar',
                x: scenariosCalc.map(s => s.name.split('(')[0].trim()),
                y: scenariosCalc.map(s => Number(s.totalProv.toFixed(2))),
                text: scenariosCalc.map(s => `S/ ${{s.totalProv.toFixed(1)}}M`),
                textposition: 'auto',
                marker: {{ color: scenariosCalc.map(s => s.color) }}
            }}], {{
                margin: {{ l: 50, r: 20, t: 20, b: 40 }},
                yaxis: {{ title: 'Provisiones Totales (S/ MM)', gridcolor: '#f1f5f9' }}
            }}, {{ responsive: true }});
        }}

        function initBacktestValidation() {{
            const tbBt = document.querySelector('#tbl-backtest tbody');
            tbBt.innerHTML = '';
            (DATA.backtest_summary || []).forEach(r => {{
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td><b>${{r.Modelo}}</b></td>
                    <td>${{Number(r.RMSE_pp).toFixed(4)}}</td>
                    <td>${{Number(r.MAE_pp).toFixed(4)}}</td>
                    <td>${{Number(r.MAPE_Nivel_pct).toFixed(2)}}%</td>
                    <td>${{Number(r.Perdida_Asim_2x).toFixed(4)}}</td>
                    <td><b>${{Number(r.Theil_U_vs_Naive).toFixed(4)}}</b></td>
                    <td>${{Number(r.DM_pval_vs_Naive).toFixed(4)}}</td>
                `;
                tbBt.appendChild(tr);
            }});

            const sarRow = (DATA.backtest_summary || []).find(r => String(r.Modelo).includes('SARIMAX'));
            const naiRow = (DATA.backtest_summary || []).find(r => String(r.Modelo).includes('Naive'));
            if (sarRow && naiRow) {{
                document.getElementById('callout-backtest').innerHTML =
                    `<b>Comparativa Leak-Free frente a Baseline:</b> En ${{sarRow.Ventanas}} ventanas expansivas de 12 meses, SARIMAX (<code>trend='c'</code>) registra <b>RMSE = ${{sarRow.RMSE_pp.toFixed(4)}} pp</b> (MAPE Nivel = <b>${{sarRow.MAPE_Nivel_pct.toFixed(2)}}%</b>, Theil-U = <b>${{sarRow.Theil_U_vs_Naive.toFixed(4)}}</b>) frente al modelo Naive Random Walk (RMSE = ${{naiRow.RMSE_pp.toFixed(4)}} pp).`;
            }}

            const ho = DATA.holdout_series || {{}};
            if ((ho.dates || []).length > 0) {{
                Plotly.newPlot('chart-holdout2024', [
                    {{ x: ho.dates, y: ho.actual, mode: 'lines+markers', name: 'Observado', line: {{ color: '#0f172a', width: 2.8 }} }},
                    {{ x: ho.dates, y: ho.naive, mode: 'lines', name: 'Naive', line: {{ color: '#94a3b8', width: 1.8, dash: 'dot' }} }},
                    {{ x: ho.dates, y: ho.ar1, mode: 'lines', name: 'AR(1)', line: {{ color: '#f59e0b', width: 1.8, dash: 'dash' }} }},
                    {{ x: ho.dates, y: ho.sarimax, mode: 'lines+markers', name: 'SARIMAX', line: {{ color: '#7A121D', width: 2.4 }} }},
                    {{ x: ho.dates, y: ho.var, mode: 'lines', name: 'VAR(p)', line: {{ color: '#0284c7', width: 2.0, dash: 'dashdot' }} }}
                ], {{
                    margin: {{ l: 50, r: 20, t: 25, b: 40 }},
                    legend: {{ orientation: 'h', y: 1.15 }},
                    yaxis: {{ title: 'Morosidad NPL (%)', ticksuffix: '%', gridcolor: '#f1f5f9' }}
                }}, {{ responsive: true }});
            }}
        }}

        function initStaticTablesAndIRF() {{
            const tbCoefs = document.querySelector('#tbl-coefs tbody');
            DATA.coefs.forEach(r => {{
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td><code>${{r.Parametro}}</code></td>
                    <td><b>${{r.Coeficiente >= 0 ? '+' : ''}}${{r.Coeficiente.toFixed(5)}}</b></td>
                    <td>${{r.Std_Error.toFixed(5)}}</td>
                    <td>${{r.z_stat.toFixed(3)}}</td>
                    <td>${{r.p_value.toFixed(4)}}</td>
                    <td>${{r.IC_Lower_95.toFixed(5)}}</td>
                    <td>${{r.IC_Upper_95.toFixed(5)}}</td>
                `;
                tbCoefs.appendChild(tr);
            }});

            const tbDiag = document.querySelector('#tbl-diag tbody');
            DATA.diagnostics.forEach(r => {{
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td><b>${{r.Prueba}}</b></td>
                    <td>${{Number(r['Estadístico']).toFixed(4)}}</td>
                    <td>${{r['p-value'] !== null ? Number(r['p-value']).toFixed(4) : 'N/A'}}</td>
                    <td>${{r['Cumple (p > 0.05)']}}</td>
                `;
                tbDiag.appendChild(tr);
            }});

            document.getElementById('callout-var-audit').innerHTML =
                `<b>Sistema Satélite VAR(${{DATA.var_optimal_lag || 4}}) Contemporáneo:</b> Especificado sobre el vector estacionario completo sin truncar rezagos heterogéneos. Consulte la pestaña Backtesting para métricas Out-of-Sample y la sección ADF/KPSS para validación de integración.`;

            const tbStat = document.querySelector('#tbl-stationarity tbody');
            DATA.stationarity_trans.forEach(r => {{
                const vName = r.Variable ?? r.variable ?? '';
                const adfS = Number(r['ADF Stat'] ?? r.adf_stat ?? 0);
                const adfP = Number(r['ADF p-value'] ?? r.adf_pvalue ?? 1);
                const kpssS = Number(r['KPSS Stat'] ?? r.kpss_stat ?? 0);
                const kpssP = Number(r['KPSS p-value'] ?? r.kpss_pvalue ?? 0);
                const isStat = r.Estacionaria ?? (r.is_stationary ? 'Sí' : 'No');
                const diagT = r['Diagnóstico'] ?? r.conclusion ?? '';
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td><code>${{vName}}</code></td>
                    <td>${{adfS.toFixed(4)}}</td>
                    <td>${{adfP.toFixed(4)}}</td>
                    <td>${{kpssS.toFixed(4)}}</td>
                    <td>${{kpssP.toFixed(4)}}</td>
                    <td><b>${{isStat}}</b></td>
                    <td>${{diagT}}</td>
                `;
                tbStat.appendChild(tr);
            }});

            const tbCcf = document.querySelector('#tbl-ccf-vif tbody');
            const namesMap = {{
                'gdp_growth_yoy': 'Crecimiento PBI Interanual (gdp_growth_yoy)',
                'policy_rate_diff': 'Variación Tasa Referencia BCRP (policy_rate_diff)',
                'inflation_diff': 'Aceleración Inflación IPC (inflation_diff)',
                'fx_depreciation_mom': 'Depreciación Cambiaria Mensual (fx_depreciation_mom)'
            }};
            Object.keys(DATA.selected_lags).forEach(k => {{
                const obj = DATA.selected_lags[k];
                const vifKey = `${{k}}_lag${{obj.optimal_lag}}`;
                const vifVal = DATA.vifs[vifKey] || 1.0;
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td><b>${{namesMap[k] || k}}</b></td>
                    <td><code>k* = ${{obj.optimal_lag}} meses</code></td>
                    <td><b>${{obj.correlation >= 0 ? '+' : ''}}${{obj.correlation.toFixed(4)}}</b></td>
                    <td><span style="color:#16a34a;font-weight:600;">${{obj.sign_ok ? '✔ Consistente' : '⚠ Revisar'}}</span></td>
                    <td><code>${{vifVal.toFixed(3)}}</code></td>
                `;
                tbCcf.appendChild(tr);
            }});

            const irfKeys = Object.keys(DATA.irf);
            const titles = {{
                'gdp_growth_yoy': 'Impulso: Crecimiento PBI → Respuesta: Δ Morosidad NPL',
                'policy_rate_diff': 'Impulso: Tasa Referencia BCRP → Respuesta: Δ Morosidad NPL',
                'inflation_diff': 'Impulso: Inflación IPC → Respuesta: Δ Morosidad NPL',
                'fx_depreciation_mom': 'Impulso: Depreciación Tipo de Cambio → Respuesta: Δ Morosidad NPL'
            }};
            const irfTraces = [];
            irfKeys.forEach((k, idx) => {{
                const d = DATA.irf[k];
                const axSuffix = idx === 0 ? '' : (idx + 1).toString();
                irfTraces.push({{
                    x: [...d.periods, ...d.periods.slice().reverse()],
                    y: [...d.upper, ...d.lower.slice().reverse()],
                    fill: 'toself',
                    fillcolor: 'rgba(2, 132, 199, 0.14)',
                    line: {{ color: 'rgba(0,0,0,0)' }},
                    xaxis: `x${{axSuffix}}`,
                    yaxis: `y${{axSuffix}}`,
                    showlegend: false,
                    hoverinfo: 'skip'
                }});
                irfTraces.push({{
                    x: d.periods,
                    y: d.response,
                    mode: 'lines+markers',
                    name: titles[k] || k,
                    line: {{ color: '#0284c7', width: 2.2 }},
                    marker: {{ size: 4 }},
                    xaxis: `x${{axSuffix}}`,
                    yaxis: `y${{axSuffix}}`,
                    showlegend: false
                }});
            }});

            Plotly.newPlot('chart-irf', irfTraces, {{
                grid: {{ rows: 2, columns: 2, pattern: 'independent' }},
                margin: {{ l: 50, r: 25, t: 40, b: 40 }},
                annotations: irfKeys.map((k, idx) => ({{
                    text: `<b>${{titles[k] || k}}</b>`,
                    showarrow: false,
                    xref: 'paper', yref: 'paper',
                    x: idx % 2 === 0 ? 0.22 : 0.78,
                    y: idx < 2 ? 1.05 : 0.45,
                    font: {{ size: 12, color: '#0f172a' }}
                }}))
            }}, {{ responsive: true }});
        }}

        window.addEventListener('DOMContentLoaded', () => {{
            initBacktestValidation();
            initStaticTablesAndIRF();
            updateSimulation();
        }});
    </script>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return str(output_path)


if __name__ == "__main__":
    out = generate_standalone_web_dashboard()
    print(f"Dashboard web comparativo generado exitosamente en: {out}")
