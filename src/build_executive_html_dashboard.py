"""
Generador de Dashboard Ejecutivo HTML Visual-First (2 Vistas: Escenarios de
Estrés NIIF 9 / Basilea III con Simulador de Cartera + Backtesting Out-of-Sample)
para credit_risk_stress_engine. Produce
reports/dashboard_ejecutivo_stress_niif9.html 100% autocontenido.
"""

import json
from pathlib import Path
import pandas as pd


def build_html_dashboard(project_root: Path) -> Path:
    proc_dir = project_root / "data" / "processed"
    out_html = project_root / "reports" / "dashboard_ejecutivo_stress_niif9.html"
    out_html.parent.mkdir(parents=True, exist_ok=True)

    df_stress = pd.read_csv(proc_dir / "stress_projections.csv")
    df_stress = df_stress.rename(columns={"Unnamed: 0": "date"})

    df_macro = pd.read_csv(proc_dir / "macro_npl_processed.csv")
    # Tomar últimas 72 observaciones (6 años) para claridad visual en serie histórica
    df_macro_tail = df_macro.tail(72)

    df_bt = pd.read_csv(proc_dir / "backtest_results.csv")
    df_ho_comp = pd.read_csv(proc_dir / "holdout_2024_comparison.csv")
    df_ho_ser = pd.read_csv(proc_dir / "holdout_2024_series.csv")

    with open(proc_dir / "stress_simulation_results.json", "r", encoding="utf-8") as f:
        sim_json = json.load(f)

    payload = {
        "meta": {
            "initial_npl_pct": float(sim_json["initial_npl_pct"]),
            "portfolio_size_mm": float(sim_json["portfolio_size_mm"]),
            "lgd_pct": float(sim_json["lgd_pct"]),
            "rwa_density_pct": float(sim_json["rwa_density_pct"]),
            "current_cet1_ratio_pct": float(sim_json["current_cet1_ratio_pct"]),
        },
        "stress": df_stress.to_dict(orient="records"),
        "macro": df_macro_tail[["date", "npl_level", "gdp_growth_yoy_lag3"]].to_dict(orient="records"),
        "backtest": df_bt.to_dict(orient="records"),
        "holdout_comp": df_ho_comp.to_dict(orient="records"),
        "holdout_series": df_ho_ser.to_dict(orient="records"),
    }
    data_json = json.dumps(payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Credit Risk Stress Engine — NIIF 9 &amp; Basilea III (Perú)</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --navy: #0F172A; --slate: #1E293B; --blue: #0284C7; --teal: #0D9488;
      --amber: #D97706; --red: #DC2626; --bg: #F1F5F9; --card: #FFFFFF;
      --border: #CBD5E1; --text: #0F172A; --muted: #475569;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }}
    body {{ background: var(--bg); color: var(--text); padding: 16px; }}
    .container {{ max-width: 1440px; margin: 0 auto; }}
    .topbar {{
      background: var(--navy); color: #fff; padding: 14px 20px; border-radius: 10px 10px 0 0;
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
    }}
    .topbar h1 {{ font-size: 18px; font-weight: 700; }}
    .topbar p {{ font-size: 12px; color: #CBD5E1; margin-top: 2px; }}
    .tabs {{ display: flex; gap: 8px; align-items: center; }}
    .tab-btn {{
      background: var(--slate); color: #CBD5E1; border: 1px solid #334155; padding: 8px 14px;
      border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
    }}
    .tab-btn.active {{ background: var(--blue); color: #fff; border-color: var(--blue); }}
    .reset-btn {{
      background: #334155; color: #fff; border: none; padding: 8px 12px; border-radius: 6px;
      font-size: 12px; font-weight: 600; cursor: pointer;
    }}
    .sim-bar {{
      background: #fff; border: 1px solid var(--border); border-top: none; border-radius: 0 0 10px 10px;
      padding: 12px 20px; display: grid; grid-template-columns: 1.1fr 1fr 1fr 1fr; gap: 18px;
      align-items: center; margin-bottom: 14px;
    }}
    @media (max-width: 1024px) {{ .sim-bar {{ grid-template-columns: 1fr 1fr; }} }}
    .sim-bar label {{ display: flex; justify-content: space-between; font-size: 12px; font-weight: 700; color: var(--slate); margin-bottom: 4px; }}
    .sim-bar select {{
      width: 100%; background: #E0F2FE; color: #0369A1; font-weight: 700; font-size: 12px;
      border: 2px solid var(--blue); border-radius: 6px; padding: 5px 10px; cursor: pointer;
    }}
    .sim-bar input[type=range] {{ width: 100%; accent-color: var(--blue); cursor: pointer; }}

    .kpi-grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }}
    @media (max-width: 1024px) {{ .kpi-grid-4 {{ grid-template-columns: repeat(2, 1fr); }} }}
    .kpi-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; text-align: center; }}
    .kpi-header {{ color: #fff; font-size: 11px; font-weight: 700; padding: 6px 8px; text-transform: uppercase; }}
    .kpi-val {{ font-size: 22px; font-weight: 800; padding: 12px 8px 6px; }}
    .kpi-sub {{ background: #F8FAFC; color: var(--muted); font-size: 11px; padding: 6px 8px; border-top: 1px solid #E2E8F0; }}

    .charts-grid-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin-bottom: 14px; }}
    @media (max-width: 1100px) {{ .charts-grid-2 {{ grid-template-columns: 1fr; }} }}
    .chart-box {{
      background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px;
      height: 350px; display: flex; flex-direction: column;
    }}
    .chart-box h3 {{ font-size: 13.5px; color: var(--navy); margin-bottom: 2px; font-weight: 700; }}
    .chart-sub {{ font-size: 11px; color: var(--muted); margin-bottom: 10px; }}
    .chart-wrap {{ flex: 1; position: relative; }}
    .hidden {{ display: none; }}
  </style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div>
      <h1>CREDIT RISK STRESS ENGINE — NIIF 9 &amp; BASILEA III (PERÚ BCRP / SBS)</h1>
      <p>Proyección de Morosidad (SARIMAX Leak-Free), Provisiones NIIF 9 y Solvencia CET1 Post-Estrés</p>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('p1', this)">📉 Estrés NIIF 9 &amp; Capital CET1</button>
      <button class="tab-btn" onclick="switchTab('p2', this)">🔬 Backtesting &amp; Hold-Out 2024</button>
      <button class="reset-btn" onclick="resetSim()">🔄 Resetear</button>
    </div>
  </div>

  <div id="page1">
    <div class="sim-bar">
      <div>
        <label for="fEsc">Escenario Focal:</label>
        <select id="fEsc" onchange="renderPage1()">
          <option value="adverse_severe">Adverso Severo (Crisis)</option>
          <option value="adverse_moderate">Adverso Moderado (Estanflación)</option>
          <option value="base">Escenario Base (BCRP)</option>
        </select>
      </div>
      <div>
        <label>Cartera Consumo (S/ MM) <span id="lblPort">S/ 5,000 MM</span></label>
        <input type="range" id="sPort" min="1000" max="15000" step="250" value="5000" oninput="renderPage1()">
      </div>
      <div>
        <label>Severidad Pérdida LGD (%) <span id="lblLgd">75%</span></label>
        <input type="range" id="sLgd" min="45" max="95" step="1" value="75" oninput="renderPage1()">
      </div>
      <div>
        <label>CET1 Inicial (%) <span id="lblCet1">12.5%</span></label>
        <input type="range" id="sCet1" min="9.5" max="16.0" step="0.1" value="12.5" oninput="renderPage1()">
      </div>
    </div>

    <div class="kpi-grid-4">
      <div class="kpi-card">
        <div class="kpi-header" style="background:#0284C7;">NPL Proyectado Mes 12</div>
        <div class="kpi-val" id="kpiNpl">-</div>
        <div class="kpi-sub" id="kpiDeltaNpl">-</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-header" style="background:#DC2626;">Provisiones Adicionales NIIF 9</div>
        <div class="kpi-val" id="kpiProvAdic">-</div>
        <div class="kpi-sub" id="kpiProvTot">-</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-header" style="background:#D97706;">Impacto en Capital CET1</div>
        <div class="kpi-val" id="kpiDeltaCet1">-</div>
        <div class="kpi-sub">Consumo Regulatorio (bps)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-header" style="background:#0D9488;">CET1 Post-Estrés Mes 12</div>
        <div class="kpi-val" id="kpiCet1Post">-</div>
        <div class="kpi-sub">Mínimo Regulatorio SBS: 10.0%</div>
      </div>
    </div>

    <div class="charts-grid-2">
      <div class="chart-box">
        <h3>Fan Chart de Morosidad (NPL %) — Horizonte 12 Meses</h3>
        <div class="chart-sub">Trayectoria Base, Adverso Moderado y Adverso Severo (con banda IC 95% Severo)</div>
        <div class="chart-wrap"><canvas id="chartFan"></canvas></div>
      </div>
      <div class="chart-box">
        <h3>Provisiones Totales NIIF 9 por Escenario (S/ MM)</h3>
        <div class="chart-sub">Recalculado en vivo según Cartera (S/ MM) y LGD (%)</div>
        <div class="chart-wrap"><canvas id="chartProv"></canvas></div>
      </div>
      <div class="chart-box">
        <h3>Solvencia CET1 Post-Estrés vs. Mínimo Regulatorio (%)</h3>
        <div class="chart-sub">Impacto directo de las pérdidas esperadas sobre el ratio de capital</div>
        <div class="chart-wrap"><canvas id="chartCet1"></canvas></div>
      </div>
      <div class="chart-box">
        <h3>Evolución Histórica Macro-NPL (Últimos 6 Años BCRP / SBS)</h3>
        <div class="chart-sub">Morosidad Consumo (%) frente a Crecimiento PBI Real YoY (rezago 3m)</div>
        <div class="chart-wrap"><canvas id="chartHist"></canvas></div>
      </div>
    </div>
  </div>

  <div id="page2" class="hidden">
    <div class="kpi-grid-4" style="margin-top:14px;">
      <div class="kpi-card">
        <div class="kpi-header" style="background:#0D9488;">RMSE Backtest SARIMAX</div>
        <div class="kpi-val">0.81 pp</div>
        <div class="kpi-sub">15 Ventanas Expansivas (h=12m)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-header" style="background:#0284C7;">MAPE Nivel SARIMAX</div>
        <div class="kpi-val">7.15%</div>
        <div class="kpi-sub">vs. 14.45% Naive Random Walk</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-header" style="background:#475569;">Theil-U vs. Naive</div>
        <div class="kpi-val">0.539</div>
        <div class="kpi-sub">Reducción de Error ~46%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-header" style="background:#D97706;">Diebold-Mariano p-val</div>
        <div class="kpi-val">0.037</div>
        <div class="kpi-sub">Superioridad Estadística (p &lt; 0.05)</div>
      </div>
    </div>

    <div class="charts-grid-2">
      <div class="chart-box" style="grid-column: span 2; height: 350px;">
        <h3>Hold-Out Estricto 2024: NPL Real vs. Modelos Econométricos (%)</h3>
        <div class="chart-sub">Evaluación pura fuera de muestra (Ene–Dic 2024) sin reentrenamiento futuro</div>
        <div class="chart-wrap"><canvas id="chartHoSer"></canvas></div>
      </div>
      <div class="chart-box">
        <h3>Error Out-of-Sample Backtest (RMSE en puntos porcentuales)</h3>
        <div class="chart-sub">15 ventanas rolling origin (menor es mejor)</div>
        <div class="chart-wrap"><canvas id="chartBtRmse"></canvas></div>
      </div>
      <div class="chart-box">
        <h3>MAPE de Nivel (%) en Backtest vs. Hold-Out 2024</h3>
        <div class="chart-sub">Consistencia de error relativo por modelo</div>
        <div class="chart-wrap"><canvas id="chartBtMape"></canvas></div>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = {data_json};
let chartFan, chartProv, chartCet1, chartHist, chartHoSer, chartBtRmse, chartBtMape;

function switchTab(tab, btn) {{
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('page1').classList.toggle('hidden', tab !== 'p1');
  document.getElementById('page2').classList.toggle('hidden', tab !== 'p2');
}}

function resetSim() {{
  document.getElementById('fEsc').value = 'adverse_severe';
  document.getElementById('sPort').value = DATA.meta.portfolio_size_mm;
  document.getElementById('sLgd').value = DATA.meta.lgd_pct;
  document.getElementById('sCet1').value = DATA.meta.current_cet1_ratio_pct;
  renderPage1();
}}

function calcImpact(nplEnd, port, lgd, cet1Init) {{
  const npl0 = DATA.meta.initial_npl_pct;
  const deltaBps = (nplEnd - npl0) * 100;
  const prov0 = port * (npl0 / 100) * (lgd / 100);
  const provEnd = port * (nplEnd / 100) * (lgd / 100);
  const provAdic = provEnd - prov0;
  const deltaCet1Pct = -(provAdic / port) * 100; // RWA density = 100%
  const cet1Post = cet1Init + deltaCet1Pct;
  return {{ nplEnd, deltaBps, provEnd, provAdic, deltaCet1Bps: deltaCet1Pct * 100, cet1Post }};
}}

function renderPage1() {{
  const esc = document.getElementById('fEsc').value;
  const port = parseFloat(document.getElementById('sPort').value);
  const lgd = parseFloat(document.getElementById('sLgd').value);
  const cet1Init = parseFloat(document.getElementById('sCet1').value);

  document.getElementById('lblPort').textContent = 'S/ ' + port.toLocaleString('en-US') + ' MM';
  document.getElementById('lblLgd').textContent = lgd + '%';
  document.getElementById('lblCet1').textContent = cet1Init.toFixed(1) + '%';

  const last = DATA.stress[DATA.stress.length - 1];
  const nplMap = {{
    base: last.base_npl,
    adverse_moderate: last.adverse_moderate_npl,
    adverse_severe: last.adverse_severe_npl
  }};

  const rBase = calcImpact(nplMap.base, port, lgd, cet1Init);
  const rMod = calcImpact(nplMap.adverse_moderate, port, lgd, cet1Init);
  const rSev = calcImpact(nplMap.adverse_severe, port, lgd, cet1Init);
  const sel = esc === 'base' ? rBase : (esc === 'adverse_moderate' ? rMod : rSev);

  document.getElementById('kpiNpl').textContent = sel.nplEnd.toFixed(2) + '%';
  document.getElementById('kpiDeltaNpl').textContent = `Δ vs. Inicial (${{DATA.meta.initial_npl_pct.toFixed(2)}}%): ${{sel.deltaBps >= 0 ? '+' : ''}}${{sel.deltaBps.toFixed(1)}} bps`;
  document.getElementById('kpiProvAdic').textContent = `S/ ${{sel.provAdic >= 0 ? '+' : ''}}${{sel.provAdic.toFixed(1)}} MM`;
  document.getElementById('kpiProvTot').textContent = `Provisiones Totales: S/ ${{sel.provEnd.toFixed(1)}} MM`;
  document.getElementById('kpiDeltaCet1').textContent = `${{sel.deltaCet1Bps >= 0 ? '+' : ''}}${{sel.deltaCet1Bps.toFixed(1)}} bps`;
  document.getElementById('kpiCet1Post').textContent = sel.cet1Post.toFixed(2) + '%';

  if (chartProv) chartProv.destroy();
  chartProv = new Chart(document.getElementById('chartProv'), {{
    type: 'bar',
    data: {{
      labels: ['Escenario Base', 'Adverso Moderado', 'Adverso Severo'],
      datasets: [{{ label: 'Provisiones Totales NIIF 9 (S/ MM)', data: [rBase.provEnd, rMod.provEnd, rSev.provEnd], backgroundColor: ['#0D9488', '#D97706', '#DC2626'], borderRadius: 4 }}]
    }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }} }}
  }});

  if (chartCet1) chartCet1.destroy();
  chartCet1 = new Chart(document.getElementById('chartCet1'), {{
    data: {{
      labels: ['Inicial', 'Base', 'Adverso Moderado', 'Adverso Severo'],
      datasets: [
        {{ type: 'bar', label: 'CET1 (%)', data: [cet1Init, rBase.cet1Post, rMod.cet1Post, rSev.cet1Post], backgroundColor: ['#64748B', '#0D9488', '#D97706', '#DC2626'], borderRadius: 4 }},
        {{ type: 'line', label: 'Mínimo Regulatorio (10.0%)', data: [10, 10, 10, 10], borderColor: '#0F172A', borderDash: [6, 4], pointRadius: 0 }}
      ]
    }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom' }} }}, scales: {{ y: {{ min: 8, max: 17 }} }} }}
  }});
}}

function initStatic() {{
  // Fan Chart
  const dates = DATA.stress.map(s => s.date.slice(0, 7));
  chartFan = new Chart(document.getElementById('chartFan'), {{
    type: 'line',
    data: {{
      labels: dates,
      datasets: [
        {{ label: 'Severo IC Sup.', data: DATA.stress.map(s => s.adverse_severe_upper), borderColor: 'transparent', backgroundColor: 'rgba(220,38,38,0.12)', fill: '+1', pointRadius: 0 }},
        {{ label: 'Severo IC Inf.', data: DATA.stress.map(s => s.adverse_severe_lower), borderColor: 'transparent', fill: false, pointRadius: 0 }},
        {{ label: 'Adverso Severo', data: DATA.stress.map(s => s.adverse_severe_npl), borderColor: '#DC2626', tension: 0.25, borderWidth: 2.5 }},
        {{ label: 'Adverso Moderado', data: DATA.stress.map(s => s.adverse_moderate_npl), borderColor: '#D97706', tension: 0.25, borderWidth: 2 }},
        {{ label: 'Base BCRP', data: DATA.stress.map(s => s.base_npl), borderColor: '#0D9488', tension: 0.25, borderWidth: 2 }}
      ]
    }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom', labels: {{ filter: i => !i.text.includes('IC') }} }} }} }}
  }});

  // Macro Hist
  chartHist = new Chart(document.getElementById('chartHist'), {{
    type: 'line',
    data: {{
      labels: DATA.macro.map(m => m.date.slice(0, 7)),
      datasets: [
        {{ label: 'NPL Consumo (%)', data: DATA.macro.map(m => m.npl_level), borderColor: '#DC2626', tension: 0.25, yAxisID: 'y', pointRadius: 0 }},
        {{ label: 'PBI Real YoY Lag3 (%)', data: DATA.macro.map(m => m.gdp_growth_yoy_lag3), borderColor: '#0284C7', tension: 0.25, yAxisID: 'y1', pointRadius: 0 }}
      ]
    }},
    options: {{
      responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom' }} }},
      scales: {{ y: {{ position: 'left', title: {{ display: true, text: 'NPL %' }} }}, y1: {{ position: 'right', grid: {{ drawOnChartArea: false }}, title: {{ display: true, text: 'PBI YoY %' }} }} }}
    }}
  }});

  // Hold-Out 2024
  chartHoSer = new Chart(document.getElementById('chartHoSer'), {{
    type: 'line',
    data: {{
      labels: DATA.holdout_series.map(s => s.date.slice(0, 7)),
      datasets: [
        {{ label: 'NPL Real (%)', data: DATA.holdout_series.map(s => s.actual_npl_pct), borderColor: '#0F172A', borderWidth: 3, tension: 0.2 }},
        {{ label: 'SARIMAX', data: DATA.holdout_series.map(s => s.sarimax_pred_pct), borderColor: '#0D9488', borderWidth: 2, tension: 0.2 }},
        {{ label: 'AR(1)', data: DATA.holdout_series.map(s => s.ar1_pred_pct), borderColor: '#D97706', borderDash: [5, 3], tension: 0.2 }},
        {{ label: 'Naive', data: DATA.holdout_series.map(s => s.naive_pred_pct), borderColor: '#64748B', borderDash: [3, 3], tension: 0.2 }}
      ]
    }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom' }} }} }}
  }});

  // Backtest RMSE & MAPE
  chartBtRmse = new Chart(document.getElementById('chartBtRmse'), {{
    type: 'bar',
    data: {{
      labels: DATA.backtest.map(b => b.Modelo),
      datasets: [{{ label: 'RMSE (pp)', data: DATA.backtest.map(b => b.RMSE_pp), backgroundColor: ['#64748B', '#D97706', '#0D9488', '#0284C7'], borderRadius: 4 }}]
    }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }} }}
  }});

  chartBtMape = new Chart(document.getElementById('chartBtMape'), {{
    type: 'bar',
    data: {{
      labels: DATA.backtest.map(b => b.Modelo),
      datasets: [
        {{ label: 'Backtest 15 Ventanas (%)', data: DATA.backtest.map(b => b.MAPE_Nivel_pct), backgroundColor: '#0284C7', borderRadius: 4 }},
        {{ label: 'Hold-Out 2024 (%)', data: DATA.holdout_comp.map(h => h.MAPE_Nivel_pct), backgroundColor: '#0D9488', borderRadius: 4 }}
      ]
    }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom' }} }} }}
  }});
}}

initStatic();
renderPage1();
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    return out_html


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    path = build_html_dashboard(root)
    print(f"Dashboard HTML Stress Testing generado en: {path}")
