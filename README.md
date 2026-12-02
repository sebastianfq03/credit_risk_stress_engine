# Credit Risk Stress Engine — Motor Macroeconométrico NIIF 9 / Basilea III (Perú)

Plataforma cuantitativa de *Stress Testing* bancario para proyectar la morosidad (*Non-Performing Loans*, NPL) de la cartera de consumo ante choques macroeconómicos, evaluar su capacidad predictiva *out-of-sample* frente a baselines simples y cuantificar requerimientos incrementales de provisiones NIIF 9 y consumo de capital regulatorio CET1 (Basilea III).

> **Última ejecución verificada:** 2026-11-19 (`exit 0` · 5/5 pruebas `pytest` aprobadas · `ruff` sin errores)  
> **Informe Técnico Completo:** [`reports/Informe_Tecnico_Credit_Risk_Stress_Testing.pdf`](reports/Informe_Tecnico_Credit_Risk_Stress_Testing.pdf) · **Dashboard Ejecutivo HTML (Más Reciente):** [`reports/dashboard_ejecutivo_stress_niif9.html`](reports/dashboard_ejecutivo_stress_niif9.html) · **Dashboard What-If:** [`reports/dashboard_stress_testing_riesgo_credito.html`](reports/dashboard_stress_testing_riesgo_credito.html)

---

## 1. Transparencia de Datos y Arquitectura Anti-Leakage

- **Series macroeconómicas oficiales (BCRPData API REST):** descarga reproducible en caché JSON de PBI Real desestacionalizado (`PN01773AM`), Tasa de Referencia (`PD04722MM`), Inflación 12 meses Lima Metropolitana (`PN01273PM`) y Tipo de Cambio Venta (`PN01207PM`) desde `2010-01` hasta `2024-12` (`180` meses; `163` en diseño estacionario `2011-06` a `2024-12`). Validación estricta de continuidad sin `bfill` ni interpolación con fuga futura (`ffill(limit=2)`).
- **Serie de morosidad Consumo (SBS):** ante la ausencia de un archivo histórico Excel privado de la SBS en el repositorio público, [`src/ingestion.py`](src/ingestion.py) construye una serie calibrada acoplada dinámicamente a los impulsos reales del BCRP con transmisión rezagada de 2 a 5 meses (o ingesta un Excel oficial SBS cuando se provee vía parámetro `sbs_excel_path`).

```mermaid
flowchart LR
    A["BCRPData API + SBS Consumo<br/>180 meses (2010-2024)"] --> B["Validación Continuidad<br/>ffill max 2m (Cero bfill)"]
    B --> C["Estacionariedad ADF + KPSS<br/>CCF Causal k<=6m + VIF<5"]
    C --> D["Backtesting Expansivo Leak-Free<br/>15 ventanas h=12m + Hold-Out 2024"]
    D --> E["SARIMAX(1,0,1) trend='c'<br/>+ Estac. Determinística + VAR(3)"]
    E --> F["NIIF 9 & Basilea III<br/>Prov. Adic. + RWA + CET1 Post-Estrés"]
    F --> G["DuckDB Star Schema + Streamlit<br/>+ HTML What-If + PDF PC3"]
```

---

## 2. Validación Out-of-Sample frente a Baselines (Nivel NPL %)

Durante el backtesting expansivo (*rolling origin*), la selección CCF y depuración VIF se recalculan estrictamente dentro de cada ventana de entrenamiento y las métricas se evalúan sobre el **nivel reconstruido de morosidad (%)**:

| Modelo Evaluado (15 Ventanas, h=12m) | RMSE (pp) | MAE (pp) | MAPE Nivel | Pérdida Asim. 2x | Theil-U | DM p-val |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive (Random Walk) | 1.4969 | 0.8297 | 14.45% | 1.3299 | 1.0000 | 1.0000 |
| AR(1) Univariado | 1.4894 | 0.8683 | 15.24% | 1.4267 | 0.9950 | 0.8730 |
| **SARIMAX Multivariado (`trend="c"`)** | **0.8075** | **0.4125** | **7.15%** | **0.6387** | **0.5394** | **0.0370** |
| VAR(p) Multivariado Contemporáneo | 1.6389 | 0.7175 | 12.39% | 0.9181 | 1.0948 | 0.7345 |

- **Diagnósticos regulatorios de residuos SARIMAX:** `Ljung-Box Q = 3.1718 (p = 0.9771)`, `Jarque-Bera = 0.6316 (p = 0.7292)`, `ARCH-LM = 0.5259 (p = 0.9911)`.
- **Coeficientes estructurales estimados:** `gdp_growth_yoy_lag3 = -0.02651` (`p < 0.0001`), `policy_rate_diff_lag4 = +0.06855` (`p = 0.0947`), `inflation_diff_lag5 = +0.05846` (`p < 0.0001`), `fx_depreciation_mom_lag3 = +0.02677` (`p < 0.0001`), `cal_gratificacion = -0.23730` (`p < 0.0001`).

![Backtesting y Hold-Out 2024](reports/figures/fig03_backtest_and_holdout2024.png)
![Diagnósticos SARIMAX](reports/figures/fig04_sarimax_diagnostics.png)

---

## 3. Simulación de Estrés NIIF 9 y Solvencia CET1 (12 Meses)

Bajo una cartera base parametrizable (`Portafolio = S/ 5,000 MM`, `LGD = 75.0%`, `Densidad RWA = 100.0%`, `CET1 Inicial = 12.50%`, `NPL Inicial = 4.80%`):

| Escenario Macroeconómico | NPL Mes 12 | Δ NPL (bps) | Prov. Adicionales | Prov. Totales | Impacto CET1 | CET1 Post-Estrés |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Escenario Base (Consenso BCRP) | 4.39% | -40.5 bps | S/ -15.19 MM | S/ 164.73 MM | +30.4 bps | 12.80% |
| Adverso Moderado (Estanflación) | 4.90% | +10.2 bps | S/ +3.83 MM | S/ 183.75 MM | -7.7 bps | 12.42% |
| **Adverso Severo (Crisis / Recesión)** | **5.47%** | **+67.6 bps** | **S/ +25.34 MM** | **S/ 205.26 MM** | **-50.7 bps** | **11.99%** |

![Fan Chart e IRF](reports/figures/fig05_stress_fanchart_and_irf.png)
![Impacto Provisiones y CET1](reports/figures/fig06_niif9_capital_impact.png)

---

## 4. SQL Dimensional (DuckDB) y Contenerización

- Esquema relacional en [`sql/credit_risk_schema.sql`](sql/credit_risk_schema.sql) materializado vía [`src/sql_warehouse.py`](src/sql_warehouse.py) en `data/processed/credit_risk_dw.duckdb`: dimensiones `DIM_FECHA_MACRO` (192), `DIM_ESCENARIO_ESTRES` (3) y hechos `FACT_PANEL_MACRO_NPL` (180), `FACT_PROYECCIONES_NIIF9` (36), `FACT_BACKTEST_MODELOS` (8), con vistas `VW_RESUMEN_CAPITAL_BASILEA_III` y `VW_BACKTEST_OUT_OF_SAMPLE`.
- Imagen Docker lista en [`Dockerfile`](Dockerfile) exponiendo Streamlit en el puerto `8501` (`streamlit run app/streamlit_app.py`).
- **Dashboard Ejecutivo HTML Visual-First (`Actualización más reciente`):** [`src/build_executive_html_dashboard.py`](src/build_executive_html_dashboard.py) genera [`reports/dashboard_ejecutivo_stress_niif9.html`](reports/dashboard_ejecutivo_stress_niif9.html) (2 vistas en Chart.js sin servidor): *Estrés NIIF 9 & Capital CET1* (selector de escenario + sliders de Cartera, LGD y CET1 Inicial recalculando en vivo Fan Chart, Provisiones y Solvencia CET1) y *Backtesting & Hold-Out 2024* (NPL real vs. SARIMAX/AR(1)/Naive, RMSE y MAPE).

---

## 5. Reproducción en 3 Comandos

```bash
# 1. Crear entorno virtual e instalar dependencias
python -m venv .venv && .\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Ejecutar pipeline completo (Ingesta BCRP + Backtesting + Stress NIIF 9 + DuckDB + Dashboard HTML + PDF)
.\.venv\Scripts\python.exe run_pipeline.py; .\.venv\Scripts\python.exe src\build_executive_html_dashboard.py; .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py

# 3. Verificar lint y suite de pruebas unitarias
.\.venv\Scripts\python.exe -m ruff check src/ app/ tests/ run_pipeline.py --select E9,F63,F7,F82 && .\.venv\Scripts\python.exe -m pytest tests/ -v
```
