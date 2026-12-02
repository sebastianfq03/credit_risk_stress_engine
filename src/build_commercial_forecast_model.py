"""
Generador del Modelo de Presupuesto Comercial (AOP), Rolling Forecast y Sensibilidad Macroeconómica
Genera un archivo Excel (.xlsx) corporativo con:
1. Tablero_Control_Ventas: Dashboard ejecutivo interactivo con selector de escenarios macro (BCRP),
   tarjetas KPI de cumplimiento de cuota, variance analysis y gráfico de proyección comercial.
2. Parametros_y_Escenarios: Supuestos comerciales (elasticidad PBI, pass-through tipo de cambio, margen base)
   y 4 escenarios macroeconómicos oficiales calibrados con datos BCRP.
3. Motor_Rolling_Forecast: Proyección mensualizada a 12 meses con estacionalidad de ventas,
   ajuste dinámico por variables macro y cálculo de P&L (Ingresos, Costo de Ventas y Margen Bruto).
4. Series_Historicas_BCRP: Base histórica mensual (2010 a 2024, 180 observaciones) con PBI, inflación,
   tipo de cambio, tasa de referencia y actividad comercial.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import LineChart, Reference

def build_forecast_model():
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    output_dir = base_dir / "dashboards_excel"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "Modelo_Forecast_Presupuesto_Comercial.xlsx"

    print("Cargando series históricas macroeconómicas del BCRP y proyecciones...")
    raw_path = data_dir / "raw" / "macro_npl_raw.csv"
    df_raw = pd.read_csv(raw_path)
    df_raw["date"] = pd.to_datetime(df_raw["date"])
    df_raw = df_raw.sort_values("date").reset_index(drop=True)
    print(f"Series históricas cargadas: {len(df_raw)} meses (desde {df_raw['date'].min().strftime('%Y-%m')} hasta {df_raw['date'].max().strftime('%Y-%m')}).")

    wb = openpyxl.Workbook()
    wb.remove(wb.active)  # Quitar hoja por defecto

    # Paleta Corporativa (Slate Executive / Financial Planning)
    c_navy = "1E3A8A"       # Azul corporativo profundo
    c_blue_dark = "1E293B"  # Pizarra oscura
    c_blue_light = "2563EB" # Azul royal secundario
    c_zebra = "F8FAFC"      # Alternancia de filas suave
    c_input_fill = "DBEAFE" # Color estándar de input editable
    c_kpi_fill = "F1F5F9"   # Fondo tarjeta KPI
    c_green_soft = "DCFCE7"
    c_green_dark = "166534"
    c_red_soft = "FEE2E2"
    c_red_dark = "991B1B"

    font_family = "Segoe UI"
    font_title = Font(name=font_family, size=15, bold=True, color="FFFFFF")
    font_subtitle = Font(name=font_family, size=10, italic=True, color="DBEAFE")
    font_sec_hdr = Font(name=font_family, size=11, bold=True, color="FFFFFF")
    font_bold = Font(name=font_family, size=10, bold=True, color="000000")
    font_regular = Font(name=font_family, size=10, color="000000")
    font_input = Font(name=font_family, size=11, bold=True, color="1E3A8A")
    font_kpi_val = Font(name=font_family, size=18, bold=True, color="1E3A8A")
    font_kpi_lbl = Font(name=font_family, size=9, bold=True, color="475569")

    thin_border_side = Side(style="thin", color="CBD5E1")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
    double_bottom = Border(bottom=Side(style="double", color="1E3A8A"), top=thin_border_side, left=thin_border_side, right=thin_border_side)
    box_border = Border(
        left=Side(style="medium", color="1E3A8A"),
        right=Side(style="medium", color="1E3A8A"),
        top=Side(style="medium", color="1E3A8A"),
        bottom=Side(style="medium", color="1E3A8A")
    )

    # -------------------------------------------------------------
    # HOJA 2: Parametros_y_Escenarios
    # -------------------------------------------------------------
    ws_param = wb.create_sheet(title="Parametros_y_Escenarios")
    ws_param.views.sheetView[0].showGridLines = True

    # Titulo
    ws_param.merge_cells("B2:G2")
    ws_param["B2"] = "SUPUESTOS COMERCIALES Y ESCENARIOS MACROECONÓMICOS (BCRP)"
    ws_param["B2"].font = font_title
    ws_param["B2"].fill = PatternFill(start_color=c_navy, end_color=c_navy, fill_type="solid")
    ws_param["B2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_param.row_dimensions[2].height = 34

    ws_param["B3"] = "Parámetros base de presupuestación comercial, elasticidades de demanda/costo y matriz de shocks macroeconómicos."
    ws_param["B3"].font = Font(name=font_family, size=9, italic=True, color="475569")

    # Tabla 1: Supuestos Comerciales de la Empresa
    ws_param.cell(row=5, column=2, value="1. SUPUESTOS BASE DE PRESUPUESTACIÓN (AOP)").font = font_bold
    param_headers = ["Parámetro de Negocio", "Valor Base", "Unidad", "Descripción Comercial"]
    for col_idx, h in enumerate(param_headers, start=2):
        c = ws_param.cell(row=6, column=col_idx, value=h)
        c.font = font_sec_hdr
        c.fill = PatternFill(start_color=c_blue_light, end_color=c_blue_light, fill_type="solid")
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = thin_border
    ws_param.row_dimensions[6].height = 24

    commercial_assumptions = [
        ("Meta Anual de Ventas / Cartera Presupuestada", 5000.0, "S/ MM", "Volumen total de facturación anual aprobado en el plan operativo anual."),
        ("Margen Bruto Objetivo Base", 0.30, "% s/ venta", "Margen comercial objetivo antes de gastos operativos (30% estándar retail/banca)."),
        ("Elasticidad de la Demanda al PBI Real", 0.85, "sensibilidad", "Por cada 1.0% de crecimiento en el PBI, la demanda comercial se expande en 0.85%."),
        ("Sensibilidad de Costos al Tipo de Cambio (FX Pass-Through)", 0.35, "sensibilidad", "Por cada 1.0% de devaluación cambiaria, el costo de venta sube 0.35% por insumos importados."),
        ("Elasticidad de Precios a la Inflación", 0.60, "sensibilidad", "Porcentaje de la inflación que la empresa puede trasladar al precio final sin destruir volumen.")
    ]

    for i, (p_name, p_val, p_unit, p_desc) in enumerate(commercial_assumptions, start=7):
        c_name = ws_param.cell(row=i, column=2, value=p_name)
        c_val = ws_param.cell(row=i, column=3, value=p_val)
        c_unit = ws_param.cell(row=i, column=4, value=p_unit)
        c_desc = ws_param.cell(row=i, column=5, value=p_desc)

        for cell in [c_name, c_unit, c_desc]:
            cell.font = font_regular
            cell.border = thin_border
            cell.alignment = Alignment(vertical="center")

        c_val.font = font_input
        c_val.fill = PatternFill(start_color=c_input_fill, end_color=c_input_fill, fill_type="solid")
        c_val.border = box_border
        c_val.alignment = Alignment(horizontal="right", vertical="center")

        if p_unit == "S/ MM":
            c_val.number_format = "$#,##0.0"
        elif "%" in p_unit:
            c_val.number_format = "0.0%"
        else:
            c_val.number_format = "0.00"
        ws_param.row_dimensions[i].height = 22

    # Tabla 2: Matriz de Escenarios Macroeconómicos (BCRP)
    ws_param.cell(row=14, column=2, value="2. MATRIZ DE ESCENARIOS MACROECONÓMICOS DE ESTRÉS (HORIZONTE 12 MESES)").font = font_bold
    scenario_headers = ["ID", "Escenario Macroeconómico", "Crecimiento PBI (%)", "Inflación 12M (%)", "Tipo de Cambio (S/)", "Ajuste Demanda %", "Ajuste Costo %"]
    for col_idx, h in enumerate(scenario_headers, start=2):
        c = ws_param.cell(row=15, column=col_idx, value=h)
        c.font = font_sec_hdr
        c.fill = PatternFill(start_color=c_navy, end_color=c_navy, fill_type="solid")
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = thin_border
    ws_param.row_dimensions[15].height = 24

    scenarios = [
        (1, "1. Escenario Base (Consenso BCRP)", 0.031, 0.020, 3.75, "=(D16-0.030)*$C$9", "=((F16-3.75)/3.75)*$C$10"),
        (2, "2. Estanflación (Dólar Alto y Presión de Costos)", 0.012, 0.045, 3.92, "=(D17-0.030)*$C$9", "=((F17-3.75)/3.75)*$C$10"),
        (3, "3. Recesión Severa (Shock de Demanda)", -0.015, 0.058, 4.10, "=(D18-0.030)*$C$9", "=((F18-3.75)/3.75)*$C$10"),
        (4, "4. Expansión Comercial Acelerada", 0.045, 0.018, 3.65, "=(D19-0.030)*$C$9", "=((F19-3.75)/3.75)*$C$10")
    ]

    for i, (sc_id, sc_name, gdp, infl, fx, adj_dem, adj_cost) in enumerate(scenarios, start=16):
        ws_param.cell(row=i, column=2, value=sc_id).alignment = Alignment(horizontal="center")
        ws_param.cell(row=i, column=3, value=sc_name).alignment = Alignment(horizontal="left")
        
        c_gdp = ws_param.cell(row=i, column=4, value=gdp)
        c_gdp.number_format = "0.0%"
        c_gdp.alignment = Alignment(horizontal="right")

        c_inf = ws_param.cell(row=i, column=5, value=infl)
        c_inf.number_format = "0.0%"
        c_inf.alignment = Alignment(horizontal="right")

        c_fx = ws_param.cell(row=i, column=6, value=fx)
        c_fx.number_format = "0.00"
        c_fx.alignment = Alignment(horizontal="right")

        c_ad = ws_param.cell(row=i, column=7, value=adj_dem)
        c_ad.number_format = "0.0%"
        c_ad.alignment = Alignment(horizontal="right")

        c_ac = ws_param.cell(row=i, column=8, value=adj_cost)
        c_ac.number_format = "0.0%"
        c_ac.alignment = Alignment(horizontal="right")

        for c_k in range(2, 9):
            ws_param.cell(row=i, column=c_k).border = thin_border
            ws_param.cell(row=i, column=c_k).font = font_regular
        ws_param.row_dimensions[i].height = 22

    ws_param.column_dimensions["B"].width = 6
    ws_param.column_dimensions["C"].width = 46
    ws_param.column_dimensions["D"].width = 20
    ws_param.column_dimensions["E"].width = 20
    ws_param.column_dimensions["F"].width = 20
    ws_param.column_dimensions["G"].width = 20
    ws_param.column_dimensions["H"].width = 20

    # -------------------------------------------------------------
    # HOJA 3: Motor_Rolling_Forecast
    # -------------------------------------------------------------
    ws_motor = wb.create_sheet(title="Motor_Rolling_Forecast")
    ws_motor.views.sheetView[0].showGridLines = True

    ws_motor.merge_cells("A1:K1")
    ws_motor["A1"] = "PROYECCIÓN MENSUALIZADA DE VENTAS, COSTOS Y MARGEN BRUTO A 12 MESES"
    ws_motor["A1"].font = font_title
    ws_motor["A1"].fill = PatternFill(start_color=c_navy, end_color=c_navy, fill_type="solid")
    ws_motor["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_motor.row_dimensions[1].height = 32

    motor_headers = [
        "Mes (Horizonte)",
        "Fecha",
        "Estacionalidad Comercial",
        "Presupuesto Base (S/ MM)",
        "Ajuste Macro Seleccionado",
        "Forecast Comercial (S/ MM)",
        "Brecha vs Ppt (S/ MM)",
        "% Cumplimiento Cuota",
        "Costo de Ventas (S/ MM)",
        "Margen Bruto (S/ MM)",
        "Margen Bruto (%)"
    ]

    for col_idx, h in enumerate(motor_headers, start=1):
        cell = ws_motor.cell(row=3, column=col_idx, value=h)
        cell.font = font_sec_hdr
        cell.fill = PatternFill(start_color=c_blue_light, end_color=c_blue_light, fill_type="solid")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border
    ws_motor.row_dimensions[3].height = 30

    # Factores típicos de estacionalidad mensual para Perú (Suma = 12.0)
    # Picos en Julio (Gratificación Fiestas Patrias) y Diciembre (Navidad)
    seasonality = [
        ("M1", "2025-01-01", 0.90),
        ("M2", "2025-02-01", 0.88),
        ("M3", "2025-03-01", 0.96),
        ("M4", "2025-04-01", 0.94),
        ("M5", "2025-05-01", 1.02), # Campaña Día de la Madre
        ("M6", "2025-06-01", 0.98),
        ("M7", "2025-07-01", 1.18), # Pico Fiestas Patrias
        ("M8", "2025-08-01", 0.95),
        ("M9", "2025-09-01", 0.96),
        ("M10", "2025-10-01", 0.99),
        ("M11", "2025-11-01", 1.04), # Black Friday / Preventa Navideña
        ("M12", "2025-12-01", 1.20)  # Campaña Navideña
    ]

    for idx, (m_id, f_date, s_factor) in enumerate(seasonality, start=1):
        r_i = 3 + idx
        ws_motor.cell(row=r_i, column=1, value=m_id).alignment = Alignment(horizontal="center")
        ws_motor.cell(row=r_i, column=2, value=f_date).alignment = Alignment(horizontal="center")

        c_seas = ws_motor.cell(row=r_i, column=3, value=s_factor)
        c_seas.number_format = "0.00"
        c_seas.alignment = Alignment(horizontal="right")

        # Presupuesto Base = (Meta Anual Parametros C7 / 12) * Estacionalidad
        c_ppt = ws_motor.cell(row=r_i, column=4, value=f"=(Parametros_y_Escenarios!$C$7/12)*C{r_i}")
        c_ppt.number_format = "$#,##0.0"
        c_ppt.alignment = Alignment(horizontal="right")

        # Ajuste Macro = VLOOKUP del ID de escenario en Tablero_Control_Ventas celda D6
        # Ajuste Demanda está en columna 7 de la tabla de escenarios (Parametros_y_Escenarios B16:H19)
        c_adj = ws_motor.cell(row=r_i, column=5, value=f"=VLOOKUP(Tablero_Control_Ventas!$D$6, Parametros_y_Escenarios!$B$16:$H$19, 6, FALSE)")
        c_adj.number_format = "0.0%"
        c_adj.alignment = Alignment(horizontal="right")

        # Forecast Comercial = Presupuesto Base * (1 + Ajuste Macro)
        c_fcst = ws_motor.cell(row=r_i, column=6, value=f"=D{r_i}*(1+E{r_i})")
        c_fcst.number_format = "$#,##0.0"
        c_fcst.alignment = Alignment(horizontal="right")

        # Brecha vs Ppt = Forecast - Presupuesto
        c_gap = ws_motor.cell(row=r_i, column=7, value=f"=F{r_i}-D{r_i}")
        c_gap.number_format = "$#,##0.0"
        c_gap.alignment = Alignment(horizontal="right")

        # % Cumplimiento Cuota = Forecast / Presupuesto
        c_cump = ws_motor.cell(row=r_i, column=8, value=f"=F{r_i}/D{r_i}")
        c_cump.number_format = "0.0%"
        c_cump.alignment = Alignment(horizontal="right")

        # Costo de Ventas = Forecast * (1 - Margen Base C8) * (1 + Ajuste Costo Macro)
        # Ajuste Costo está en columna 8 de la tabla de escenarios
        c_cost = ws_motor.cell(
            row=r_i, column=9,
            value=f"=F{r_i}*(1-Parametros_y_Escenarios!$C$8)*(1+VLOOKUP(Tablero_Control_Ventas!$D$6, Parametros_y_Escenarios!$B$16:$H$19, 7, FALSE))"
        )
        c_cost.number_format = "$#,##0.0"
        c_cost.alignment = Alignment(horizontal="right")

        # Margen Bruto Soles = Forecast - Costo de Ventas
        c_mg_sol = ws_motor.cell(row=r_i, column=10, value=f"=F{r_i}-I{r_i}")
        c_mg_sol.number_format = "$#,##0.0"
        c_mg_sol.alignment = Alignment(horizontal="right")

        # Margen Bruto % = Margen Soles / Forecast
        c_mg_pct = ws_motor.cell(row=r_i, column=11, value=f"=J{r_i}/F{r_i}")
        c_mg_pct.number_format = "0.0%"
        c_mg_pct.alignment = Alignment(horizontal="right")

        for c_k in range(1, 12):
            cell = ws_motor.cell(row=r_i, column=c_k)
            cell.font = font_regular
            cell.border = thin_border
            if idx % 2 == 0:
                cell.fill = PatternFill(start_color=c_zebra, end_color=c_zebra, fill_type="solid")
        ws_motor.row_dimensions[r_i].height = 20

    # Fila de Totales Anuales
    tot_row = 16
    ws_motor.cell(row=tot_row, column=1, value="TOTAL ANUAL").font = font_bold
    ws_motor.cell(row=tot_row, column=1).border = double_bottom
    ws_motor.cell(row=tot_row, column=2, value="").border = double_bottom
    ws_motor.cell(row=tot_row, column=3, value="=SUM(C4:C15)").number_format = "0.00"
    ws_motor.cell(row=tot_row, column=3).font = font_bold
    ws_motor.cell(row=tot_row, column=3).border = double_bottom

    ws_motor.cell(row=tot_row, column=4, value="=SUM(D4:D15)").number_format = "$#,##0.0"
    ws_motor.cell(row=tot_row, column=4).font = font_bold
    ws_motor.cell(row=tot_row, column=4).border = double_bottom

    ws_motor.cell(row=tot_row, column=5, value="=AVERAGE(E4:E15)").number_format = "0.0%"
    ws_motor.cell(row=tot_row, column=5).font = font_bold
    ws_motor.cell(row=tot_row, column=5).border = double_bottom

    ws_motor.cell(row=tot_row, column=6, value="=SUM(F4:F15)").number_format = "$#,##0.0"
    ws_motor.cell(row=tot_row, column=6).font = font_bold
    ws_motor.cell(row=tot_row, column=6).border = double_bottom

    ws_motor.cell(row=tot_row, column=7, value="=SUM(G4:G15)").number_format = "$#,##0.0"
    ws_motor.cell(row=tot_row, column=7).font = font_bold
    ws_motor.cell(row=tot_row, column=7).border = double_bottom

    ws_motor.cell(row=tot_row, column=8, value="=F16/D16").number_format = "0.0%"
    ws_motor.cell(row=tot_row, column=8).font = font_bold
    ws_motor.cell(row=tot_row, column=8).border = double_bottom

    ws_motor.cell(row=tot_row, column=9, value="=SUM(I4:I15)").number_format = "$#,##0.0"
    ws_motor.cell(row=tot_row, column=9).font = font_bold
    ws_motor.cell(row=tot_row, column=9).border = double_bottom

    ws_motor.cell(row=tot_row, column=10, value="=SUM(J4:J15)").number_format = "$#,##0.0"
    ws_motor.cell(row=tot_row, column=10).font = font_bold
    ws_motor.cell(row=tot_row, column=10).border = double_bottom

    ws_motor.cell(row=tot_row, column=11, value="=J16/F16").number_format = "0.0%"
    ws_motor.cell(row=tot_row, column=11).font = font_bold
    ws_motor.cell(row=tot_row, column=11).border = double_bottom
    ws_motor.row_dimensions[tot_row].height = 24

    for c_letter in ["A", "B", "C", "E", "H", "K"]:
        ws_motor.column_dimensions[c_letter].width = 16
    for c_letter in ["D", "F", "G", "I", "J"]:
        ws_motor.column_dimensions[c_letter].width = 20

    # -------------------------------------------------------------
    # HOJA 1: Tablero_Control_Ventas (Dashboard de Control Comercial)
    # -------------------------------------------------------------
    ws_dash = wb.create_sheet(title="Tablero_Control_Ventas", index=0)
    ws_dash.views.sheetView[0].showGridLines = False

    # Header Principal
    ws_dash.merge_cells("B2:L3")
    dash_title = ws_dash["B2"]
    dash_title.value = "PLANNING & COMMERCIAL REVENUE — PRESUPUESTO Y ROLLING FORECAST"
    dash_title.font = font_title
    dash_title.fill = PatternFill(start_color=c_navy, end_color=c_navy, fill_type="solid")
    dash_title.alignment = Alignment(horizontal="center", vertical="center")

    ws_dash.merge_cells("B4:L4")
    dash_sub = ws_dash["B4"]
    dash_sub.value = "Monitoreo Mensual de Cuotas de Venta, Variance Analysis y Sensibilidad Macroeconómica (BCRP)"
    dash_sub.font = font_subtitle
    dash_sub.fill = PatternFill(start_color=c_blue_dark, end_color=c_blue_dark, fill_type="solid")
    dash_sub.alignment = Alignment(horizontal="center", vertical="center")
    ws_dash.row_dimensions[2].height = 24
    ws_dash.row_dimensions[3].height = 24
    ws_dash.row_dimensions[4].height = 20

    # Selector de Escenario Macro en celda interactiva
    ws_dash.merge_cells("B6:C6")
    ws_dash["B6"] = "ESCENARIO MACRO (BCRP):"
    ws_dash["B6"].font = font_bold
    ws_dash["B6"].fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws_dash["B6"].alignment = Alignment(horizontal="center", vertical="center")
    ws_dash["B6"].border = thin_border

    c_sc_id = ws_dash["D6"]
    c_sc_id.value = 1  # 1 = Escenario Base (Consenso BCRP)
    c_sc_id.font = Font(name=font_family, size=13, bold=True, color="1E3A8A")
    c_sc_id.fill = PatternFill(start_color=c_input_fill, end_color=c_input_fill, fill_type="solid")
    c_sc_id.border = box_border
    c_sc_id.alignment = Alignment(horizontal="center", vertical="center")

    ws_dash.merge_cells("E6:H6")
    c_sc_desc = ws_dash["E6"]
    c_sc_desc.value = '=VLOOKUP(D6, Parametros_y_Escenarios!B16:C19, 2, FALSE)'
    c_sc_desc.font = Font(name=font_family, size=11, bold=True, color="1E293B")
    c_sc_desc.fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    c_sc_desc.alignment = Alignment(vertical="center", indent=1)
    c_sc_desc.border = thin_border

    ws_dash.merge_cells("I6:L6")
    ws_dash["I6"] = "Ingrese 1 (Base BCRP), 2 (Estanflación), 3 (Recesión) o 4 (Expansión) para simular el impacto en ventas."
    ws_dash["I6"].font = Font(name=font_family, size=8.5, italic=True, color="475569")
    ws_dash["I6"].alignment = Alignment(vertical="center", indent=1)
    ws_dash.row_dimensions[6].height = 28

    # 4 TARJETAS KPI COMERCIALES
    # Tarjeta 1: Presupuesto Anual (AOP)
    ws_dash.merge_cells("B8:C8")
    ws_dash["B8"] = "PRESUPUESTO ANUAL (AOP)"
    ws_dash["B8"].font = font_kpi_lbl
    ws_dash["B8"].fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws_dash["B8"].alignment = Alignment(horizontal="center")

    ws_dash.merge_cells("B9:C10")
    k1 = ws_dash["B9"]
    k1.value = '=Motor_Rolling_Forecast!D16'
    k1.font = font_kpi_val
    k1.number_format = "$#,##0.0"
    k1.alignment = Alignment(horizontal="center", vertical="center")
    k1.fill = PatternFill(start_color=c_kpi_fill, end_color=c_kpi_fill, fill_type="solid")
    for r in range(8, 11):
        for c in range(2, 4):
            ws_dash.cell(row=r, column=c).border = thin_border

    # Tarjeta 2: Rolling Forecast Proyectado
    ws_dash.merge_cells("E8:F8")
    ws_dash["E8"] = "ROLLING FORECAST ANUAL"
    ws_dash["E8"].font = font_kpi_lbl
    ws_dash["E8"].fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws_dash["E8"].alignment = Alignment(horizontal="center")

    ws_dash.merge_cells("E9:F10")
    k2 = ws_dash["E9"]
    k2.value = '=Motor_Rolling_Forecast!F16'
    k2.font = font_kpi_val
    k2.number_format = "$#,##0.0"
    k2.alignment = Alignment(horizontal="center", vertical="center")
    k2.fill = PatternFill(start_color=c_kpi_fill, end_color=c_kpi_fill, fill_type="solid")
    for r in range(8, 11):
        for c in range(5, 7):
            ws_dash.cell(row=r, column=c).border = thin_border

    # Tarjeta 3: Brecha Comercial vs Meta
    ws_dash.merge_cells("H8:I8")
    ws_dash["H8"] = "BRECHA VS PRESUPUESTO (GAP)"
    ws_dash["H8"].font = font_kpi_lbl
    ws_dash["H8"].fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws_dash["H8"].alignment = Alignment(horizontal="center")

    ws_dash.merge_cells("H9:I10")
    k3 = ws_dash["H9"]
    k3.value = '=Motor_Rolling_Forecast!G16'
    k3.font = Font(name=font_family, size=18, bold=True, color=c_navy)
    k3.number_format = "$#,##0.0"
    k3.alignment = Alignment(horizontal="center", vertical="center")
    k3.fill = PatternFill(start_color=c_kpi_fill, end_color=c_kpi_fill, fill_type="solid")
    for r in range(8, 11):
        for c in range(8, 10):
            ws_dash.cell(row=r, column=c).border = thin_border

    # Tarjeta 4: Cumplimiento de Cuota Comercial (%)
    ws_dash.merge_cells("K8:L8")
    ws_dash["K8"] = "% CUMPLIMIENTO CUOTA"
    ws_dash["K8"].font = font_kpi_lbl
    ws_dash["K8"].fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws_dash["K8"].alignment = Alignment(horizontal="center")

    ws_dash.merge_cells("K9:L10")
    k4 = ws_dash["K9"]
    k4.value = '=Motor_Rolling_Forecast!H16'
    k4.font = Font(name=font_family, size=18, bold=True, color=c_green_dark)
    k4.number_format = "0.0%"
    k4.alignment = Alignment(horizontal="center", vertical="center")
    k4.fill = PatternFill(start_color=c_green_soft, end_color=c_green_soft, fill_type="solid")
    for r in range(8, 11):
        for c in range(11, 13):
            ws_dash.cell(row=r, column=c).border = thin_border

    # TABLA RESUMEN MENSUAL EN EL DASHBOARD
    ws_dash.merge_cells("B12:G12")
    ws_dash["B12"] = "SEGUIMIENTO MENSUAL DE VENTAS Y CUMPLIMIENTO (S/ MM)"
    ws_dash["B12"].font = font_sec_hdr
    ws_dash["B12"].fill = PatternFill(start_color=c_blue_light, end_color=c_blue_light, fill_type="solid")
    ws_dash["B12"].alignment = Alignment(horizontal="left", indent=1)

    dash_headers = ["Mes", "Presupuesto", "Rolling Forecast", "Brecha (Gap)", "% Cumplimiento", "Margen Bruto (%)"]
    for c_i, h in enumerate(dash_headers, start=2):
        c = ws_dash.cell(row=13, column=c_i, value=h)
        c.font = font_bold
        c.fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
        c.alignment = Alignment(horizontal="center")
        c.border = thin_border
    ws_dash.row_dimensions[13].height = 22

    for m in range(1, 13):
        r_idx = 13 + m
        motor_r = 3 + m
        ws_dash.cell(row=r_idx, column=2, value=f"=Motor_Rolling_Forecast!A{motor_r}").alignment = Alignment(horizontal="center")
        ws_dash.cell(row=r_idx, column=3, value=f"=Motor_Rolling_Forecast!D{motor_r}").number_format = "$#,##0.0"
        ws_dash.cell(row=r_idx, column=4, value=f"=Motor_Rolling_Forecast!F{motor_r}").number_format = "$#,##0.0"
        ws_dash.cell(row=r_idx, column=5, value=f"=Motor_Rolling_Forecast!G{motor_r}").number_format = "$#,##0.0"
        ws_dash.cell(row=r_idx, column=6, value=f"=Motor_Rolling_Forecast!H{motor_r}").number_format = "0.0%"
        ws_dash.cell(row=r_idx, column=7, value=f"=Motor_Rolling_Forecast!K{motor_r}").number_format = "0.0%"

        for c_k in range(2, 8):
            c_target = ws_dash.cell(row=r_idx, column=c_k)
            c_target.border = thin_border
            if m % 2 == 0:
                c_target.fill = PatternFill(start_color=c_zebra, end_color=c_zebra, fill_type="solid")
        ws_dash.row_dimensions[r_idx].height = 19

    # Fila de Totales en el Dashboard
    tot_d_row = 26
    ws_dash.cell(row=tot_d_row, column=2, value="TOTAL").font = font_bold
    ws_dash.cell(row=tot_d_row, column=2).border = double_bottom
    ws_dash.cell(row=tot_d_row, column=3, value="=Motor_Rolling_Forecast!D16").number_format = "$#,##0.0"
    ws_dash.cell(row=tot_d_row, column=3).font = font_bold
    ws_dash.cell(row=tot_d_row, column=3).border = double_bottom
    ws_dash.cell(row=tot_d_row, column=4, value="=Motor_Rolling_Forecast!F16").number_format = "$#,##0.0"
    ws_dash.cell(row=tot_d_row, column=4).font = font_bold
    ws_dash.cell(row=tot_d_row, column=4).border = double_bottom
    ws_dash.cell(row=tot_d_row, column=5, value="=Motor_Rolling_Forecast!G16").number_format = "$#,##0.0"
    ws_dash.cell(row=tot_d_row, column=5).font = font_bold
    ws_dash.cell(row=tot_d_row, column=5).border = double_bottom
    ws_dash.cell(row=tot_d_row, column=6, value="=Motor_Rolling_Forecast!H16").number_format = "0.0%"
    ws_dash.cell(row=tot_d_row, column=6).font = font_bold
    ws_dash.cell(row=tot_d_row, column=6).border = double_bottom
    ws_dash.cell(row=tot_d_row, column=7, value="=Motor_Rolling_Forecast!K16").number_format = "0.0%"
    ws_dash.cell(row=tot_d_row, column=7).font = font_bold
    ws_dash.cell(row=tot_d_row, column=7).border = double_bottom

    # TABLA DE VARIANCE ANALYSIS (DESCOMPOSICIÓN DE BRECHA FINANCIERA)
    ws_dash.merge_cells("I12:L12")
    ws_dash["I12"] = "VARIANCE ANALYSIS: DESCOMPOSICIÓN DE BRECHA"
    ws_dash["I12"].font = font_sec_hdr
    ws_dash["I12"].fill = PatternFill(start_color=c_blue_light, end_color=c_blue_light, fill_type="solid")
    ws_dash["I12"].alignment = Alignment(horizontal="center")

    ws_dash.merge_cells("I13:L13")
    ws_dash["I13"] = "Explicación cuantitativa del desvío frente a la meta anual"
    ws_dash["I13"].font = Font(name=font_family, size=8.5, italic=True)
    ws_dash["I13"].alignment = Alignment(horizontal="center")

    var_breakdown = [
        ("Brecha Bruta de Ventas (Forecast - Ppt)", "=E26-D26", "$#,##0.0"),
        ("(-) Impacto de Contracción de Volumen Macro", "=(D26*VLOOKUP(D6, Parametros_y_Escenarios!B16:H19, 6, FALSE))", "$#,##0.0"),
        ("(-) Sobrecosto por Devaluación Cambiaria (FX)", "=(Motor_Rolling_Forecast!I16 - (E26*(1-Parametros_y_Escenarios!C8)))", "$#,##0.0"),
        ("Margen Bruto Resultante en Soles", "=Motor_Rolling_Forecast!J16", "$#,##0.0"),
        ("Variación de Margen Bruto (puntos porcentuales)", "=(Motor_Rolling_Forecast!K16 - Parametros_y_Escenarios!C8)*100", "0.0 pp")
    ]

    for idx_v, (v_label, v_form, v_fmt) in enumerate(var_breakdown, start=15):
        ws_dash.merge_cells(f"I{idx_v}:K{idx_v}")
        c_lbl = ws_dash[f"I{idx_v}"]
        c_lbl.value = v_label
        c_lbl.font = font_bold if "Resultante" in v_label or "Brecha" in v_label else font_regular
        c_lbl.alignment = Alignment(vertical="center", indent=1)
        c_lbl.border = thin_border

        c_v = ws_dash[f"L{idx_v}"]
        c_v.value = v_form
        c_v.font = font_bold
        c_v.number_format = v_fmt
        c_v.alignment = Alignment(horizontal="right", vertical="center")
        c_v.border = thin_border
        if "Resultante" in v_label:
            c_v.fill = PatternFill(start_color=c_green_soft, end_color=c_green_soft, fill_type="solid")
            c_lbl.fill = PatternFill(start_color=c_green_soft, end_color=c_green_soft, fill_type="solid")
        ws_dash.row_dimensions[idx_v].height = 22

    # GRÁFICO DE LÍNEAS: Presupuesto vs Forecast Móvil
    chart = LineChart()
    chart.title = "Dinámica Estacional: Presupuesto vs. Rolling Forecast (S/ MM)"
    chart.style = 13
    chart.y_axis.title = "Ventas Mensuales (S/ MM)"
    chart.x_axis.title = "Mes"
    chart.width = 18
    chart.height = 10

    data_ref = Reference(ws_dash, min_col=3, min_row=13, max_col=4, max_row=25)
    cats_ref = Reference(ws_dash, min_col=2, min_row=14, max_row=25)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    ws_dash.add_chart(chart, "B28")

    ws_dash.column_dimensions["A"].width = 3
    ws_dash.column_dimensions["B"].width = 12
    ws_dash.column_dimensions["C"].width = 18
    ws_dash.column_dimensions["D"].width = 20
    ws_dash.column_dimensions["E"].width = 18
    ws_dash.column_dimensions["F"].width = 18
    ws_dash.column_dimensions["G"].width = 18
    ws_dash.column_dimensions["H"].width = 4
    ws_dash.column_dimensions["I"].width = 14
    ws_dash.column_dimensions["J"].width = 14
    ws_dash.column_dimensions["K"].width = 14
    ws_dash.column_dimensions["L"].width = 18

    # -------------------------------------------------------------
    # HOJA 4: Series_Historicas_BCRP (180 meses reales)
    # -------------------------------------------------------------
    ws_hist = wb.create_sheet(title="Series_Historicas_BCRP")
    ws_hist.views.sheetView[0].showGridLines = True

    hist_cols = [
        ("FECHA", "date"),
        ("PBI_REAL_INDICE", "gdp_index"),
        ("INFLACION_12M_PCT", "inflation_12m"),
        ("TIPO_CAMBIO_SOLES", "fx_rate"),
        ("TASA_REFERENCIA_BCRP", "policy_rate"),
        ("MOROSIDAD_CREDITOS_PCT", "npl_consumer")
    ]

    for col_idx, (col_name, _) in enumerate(hist_cols, start=1):
        cell = ws_hist.cell(row=1, column=col_idx, value=col_name)
        cell.font = font_sec_hdr
        cell.fill = PatternFill(start_color=c_navy, end_color=c_navy, fill_type="solid")
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws_hist.row_dimensions[1].height = 25

    print(f"Escribiendo {len(df_raw)} observaciones históricas del BCRP...")
    for r_i, (_, row_data) in enumerate(df_raw.iterrows(), start=2):
        c_date = ws_hist.cell(row=r_i, column=1, value=row_data["date"].strftime("%Y-%m-%d"))
        c_date.alignment = Alignment(horizontal="center")

        c_gdp = ws_hist.cell(row=r_i, column=2, value=float(row_data["gdp_index"]))
        c_gdp.number_format = "0.00"

        c_inf = ws_hist.cell(row=r_i, column=3, value=float(row_data["inflation_12m"]) / 100.0)
        c_inf.number_format = "0.0%"

        c_fx = ws_hist.cell(row=r_i, column=4, value=float(row_data["fx_rate"]))
        c_fx.number_format = "0.0000"

        c_pol = ws_hist.cell(row=r_i, column=5, value=float(row_data["policy_rate"]) / 100.0)
        c_pol.number_format = "0.00%"

        c_npl = ws_hist.cell(row=r_i, column=6, value=float(row_data["npl_consumer"]) / 100.0)
        c_npl.number_format = "0.00%"

        if r_i % 2 == 0:
            for c_k in range(1, 7):
                ws_hist.cell(row=r_i, column=c_k).fill = PatternFill(start_color=c_zebra, end_color=c_zebra, fill_type="solid")

    ws_hist.auto_filter.ref = f"A1:F{len(df_raw)+1}"
    for col_l in ["A", "B", "C", "D", "E", "F"]:
        ws_hist.column_dimensions[col_l].width = 24

    print("Guardando libro Excel de Forecast Comercial...")
    wb.save(output_file)
    print(f"Libro guardado exitosamente en: {output_file}")
    return output_file

if __name__ == "__main__":
    build_forecast_model()
