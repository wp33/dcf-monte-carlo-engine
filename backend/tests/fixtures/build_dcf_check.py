"""Rebuild ``dcf_check.xlsx``. Every calculated cell is a formula, none come from the package.

Run ``uv run python tests/fixtures/build_dcf_check.py``, then open and save the file in Excel
or LibreOffice so that it stores the calculated values that the tests read.
"""

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

INPUTS = {
    "base_revenue": 1000,
    "net_debt": 200,
    "diluted_shares": 100,
    "tax_rate": 0.21,
    "sales_to_capital": 2.5,
    "terminal_roic": 0.12,
    "revenue_growth": 0.08,
    "ebit_margin": 0.22,
    "wacc": 0.09,
    "terminal_growth": 0.025,
}
REF = {name: f"$B${row}" for row, name in enumerate(INPUTS, start=2)}
BLUE, BOLD = Font(color="0000FF"), Font(bold=True)

workbook = Workbook()
workbook.remove(workbook.active)
for horizon in (5, 10):
    sheet = workbook.create_sheet(f"{horizon}-year")
    sheet.append(["Input", "Value"])
    for name, value in INPUTS.items():
        sheet.append([name, value])
        sheet.cell(sheet.max_row, 2).font = BLUE

    first, last = "E", get_column_letter(4 + horizon)
    labels = (
        "Year",
        "Growth",
        "Revenue",
        "EBIT",
        "Tax",
        "Reinvestment",
        "FCFF",
        "Discount factor",
        "Present value",
    )
    for row, label in enumerate(labels, start=1):
        sheet.cell(row, 4, label).font = BOLD
    for year in range(1, horizon + 1):
        c = get_column_letter(4 + year)
        prior = REF["base_revenue"] if year == 1 else f"{get_column_letter(3 + year)}3"
        g, tg = REF["revenue_growth"], REF["terminal_growth"]
        formulas = (
            year,
            f"={g}+({tg}-{g})*({c}1-1)/({horizon}-1)",
            f"={prior}*(1+{c}2)",
            f"={c}3*{REF['ebit_margin']}",
            f"=MAX({c}4,0)*{REF['tax_rate']}",
            f"=({c}3-{prior})/{REF['sales_to_capital']}",
            f"={c}4-{c}5-{c}6",
            f"=1/(1+{REF['wacc']})^{c}1",
            f"={c}7*{c}8",
        )
        for row, formula in enumerate(formulas, start=1):
            sheet.cell(row, 4 + year, formula)

    tg = REF["terminal_growth"]
    outputs = {
        "terminal_value": (
            f"=({last}4-{last}5)*(1+{tg})*(1-{tg}/{REF['terminal_roic']})/({REF['wacc']}-{tg})"
        ),
        "pv_terminal_value": f"=B13*{last}8",
        "enterprise_value": f"=SUM({first}9:{last}9)+B14",
        "equity_value": f"=B15-{REF['net_debt']}",
        "price_per_share": f"=MAX(B16,0)/{REF['diluted_shares']}",
    }
    for row, (name, formula) in enumerate(outputs.items(), start=13):
        sheet.cell(row, 1, name).font = BOLD
        sheet.cell(row, 2, formula)
    for cell in sheet[1][:2]:
        cell.font = BOLD
    sheet.column_dimensions["A"].width = 20
    sheet.column_dimensions["D"].width = 16

workbook.save(Path(__file__).with_name("dcf_check.xlsx"))
