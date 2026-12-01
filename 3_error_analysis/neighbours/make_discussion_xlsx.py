# -*- coding: utf-8 -*-
"""Combine the discussion tables into one Excel workbook (one sheet per table)."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TAB = HERE / "discussion_summary" / "tables"
OUT = HERE / "discussion_summary" / "discussion_tables.xlsx"

with pd.ExcelWriter(OUT, engine="openpyxl") as writer:
    for csv in sorted(TAB.glob("T*.csv")):
        frame = pd.read_csv(csv)
        sheet = csv.stem.split("_")[0]
        frame.to_excel(writer, sheet_name=sheet, index=False)
        print(f"{sheet}: {frame.shape[0]} rows x {frame.shape[1]} cols")

print("saved", OUT)
