#!/usr/bin/env python3
"""Build the preferred independent real-market panel for the revised paper.

Run this on a machine with internet access. It downloads adjusted daily prices for
nine long-history US sector SPDR ETFs and writes both prices and simple returns.
The file is intended to be frozen before the empirical model comparison is run.
"""
from pathlib import Path
import json
import pandas as pd
import yfinance as yf

TICKERS = ["XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY"]
START = "1999-01-01"
END = "2026-11-01"  # end is exclusive in yfinance
OUT = Path("sector_etf_frozen_panel")
OUT.mkdir(exist_ok=True)

raw = yf.download(TICKERS, start=START, end=END, auto_adjust=True,
                  progress=False, group_by="column", threads=False)
if isinstance(raw.columns, pd.MultiIndex):
    if "Close" not in raw.columns.get_level_values(0):
        raise RuntimeError("Close field missing from yfinance output")
    px = raw["Close"].copy()
else:
    px = raw.copy()
px = px[TICKERS].dropna(how="any")
ret = px.pct_change().dropna(how="any")
px.index.name = "date"; ret.index.name = "date"
px.to_csv(OUT / "sector_etf_adjusted_prices.csv")
ret.to_csv(OUT / "sector_etf_daily_returns.csv")
meta = {
    "tickers": TICKERS,
    "requested_start": START,
    "requested_end_exclusive": END,
    "first_common_price_date": str(px.index.min().date()),
    "last_common_price_date": str(px.index.max().date()),
    "n_price_rows": int(len(px)),
    "n_return_rows": int(len(ret)),
    "source": "Yahoo Finance via yfinance; auto_adjust=True",
    "note": "Freeze these files before model selection; do not refresh after seeing test results."
}
(OUT / "DATA_MANIFEST.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
