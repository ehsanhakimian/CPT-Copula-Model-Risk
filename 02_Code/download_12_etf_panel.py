#!/usr/bin/env python3
"""
Download and freeze a 12-ETF daily adjusted-price panel for reproducible research.

Universe:
SPY, QQQ, IWM, EFA, EEM, TLT, IEF, GLD, VNQ, HYG, XLF, XLK

Outputs:
12_ETF_Daily_Panel/
    daily_etf_prices.csv
    daily_etf_returns.csv
    DATA_MANIFEST.json
    SHA256SUMS.txt
and then:
    12_ETF_Daily_Panel.zip

Notes
-----
- Uses Yahoo Finance through yfinance.
- Uses Adjusted Close consistently for all ETFs.
- Computes daily log returns from adjusted prices.
- Keeps only the common complete calendar across all 12 ETFs.
- yfinance's `end` date is exclusive.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = ["SPY","QQQ","IWM","EFA","EEM","TLT","IEF","GLD","VNQ","HYG","XLF","XLK"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_adj_close(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no data.")

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        lvl1 = set(raw.columns.get_level_values(1))

        if "Adj Close" in lvl0:
            px = raw["Adj Close"].copy()
        elif "Adj Close" in lvl1:
            px = raw.xs("Adj Close", axis=1, level=1).copy()
        elif "Close" in lvl0:
            raise RuntimeError("Adjusted Close not found; refusing to silently use unadjusted Close.")
        else:
            raise RuntimeError(f"Could not identify Adjusted Close columns: {raw.columns[:10]}")
    else:
        # Defensive path; multi-ticker downloads should normally be MultiIndex.
        if "Adj Close" not in raw.columns:
            raise RuntimeError("Adjusted Close column not found.")
        px = raw[["Adj Close"]].copy()

    # Reorder and verify all requested tickers.
    missing = [t for t in TICKERS if t not in px.columns]
    if missing:
        raise RuntimeError(f"Missing tickers in downloaded data: {missing}")

    return px[TICKERS]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2007-01-01",
                   help="Download start date (default: 2007-01-01)")
    p.add_argument("--end", default="2026-11-25",
                   help="Exclusive end date (default: 2026-11-25, so data run through 2026-11-24)")
    p.add_argument("--out", default="12_ETF_Daily_Panel",
                   help="Output directory")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Downloading:", ", ".join(TICKERS))
    print(f"Requested window: {args.start} to {args.end} (end exclusive)")

    raw = yf.download(
        TICKERS,
        start=args.start,
        end=args.end,
        auto_adjust=False,
        actions=False,
        progress=True,
        group_by="column",
        threads=True,
    )

    prices = extract_adj_close(raw)
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "date"

    # Common-calendar panel: no missing values in any ETF.
    prices = prices.replace([np.inf, -np.inf], np.nan).dropna(how="any")

    if prices.empty:
        raise RuntimeError("No complete common-calendar observations remain after alignment.")

    # Daily log returns.
    returns = np.log(prices / prices.shift(1)).dropna(how="any")
    returns.index.name = "date"

    price_file = out / "daily_etf_prices.csv"
    ret_file = out / "daily_etf_returns.csv"

    prices.to_csv(price_file, float_format="%.10f")
    returns.to_csv(ret_file, float_format="%.12f")

    manifest = {
        "source": "Yahoo Finance via yfinance",
        "price_definition": "Adjusted Close",
        "return_definition": "daily log return = log(P_t / P_{t-1})",
        "calendar_rule": "complete common trading dates across all 12 ETFs",
        "tickers": TICKERS,
        "requested_start": args.start,
        "requested_end_exclusive": args.end,
        "price_first_date": str(prices.index.min().date()),
        "price_last_date": str(prices.index.max().date()),
        "return_first_date": str(returns.index.min().date()),
        "return_last_date": str(returns.index.max().date()),
        "price_rows": int(len(prices)),
        "return_rows": int(len(returns)),
        "n_assets": int(len(TICKERS)),
        "missing_values_prices": int(prices.isna().sum().sum()),
        "missing_values_returns": int(returns.isna().sum().sum()),
        "duplicate_dates_prices": int(prices.index.duplicated().sum()),
        "duplicate_dates_returns": int(returns.index.duplicated().sum()),
        "python_version": sys.version,
        "pandas_version": pd.__version__,
        "yfinance_version": getattr(yf, "__version__", "unknown"),
    }

    manifest_file = out / "DATA_MANIFEST.json"
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    checksum_file = out / "SHA256SUMS.txt"
    checksum_lines = [
        f"{sha256(price_file)}  {price_file.name}",
        f"{sha256(ret_file)}  {ret_file.name}",
        f"{sha256(manifest_file)}  {manifest_file.name}",
    ]
    checksum_file.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    zip_path = Path(f"{out.name}.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file():
                z.write(f, arcname=f"{out.name}/{f.name}")

    print("\nDONE")
    print(f"Prices:  {prices.shape}  {prices.index.min().date()} -> {prices.index.max().date()}")
    print(f"Returns: {returns.shape}  {returns.index.min().date()} -> {returns.index.max().date()}")
    print(f"Created: {zip_path.resolve()}")
    print("\nRetain this ZIP as a local data snapshot:")
    print(zip_path.name)


if __name__ == "__main__":
    main()
