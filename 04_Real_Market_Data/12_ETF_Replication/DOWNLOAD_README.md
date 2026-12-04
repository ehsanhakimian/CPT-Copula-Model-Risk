# 12-ETF frozen panel downloader

Universe:
SPY, QQQ, IWM, EFA, EEM, TLT, IEF, GLD, VNQ, HYG, XLF, XLK

## Ubuntu commands

```bash
python3 -m venv etf12_env
source etf12_env/bin/activate
pip install -r requirements.txt
python download_12_etf_panel.py
```

The script creates:

- `12_ETF_Daily_Panel/daily_etf_prices.csv`
- `12_ETF_Daily_Panel/daily_etf_returns.csv`
- `12_ETF_Daily_Panel/DATA_MANIFEST.json`
- `12_ETF_Daily_Panel/SHA256SUMS.txt`
- `12_ETF_Daily_Panel.zip`

Retain `12_ETF_Daily_Panel.zip` as a local snapshot for reproducibility.

The default `--end 2026-11-25` is exclusive, so the frozen sample includes data
through 2026-11-24 if Yahoo Finance has that trading day available.

To use another frozen end date:

```bash
python download_12_etf_panel.py --end 2026-11-25
```
