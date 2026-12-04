# Copula Model Risk in Prospect-Theoretic Portfolios

Computational materials for the manuscript. This starter archive contains the original acquisition and analysis scripts, controlled-validation outputs, and data manifests/checksums. It does not contain frozen vendor price or return series or real-market numerical outputs. Those items are retained separately pending confirmation of redistribution rights. The full empirical verification script requires the full frozen archive and will not run against this starter alone.

## Setup
From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r 02_Code/requirements.txt
```

## Market data
The data source is Yahoo Finance via yfinance. The original acquisition scripts are included unchanged:

```bash
python 02_Code/download_sector_etf_panel.py
python 02_Code/download_12_etf_panel.py
```

These scripts write new downloads to `sector_etf_frozen_panel/` and `12_ETF_Daily_Panel/`, respectively. New downloads are not necessarily identical to the frozen inputs. The manifests and checksums identify the original snapshots. Do not overwrite or redistribute the frozen inputs without authorization. The primary panel uses simple returns; the twelve-ETF panel uses log returns. The original analysis code accepts returns as supplied; the effect of this difference should be checked when comparing empirical results.

## Validation and empirical runs
The original scripts are in `02_Code/`. Use `python 02_Code/real_market_cpt_regret.py --help` for the empirical engine options. Exact reproduction additionally requires the original frozen input files and corresponding run settings retained in the complete reproducibility archive. Controlled-validation outputs are in `03_Controlled_Validation/`.

This is a partial public-sharing candidate, not the complete replication archive. Review rights to the code and materials before publishing. No license to third-party market data is granted here.
