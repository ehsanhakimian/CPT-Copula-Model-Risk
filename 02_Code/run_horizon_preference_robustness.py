#!/usr/bin/env python3
"""Run the real-market CPT comparison over holding horizons and preference regimes.

This wrapper does not change the underlying model-selection chronology. It simply
repeats the frozen empirical engine at 21, 63, and 126 trading-day holding horizons
and under three pre-specified preference calibrations, then aggregates the outputs.
"""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path
import pandas as pd

HORIZONS = [21, 63, 126]
REGIMES = ["baseline", "high_distortion", "expected_utility"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--input-kind", choices=["prices", "returns"], default="prices")
    ap.add_argument("--output", default="Results/robustness_grid")
    ap.add_argument("--assets", default="SPY,QQQ,IWM,EFA,EEM,TLT,IEF,GLD,VNQ,HYG,XLF,XLK")
    ap.add_argument("--oracle-bootstrap-reps", type=int, default=50)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    engine = Path(__file__).with_name("real_market_cpt_regret.py")
    summaries = []
    disagreements = []
    for h in HORIZONS:
        for regime in REGIMES:
            out = root / f"h{h}_{regime}"
            cmd = [sys.executable, str(engine),
                   "--input", args.input, "--input-kind", args.input_kind,
                   "--output", str(out), "--assets", args.assets,
                   "--holding", str(h), "--preference-regime", regime,
                   "--oracle-bootstrap-reps", str(args.oracle_bootstrap_reps)] + list(args.extra)
            print("RUN:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
            sm = pd.read_csv(out / "model_summary.csv")
            sm.insert(0, "holding_days", h)
            sm.insert(1, "preference_regime", regime)
            summaries.append(sm)
            dg = pd.read_csv(out / "criterion_disagreement.csv")
            if len(dg):
                disagreements.append({
                    "holding_days": h,
                    "preference_regime": regime,
                    "n_blocks": len(dg),
                    "disagreement_rate": 1.0 - float(dg["same_winner"].mean())
                })
    pd.concat(summaries, ignore_index=True).to_csv(root / "robustness_model_summary.csv", index=False)
    pd.DataFrame(disagreements).to_csv(root / "robustness_disagreement_summary.csv", index=False)
    print("Wrote", root / "robustness_model_summary.csv")

if __name__ == "__main__":
    main()
