#!/usr/bin/env python3
"""Numerically audit the CPT behavioral-survival discrepancy bound."""
from pathlib import Path
import numpy as np
import pandas as pd
from real_market_cpt_regret import CPTParams, cpt_value, behavioral_survival_discrepancy

rng = np.random.default_rng(20261125)
pars = CPTParams()
rows = []
for shift in [0.0, 0.001, 0.002, 0.004, 0.008]:
    for scale in [0.8, 1.0, 1.2, 1.5]:
        p = rng.standard_t(6, 5000) * 0.012
        q = (rng.standard_t(6, 5000) * 0.012 * scale) + shift
        vp = cpt_value(p, pars=pars)
        vq = cpt_value(q, pars=pars)
        d = behavioral_survival_discrepancy(p, q, pars)
        rows.append({"shift":shift,"scale":scale,"abs_value_error":abs(vp-vq),
                     "behavioral_discrepancy":d,"bound_holds":abs(vp-vq)<=d+1e-10})
out = pd.DataFrame(rows)
Path("Results").mkdir(exist_ok=True)
out.to_csv("Results/behavioral_distance_validation.csv", index=False)
print(out.to_string(index=False))
assert out.bound_holds.all()
