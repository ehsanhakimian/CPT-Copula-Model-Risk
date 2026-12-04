#!/usr/bin/env python3
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from real_market_cpt_regret import CPTParams,cpt_value,cpt_influence_approximation,behavioral_survival_discrepancy
rng=np.random.default_rng(20261125); pars=CPTParams(); rows=[]
base=stats.t.rvs(df=6,size=4000,random_state=rng)*0.012
for k in range(30):
    shift=rng.uniform(-.003,.003); scale=rng.uniform(.75,1.35); df=float(rng.choice([4,5,6,8,12,20,50]))
    alt=stats.t.rvs(df=df,size=4000,random_state=rng)*0.012*scale+shift
    exact=cpt_value(alt,pars=pars)-cpt_value(base,pars=pars)
    lin,score=cpt_influence_approximation(base,alt,pars,clip=.01)
    disc=behavioral_survival_discrepancy(base,alt,pars)
    rows.append({'shift':shift,'scale':scale,'df':df,'exact_value_change':exact,
                 'linearized_change':lin,'linearization_abs_error':abs(exact-lin),
                 'influence_score':score,'exact_behavioral_discrepancy':disc})
df=pd.DataFrame(rows); Path('Results').mkdir(exist_ok=True)
df.to_csv('Results/cpt_influence_validation.csv',index=False)
summary=pd.DataFrame([{
    'n_perturbations':len(df),
    'corr_exact_vs_linearized':df[['exact_value_change','linearized_change']].corr().iloc[0,1],
    'median_linearization_abs_error':df.linearization_abs_error.median(),
    'corr_abs_value_change_vs_influence_score':df[['exact_value_change','influence_score']].assign(abs_exact=lambda x:abs(x.exact_value_change))[['abs_exact','influence_score']].corr().iloc[0,1],
    'corr_abs_value_change_vs_exact_discrepancy':df.assign(abs_exact=abs(df.exact_value_change))[['abs_exact','exact_behavioral_discrepancy']].corr().iloc[0,1],
}])
summary.to_csv('Results/cpt_influence_validation_summary.csv',index=False)
print(summary.to_string(index=False))
