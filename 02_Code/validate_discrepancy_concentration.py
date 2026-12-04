#!/usr/bin/env python3
"""Monte Carlo check of finite-sample behavioral-discrepancy concentration."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from real_market_cpt_regret import CPTParams,_weight_prelec_like,transformed_sides
rng=np.random.default_rng(20261125); pars=CPTParams()
P=stats.t(df=5,loc=.0002,scale=.012); Q=stats.t(df=7,loc=.0001,scale=.013)

def side(a,b,gamma):
    a=np.sort(np.asarray(a,float)); b=np.sort(np.asarray(b,float))
    knots=np.unique(np.r_[0.,a[a>0],b[b>0]])
    if len(knots)<=1:return 0.
    mids=(knots[:-1]+knots[1:])/2
    sa=(len(a)-np.searchsorted(a,mids,side='right'))/len(a)
    sb=(len(b)-np.searchsorted(b,mids,side='right'))/len(b)
    return float(np.sum(np.diff(knots)*np.abs(_weight_prelec_like(sa,gamma)-_weight_prelec_like(sb,gamma))))
def D(a,b):
    ag,al=transformed_sides(a,pars); bg,bl=transformed_sides(b,pars)
    return side(ag,bg,pars.gamma_gain)+side(al,bl,pars.gamma_loss)
refP=P.rvs(size=120000,random_state=rng); refQ=Q.rvs(size=120000,random_state=rng); Dref=D(refP,refQ)
rows=[]; beta=min(pars.gamma_gain,pars.gamma_loss)
for n,reps in [(100,220),(250,180),(500,150),(1000,120),(2000,80)]:
    err=[]
    for _ in range(reps): err.append(abs(D(P.rvs(size=n,random_state=rng),Q.rvs(size=n,random_state=rng))-Dref))
    e=np.asarray(err); rows.append(dict(n=n,reps=reps,mean_abs_error=e.mean(),median_abs_error=np.median(e),q95_abs_error=np.quantile(e,.95),normalized_mean=e.mean()*n**(beta/2)))
out=pd.DataFrame(rows); Path('Results').mkdir(exist_ok=True); out.to_csv('Results/discrepancy_concentration_validation.csv',index=False)
print('Reference discrepancy',Dref); print(out.to_string(index=False))
