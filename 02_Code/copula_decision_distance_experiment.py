#!/usr/bin/env python3
"""Controlled copula misspecification: global and localized CPT regret diagnostics."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, optimize
from real_market_cpt_regret import CPTParams,cpt_value,behavioral_survival_discrepancy
rng=np.random.default_rng(20261125); pars=CPTParams(); N=16000

def draw(rho,nu,n,gaussian=False):
    R=np.array([[1.,rho],[rho,1.]])
    z=rng.multivariate_normal([0,0],R,size=n)
    if gaussian: U=stats.norm.cdf(z)
    else:
        ss=rng.chisquare(nu,size=n)/nu; U=stats.t.cdf(z/np.sqrt(ss)[:,None],df=nu)
    return stats.t.ppf(np.clip(U,1e-7,1-1e-7),df=7)*.012+np.array([.00025,.00010])
P=draw(.60,5,N)
models={'True_t':P,'WeakCorr_t':draw(.30,5,N),'ModerateCorr_t':draw(.45,5,N),
        'HighCorr_t':draw(.80,5,N),'ThinTail_t':draw(.60,20,N),'Gaussian':draw(.60,8,N,True)}

def V(X,w): return cpt_value(X@np.array([w,1-w]),pars=pars)
def optw(X):
    r=optimize.minimize_scalar(lambda w:-V(X,w),bounds=(0,1),method='bounded',options={'xatol':1e-7})
    return float(r.x),-float(r.fun)
wP,VP=optw(P)
h=.002
curv=-(V(P,wP+h)-2*V(P,wP)+V(P,wP-h))/h**2
rows=[]
for name,Q in models.items():
    wQ,_=optw(Q); actual=max(0.,VP-V(P,wQ))
    dP=behavioral_survival_discrepancy(P@np.array([wP,1-wP]),Q@np.array([wP,1-wP]),pars)
    dQ=behavioral_survival_discrepancy(P@np.array([wQ,1-wQ]),Q@np.array([wQ,1-wQ]),pars)
    globalb=dP+dQ
    quad=.5*max(curv,0)*(wQ-wP)**2
    # numerical localized smoothness certificate along the traversed interval
    grid=np.linspace(min(wP,wQ),max(wP,wQ),max(5,int(abs(wQ-wP)/.002)+2))
    sec=[]
    for w in grid[1:-1]: sec.append(abs((V(P,w+h)-2*V(P,w)+V(P,w-h))/h**2))
    Lloc=max(sec) if sec else max(curv,0)
    localcert=.5*Lloc*(wQ-wP)**2
    rows.append(dict(model=name,true_opt_w1=wP,candidate_opt_w1=wQ,actual_regret=actual,
                     global_decision_bound=globalb,global_bound_ratio=globalb/max(actual,1e-12),
                     local_curvature=max(curv,0),quadratic_regret_approx=quad,
                     local_curvature_certificate=localcert,
                     local_certificate_ratio=localcert/max(actual,1e-12)))
out=pd.DataFrame(rows); Path('Results').mkdir(exist_ok=True)
out.to_csv('Results/copula_decision_distance.csv',index=False); print(out.to_string(index=False))
