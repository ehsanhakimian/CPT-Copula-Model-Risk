#!/usr/bin/env python3
from __future__ import annotations
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('eng_split', HERE/'real_market_cpt_regret.py')
eng=importlib.util.module_from_spec(spec); sys.modules['eng_split']=eng; spec.loader.exec_module(eng)

def feasible_gap(X,w,pars,max_weight=.4,step=2e-4):
    X=np.asarray(X,float); w=np.asarray(w,float); base=eng.cpt_value(X@w,pars=pars); best=0.0
    d=len(w)
    for i in range(d):
      for j in range(d):
        if i==j: continue
        h=min(step,max_weight-w[i],w[j])
        if h<=1e-8: continue
        ww=w.copy(); ww[i]+=h; ww[j]-=h
        best=max(best,(eng.cpt_value(X@ww,pars=pars)-base)/h)
    return float(max(0,best))

def main(a):
    run=Path(a.run); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((run/'run_metadata.json').read_text()); pars=eng.preference_params(meta['preference_regime'],0.0)
    b=pd.read_csv(run/'block_level_results.csv'); wdf=pd.read_csv(run/'portfolio_weights.csv')
    R=pd.read_csv(a.returns,parse_dates=['date']).set_index('date')[meta['assets']]
    test=R.iloc[meta['train']+meta['validation']:]; h=meta['holding_days']; models=list(b.model.unique())
    W={(str(r.date),str(r.model)):np.array([r[x] for x in meta['assets']],float) for _,r in wdf.iterrows()}
    rows=[]
    for start in range(0,len(test),h):
      block=test.iloc[start:start+h]
      if len(block)<max(5,h//2): break
      mid=len(block)//2
      if mid<8 or len(block)-mid<8: continue
      first=block.iloc[:mid].to_numpy(); second=block.iloc[mid:].to_numpy(); key=str(block.index[0].date())
      ow,oval=eng.optimize_cpt(second,pars,meta.get('max_weight',.4),n_starts=a.n_starts,seed=a.seed+start)
      vals=[]
      for m in models:
        w=W[(key,m)]; gap=feasible_gap(first,w,pars,meta.get('max_weight',.4)); val=eng.cpt_value(second@w,pars=pars)
        vals.append({'block_start':key,'model':m,'first_half_gradient_gap':gap,'second_half_cpt':val,'second_half_regret':max(0.,oval-val)})
      d=pd.DataFrame(vals)
      rho=stats.spearmanr(-d.first_half_gradient_gap,-d.second_half_regret).statistic
      for v in vals: v['block_spearman_first_gradient_vs_second_regret']=rho; rows.append(v)
    df=pd.DataFrame(rows); df.to_csv(out/'split_block_model_results.csv',index=False)
    per=df.groupby('block_start',as_index=False).first()[['block_start','block_spearman_first_gradient_vs_second_regret']]
    x=per.block_spearman_first_gradient_vs_second_regret.to_numpy(float); x=x[np.isfinite(x)]
    rng=np.random.default_rng(a.seed+991); B=max(2,int(round(len(x)**(1/3)))); boots=[]
    for _ in range(a.bootstrap_reps):
      arr=[]
      while len(arr)<len(x):
        s=int(rng.integers(0,len(x))); arr.extend(x[(s+np.arange(B))%len(x)].tolist())
      boots.append(np.mean(arr[:len(x)]))
    summary={'n_blocks':int(len(x)),'mean_block_spearman':float(np.mean(x)),'median_block_spearman':float(np.median(x)),
             'ci_low':float(np.quantile(boots,.025)),'ci_high':float(np.quantile(boots,.975)),
             'fraction_positive':float(np.mean(x>0))}
    (out/'split_block_summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--returns',required=True); p.add_argument('--output',required=True); p.add_argument('--n-starts',type=int,default=8); p.add_argument('--bootstrap-reps',type=int,default=2000); p.add_argument('--seed',type=int,default=73211); main(p.parse_args())
