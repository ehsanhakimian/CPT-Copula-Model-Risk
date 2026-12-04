#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE=Path(__file__).resolve().parent
ENGINE=HERE/'real_market_cpt_regret.py'
spec=importlib.util.spec_from_file_location('eng_rankboot', ENGINE)
eng=importlib.util.module_from_spec(spec); sys.modules['eng_rankboot']=eng; spec.loader.exec_module(eng)

def circular_blocks(n, size, rng):
    out=[]
    while len(out)<n:
        s=int(rng.integers(0,n)); out.extend(((s+np.arange(size))%n).tolist())
    return np.asarray(out[:n],int)

def main(a):
    run=Path(a.run); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((run/'run_metadata.json').read_text())
    wdf=pd.read_csv(run/'portfolio_weights.csv')
    bdf=pd.read_csv(run/'block_level_results.csv')
    R=pd.read_csv(a.returns,parse_dates=['date']).set_index('date')[meta['assets']]
    val_end=meta['train']+meta['validation']; test=R.iloc[val_end:]; h=meta['holding_days']
    pars=eng.preference_params(meta['preference_regime'],0.0)
    models=list(bdf.model.unique())
    wlookup={(str(r.date),str(r.model)):np.array([r[x] for x in meta['assets']],float) for _,r in wdf.iterrows()}
    rng=np.random.default_rng(a.seed); rows=[]
    for start in range(0,len(test),h):
        block=test.iloc[start:start+h]
        if len(block)<max(5,h//2): break
        key=str(block.index[0].date()); X=block.to_numpy(); W={m:wlookup[(key,m)] for m in models}
        orig={m:eng.cpt_value(X@W[m],pars=pars) for m in models}; origwin=max(orig,key=orig.get)
        counts={m:0 for m in models}; margins=[]
        for _ in range(a.reps):
            idx=circular_blocks(len(X),min(a.block_size,len(X)),rng); Xb=X[idx]
            vals={m:eng.cpt_value(Xb@W[m],pars=pars) for m in models}
            order=sorted(vals,key=vals.get,reverse=True); counts[order[0]]+=1; margins.append(vals[order[0]]-vals[order[1]])
        probs={m:counts[m]/a.reps for m in models}; modal=max(probs,key=probs.get)
        rows.append({'block_start':key,'original_winner':origwin,'bootstrap_modal_winner':modal,
                     'original_winner_probability':probs[origwin],'modal_winner_probability':probs[modal],
                     'winner_reproduced':origwin==modal,'mean_bootstrap_top_margin':float(np.mean(margins)),
                     **{f'p_{m}':probs[m] for m in models}})
    df=pd.DataFrame(rows); df.to_csv(out/'block_winner_stability.csv',index=False)
    summary={'n_blocks':len(df),'bootstrap_reps':a.reps,'within_block_resample_length':a.block_size,
             'fraction_original_winner_is_bootstrap_modal':float(df.winner_reproduced.mean()),
             'mean_original_winner_probability':float(df.original_winner_probability.mean()),
             'median_original_winner_probability':float(df.original_winner_probability.median()),
             'mean_modal_winner_probability':float(df.modal_winner_probability.mean())}
    (out/'ranking_stability_summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--returns',required=True); p.add_argument('--output',required=True); p.add_argument('--reps',type=int,default=500); p.add_argument('--block-size',type=int,default=5); p.add_argument('--seed',type=int,default=99173); main(p.parse_args())
