#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

# Reuse exact CPT implementation from empirical engine
import importlib.util
HERE=Path(__file__).resolve().parent
ENGINE=HERE/'real_market_cpt_regret.py'
spec=importlib.util.spec_from_file_location('eng', ENGINE)
eng=importlib.util.module_from_spec(spec)
import sys
sys.modules['eng']=eng
spec.loader.exec_module(eng)


def circ_boot_mean(x, reps=4000, seed=8127):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if len(x)<4: return (float(np.nanmean(x)), np.nan, np.nan)
    B=max(2,int(round(len(x)**(1/3))))
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(reps):
        d=[]
        while len(d)<len(x):
            st=int(rng.integers(0,len(x)))
            d.extend(x[(st+np.arange(B))%len(x)].tolist())
        vals.append(np.mean(d[:len(x)]))
    return float(np.mean(x)), float(np.quantile(vals,.025)), float(np.quantile(vals,.975))


def equal_weight_block_metrics(data, meta, blocks, pref):
    val_end=meta['train']+meta['validation']; h=meta['holding_days']
    test=data.iloc[val_end:]
    d=data.shape[1]; w=np.full(d,1/d)
    by=[]
    # oracle CPT is common across model rows for a block
    oracle=blocks.groupby('block_start')['oracle_cpt'].first().to_dict()
    for start in range(0,len(test),h):
        b=test.iloc[start:start+h]
        if len(b)<max(5,h//2): break
        key=str(b.index[0].date())
        r=b.to_numpy()@w
        val=eng.cpt_value(r,pars=pref)
        by.append({'block_start':key,'equal_weight_cpt':val,
                   'equal_weight_regret':max(0.0,float(oracle.get(key,np.nan))-val),
                   'equal_weight_mean_return':float(np.mean(r))})
    return pd.DataFrame(by)


def crisis_label(date):
    d=pd.Timestamp(date)
    if pd.Timestamp('2007-07-01')<=d<=pd.Timestamp('2009-06-30'): return 'GFC'
    if pd.Timestamp('2020-02-01')<=d<=pd.Timestamp('2020-12-31'): return 'COVID'
    if pd.Timestamp('2022-01-01')<=d<=pd.Timestamp('2022-12-31'): return '2022 tightening'
    if pd.Timestamp('2011-06-01')<=d<=pd.Timestamp('2012-12-31'): return 'Euro-area stress'
    return 'Other'


def feasible_gradient_score(block_returns, w, pars, max_weight=0.40, step=2e-4):
    """Maximum positive one-sided CPT directional derivative over pairwise transfers.

    Directions e_i-e_j preserve the budget constraint and are included only when the
    small transfer remains within the box constraints.  This is an empirical analogue
    of the projected/feasible gradient entering the candidate-centered local-regret bound.
    """
    X=np.asarray(block_returns,float); w=np.asarray(w,float)
    base=eng.cpt_value(X@w,pars=pars)
    best=0.0; vals=[]
    d=len(w)
    for i in range(d):
        for j in range(d):
            if i==j: continue
            h=min(step, max_weight-w[i], w[j])
            if h <= 1e-8: continue
            ww=w.copy(); ww[i]+=h; ww[j]-=h
            der=(eng.cpt_value(X@ww,pars=pars)-base)/h
            vals.append(der)
            if der>best: best=float(der)
    return float(max(0.0,best)), (float(np.sqrt(np.mean(np.square(vals)))) if vals else 0.0)


def finite_difference_gradient(block_returns, w, pars, eps=1e-5):
    """Ambient gradient of realized CPT value; equality-constrained gaps are shift invariant."""
    X=np.asarray(block_returns,float); w=np.asarray(w,float); g=np.zeros(len(w))
    for i in range(len(w)):
        wp=w.copy(); wm=w.copy(); wp[i]+=eps; wm[i]-=eps
        g[i]=(eng.cpt_value(X@wp,pars=pars)-eng.cpt_value(X@wm,pars=pars))/(2*eps)
    return g

def capped_simplex_linear_oracle(g, max_weight=0.40):
    """argmax_z g'z subject to z>=0, z<=cap, sum z=1."""
    g=np.asarray(g,float); z=np.zeros(len(g)); rem=1.0
    for i in np.argsort(-g):
        a=min(max_weight,rem); z[i]=a; rem-=a
        if rem<=1e-12: break
    if rem>1e-10: raise ValueError("Infeasible cap for simplex")
    return z

def frank_wolfe_stationarity_gap(block_returns,w,pars,max_weight=.40):
    g=finite_difference_gradient(block_returns,w,pars)
    z=capped_simplex_linear_oracle(g,max_weight)
    return float(max(0.0,g@(z-np.asarray(w,float))))

def process(run_dir, returns_csv, out_dir, trailing=12):
    run=Path(run_dir); out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    b=pd.read_csv(run/'block_level_results.csv')
    weights=pd.read_csv(run/'portfolio_weights.csv')
    meta=json.loads((run/'run_metadata.json').read_text())
    df=pd.read_csv(returns_csv,parse_dates=['date']).set_index('date')
    df=df[meta['assets']]
    pref=eng.preference_params(meta['preference_regime'],0.0)
    eq=equal_weight_block_metrics(df,meta,b,pref)
    eq.to_csv(out/'equal_weight_block_metrics.csv',index=False)

    # Candidate-centered feasible-gradient diagnostic from the realized block.
    # This uses no future information for trading; it is an ex-post evaluation object,
    # just like regret itself.
    grad_rows=[]
    val_end=meta['train']+meta['validation']; hdays=meta['holding_days']; test=df.iloc[val_end:]
    wlookup={(str(r['date']),str(r['model'])):np.array([r[a] for a in meta['assets']],float)
             for _,r in weights.iterrows()}
    for start in range(0,len(test),hdays):
        block=test.iloc[start:start+hdays]
        if len(block)<max(5,hdays//2): break
        key=str(block.index[0].date()); Xb=block.to_numpy()
        for model in b['model'].unique():
            w=wlookup.get((key,model))
            if w is None: continue
            mx,rms=feasible_gradient_score(Xb,w,pref,max_weight=meta.get('max_weight',.4))
            fw=frank_wolfe_stationarity_gap(Xb,w,pref,max_weight=meta.get('max_weight',.4))
            grad_rows.append({'block_start':key,'model':model,'feasible_gradient_max':mx,'feasible_gradient_rms':rms,'fw_stationarity_gap':fw})
    grad=pd.DataFrame(grad_rows)
    grad.to_csv(out/'candidate_centered_gradient_scores.csv',index=False)
    if len(grad):
        b=b.merge(grad,on=['block_start','model'],how='left')

    # model x block matrices
    lg=b.pivot(index='block_start',columns='model',values='logscore')
    rg=b.pivot(index='block_start',columns='model',values='cpt_regret')
    ds=b.pivot(index='block_start',columns='model',values='behavioral_survival_discrepancy')
    inf=b.pivot(index='block_start',columns='model',values='cpt_influence_score')
    gr=b.pivot(index='block_start',columns='model',values='feasible_gradient_max') if 'feasible_gradient_max' in b.columns else None
    fw=b.pivot(index='block_start',columns='model',values='fw_stationarity_gap') if 'fw_stationarity_gap' in b.columns else None
    common=lg.index.intersection(rg.index).intersection(ds.index)
    rows=[]
    for idx in common:
        l=lg.loc[idx]; r=rg.loc[idx]; d=ds.loc[idx]; ii=inf.loc[idx]
        # lower regret/discrepancy/influence better; higher log score better
        rho_log=stats.spearmanr(l.values,-r.values).statistic
        rho_disc=stats.spearmanr(-d.values,-r.values).statistic
        rho_inf=stats.spearmanr(-ii.values,-r.values).statistic
        gg=gr.loc[idx] if gr is not None else None
        rho_grad=stats.spearmanr(-gg.values,-r.values).statistic if gg is not None else np.nan
        ff=fw.loc[idx] if fw is not None else None
        rho_fw=stats.spearmanr(-ff.values,-r.values).statistic if ff is not None else np.nan
        stat=l.idxmax(); dec=r.idxmin(); disc=d.idxmin(); infl=ii.idxmin(); gradwin=gg.idxmin() if gg is not None else None; fwwin=ff.idxmin() if ff is not None else None
        rows.append({
            'block_start':idx,
            'logscore_winner':stat,'regret_winner':dec,'discrepancy_winner':disc,'influence_winner':infl,'gradient_winner':gradwin,'fw_winner':fwwin,
            'stat_extra_regret':float(r[stat]-r[dec]),
            'discrepancy_extra_regret':float(r[disc]-r[dec]),
            'influence_extra_regret':float(r[infl]-r[dec]),
            'gradient_extra_regret':float(r[gradwin]-r[dec]) if gradwin is not None else np.nan,
            'fw_extra_regret':float(r[fwwin]-r[dec]) if fwwin is not None else np.nan,
            'spearman_logscore_vs_neg_regret':rho_log,
            'spearman_neg_discrepancy_vs_neg_regret':rho_disc,
            'spearman_neg_influence_vs_neg_regret':rho_inf,
            'spearman_neg_gradient_vs_neg_regret':rho_grad,'spearman_neg_fw_gap_vs_neg_regret':rho_fw,
            'crisis':crisis_label(idx)
        })
    al=pd.DataFrame(rows)
    al=al.merge(eq,on='block_start',how='left')
    al.to_csv(out/'decision_alignment_by_block.csv',index=False)

    # summary with block bootstrap CIs
    metrics=[]
    for col in ['stat_extra_regret','discrepancy_extra_regret','influence_extra_regret','gradient_extra_regret','fw_extra_regret',
                'spearman_logscore_vs_neg_regret','spearman_neg_discrepancy_vs_neg_regret','spearman_neg_influence_vs_neg_regret','spearman_neg_gradient_vs_neg_regret','spearman_neg_fw_gap_vs_neg_regret',
                'equal_weight_regret']:
        m,lo,hi=circ_boot_mean(al[col].to_numpy())
        metrics.append({'metric':col,'mean':m,'ci_low':lo,'ci_high':hi,'n_blocks':len(al)})
    pd.DataFrame(metrics).to_csv(out/'decision_alignment_summary.csv',index=False)

    # Winner frequencies
    wf=[]
    for criterion,col in [('logscore','logscore_winner'),('regret','regret_winner'),('behavioral_discrepancy','discrepancy_winner'),('influence','influence_winner'),('candidate_gradient','gradient_winner'),('fw_stationarity_gap','fw_winner')]:
        vc=al[col].value_counts(normalize=True)
        for model,val in vc.items(): wf.append({'criterion':criterion,'model':model,'winner_frequency':val})
    pd.DataFrame(wf).to_csv(out/'winner_frequencies.csv',index=False)

    # Truly deployable rolling selectors. At t use only previous trailing blocks.
    sel=[]
    inds=list(common)
    for j in range(trailing,len(inds)):
        prev=inds[j-trailing:j]; cur=inds[j]
        stat=lg.loc[prev].mean().idxmax()
        decision_aware=ds.loc[prev].mean().idxmin()
        influence_sel=inf.loc[prev].mean().idxmin()
        grad_sel=gr.loc[prev].mean().idxmin() if gr is not None else influence_sel
        fw_sel=fw.loc[prev].mean().idxmin() if fw is not None else grad_sel
        r=rg.loc[cur]
        sel.append({'block_start':cur,'logscore_selector':stat,'behavioral_selector':decision_aware,
                    'influence_selector':influence_sel,'gradient_selector':grad_sel,'fw_selector':fw_sel,
                    'logscore_selector_regret':float(r[stat]),
                    'behavioral_selector_regret':float(r[decision_aware]),
                    'influence_selector_regret':float(r[influence_sel]),'gradient_selector_regret':float(r[grad_sel]),'fw_selector_regret':float(r[fw_sel]),
                    'behavioral_minus_logscore_regret':float(r[decision_aware]-r[stat]),
                    'influence_minus_logscore_regret':float(r[influence_sel]-r[stat]),
                    'gradient_minus_logscore_regret':float(r[grad_sel]-r[stat]),'fw_minus_logscore_regret':float(r[fw_sel]-r[stat])})
    sd=pd.DataFrame(sel); sd.to_csv(out/f'rolling_selectors_trailing_{trailing}.csv',index=False)
    sel_sum=[]
    for col in ['behavioral_minus_logscore_regret','influence_minus_logscore_regret','gradient_minus_logscore_regret','fw_minus_logscore_regret']:
        m,lo,hi=circ_boot_mean(sd[col].to_numpy())
        sel_sum.append({'metric':col,'mean':m,'ci_low':lo,'ci_high':hi,'n_blocks':len(sd),
                        'fraction_better_than_logscore':float(np.mean(sd[col]<0))})
    pd.DataFrame(sel_sum).to_csv(out/f'rolling_selector_summary_trailing_{trailing}.csv',index=False)

    # crisis summaries by model
    bb=b.copy(); bb['crisis']=bb['block_start'].map(crisis_label)
    cs=bb.groupby(['crisis','model'],as_index=False).agg(mean_logscore=('logscore','mean'),mean_regret=('cpt_regret','mean'),
        mean_discrepancy=('behavioral_survival_discrepancy','mean'),mean_turnover=('turnover','mean'),n=('block_start','size'))
    cs.to_csv(out/'crisis_model_summary.csv',index=False)

    # concise JSON
    result={
      'n_blocks':len(al),
      'disagreement_rate':float(np.mean(al.logscore_winner!=al.regret_winner)),
      'mean_stat_extra_regret':float(al.stat_extra_regret.mean()),
      'mean_discrepancy_extra_regret':float(al.discrepancy_extra_regret.mean()),
      'mean_spearman_logscore_neg_regret':float(al.spearman_logscore_vs_neg_regret.mean()),
      'mean_spearman_discrepancy_neg_regret':float(al.spearman_neg_discrepancy_vs_neg_regret.mean()),
      'mean_spearman_gradient_neg_regret':float(al.spearman_neg_gradient_vs_neg_regret.mean()),
      'mean_spearman_fw_neg_regret':float(al.spearman_neg_fw_gap_vs_neg_regret.mean()),
      'rolling_behavioral_minus_logscore_regret':float(sd.behavioral_minus_logscore_regret.mean()) if len(sd) else None,
      'rolling_behavioral_better_fraction':float(np.mean(sd.behavioral_minus_logscore_regret<0)) if len(sd) else None,
      'rolling_gradient_minus_logscore_regret':float(sd.gradient_minus_logscore_regret.mean()) if len(sd) else None,
      'rolling_gradient_better_fraction':float(np.mean(sd.gradient_minus_logscore_regret<0)) if len(sd) else None,
      'rolling_fw_minus_logscore_regret':float(sd.fw_minus_logscore_regret.mean()) if len(sd) else None,
      'rolling_fw_better_fraction':float(np.mean(sd.fw_minus_logscore_regret<0)) if len(sd) else None,
    }
    (out/'headline_metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--run',required=True); ap.add_argument('--returns',required=True); ap.add_argument('--output',required=True); ap.add_argument('--trailing',type=int,default=12)
    a=ap.parse_args(); process(a.run,a.returns,a.output,a.trailing)
