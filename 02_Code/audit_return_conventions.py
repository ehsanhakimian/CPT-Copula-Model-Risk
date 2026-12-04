#!/usr/bin/env python3
"""Check frozen input conventions and reevaluate saved portfolios on alternative return inputs.
Run from the full private reproducibility archive root; no downloads or refitting.
Outputs are aggregate diagnostics only. Review rights before public distribution.
"""
import argparse, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,default=Path('return_convention_audit'))
    args=p.parse_args(); root=args.root.resolve(); out=args.output; out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root/'02_Code'))
    from real_market_cpt_regret import cpt_value, preference_params, annualized_metrics
    data=root/'04_Real_Market_Data'; results=root/'05_Real_Market_Results'
    specs=[('sector',data/'sector_etf_adjusted_prices.csv',data/'sector_etf_daily_returns.csv',results/'Full_Grid','simple'),('cross_asset',data/'12_ETF_Replication/daily_etf_prices.csv',data/'12_ETF_Replication/daily_etf_returns.csv',results/'12_ETF_Replication/Full_Grid','log')]
    input_rows=[]; eval_rows=[]; perf_rows=[]
    for name,pf,rf,grid,kind in specs:
        read=lambda f: pd.read_csv(f,index_col=0,parse_dates=True)
        px=read(pf); original=read(rf); simple=px.pct_change(fill_method=None).dropna(); logs=np.log(px/px.shift(1)).dropna()
        assert simple.index.equals(original.index) and simple.columns.equals(original.columns)
        correct=simple if kind=='simple' else logs
        err=float(np.abs(original-correct).to_numpy().max()); assert err<1e-9,err
        alt=np.log1p(original) if kind=='simple' else np.expm1(original)
        delta=(simple-logs).to_numpy(); ix=np.triu_indices(len(px.columns),1)
        corr_s=simple.iloc[1764:].corr().to_numpy()[ix].mean(); corr_l=logs.iloc[1764:].corr().to_numpy()[ix].mean()
        input_rows.append(dict(panel=name,convention=kind,observations=len(original),assets=len(px.columns),max_frozen_reconstruction_error=err,mean_abs_difference_bps=float(np.abs(delta).mean()*1e4),p99_abs_difference_bps=float(np.quantile(np.abs(delta),.99)*1e4),max_abs_difference_bps=float(np.abs(delta).max()*1e4),test_mean_pairwise_corr_simple=corr_s,test_mean_pairwise_corr_log=corr_l,identical_asset_ranks=bool(np.array_equal(rankdata(original,axis=0),rankdata(alt,axis=0)))))
        for h in [21,63,126]:
            folder=grid/f'h{h}_baseline'; b=pd.read_csv(folder/'block_level_results.csv'); w=pd.read_csv(folder/'portfolio_weights.csv'); m=json.loads((folder/'run_metadata.json').read_text()); assets=m['assets']; pars=preference_params('baseline')
            b=b.merge(w,left_on=['block_start','model'],right_on=['date','model'],validate='one_to_one'); assert len(b)==len(w)
            v0=[]; v1=[]; series={}
            for row in b.itertuples(index=False):
                weight=np.array([getattr(row,a) for a in assets]); x=original.loc[row.block_start:row.block_end,assets].to_numpy()@weight; y=alt.loc[row.block_start:row.block_end,assets].to_numpy()@weight
                assert 0<len(x)<=h
                v0.append(cpt_value(x,pars=pars)); v1.append(cpt_value(y,pars=pars)); x=x.copy(); y=y.copy(); x[0]-=m['one_way_cost']*row.turnover; y[0]-=m['one_way_cost']*row.turnover
                pair=series.setdefault(row.model,[[],[]]); pair[0].extend(x); pair[1].extend(y)
            b['old']=v0; b['new']=v1; err=float(np.max(np.abs(b.old-b.realized_cpt))); assert err<1e-10,err
            a=b.pivot(index='block_start',columns='model',values='old'); c=b.pivot(index='block_start',columns='model',values='new'); ls=b.pivot(index='block_start',columns='model',values='logscore'); 
            # Values within 1e-12 of the maximum are tied; choose the first
            # model in alphabetical order to avoid floating-point tie artifacts.
            def winner(frame):
                frame=frame.sort_index(axis=1)
                return frame.ge(frame.max(axis=1)-1e-12,axis=0).idxmax(axis=1)
            oldwinner=winner(a); newwinner=winner(c); stat=ls.idxmax(axis=1)
            # Compare best realized CPT values, without regret clipping or new oracle.
            eval_rows.append(dict(panel=name,holding=h,blocks=len(a),model_block_pairs=len(b),max_stored_cpt_reconstruction_error=err,mean_abs_cpt_change=float(np.mean(np.abs(b.new-b.old))),max_abs_cpt_change=float(np.max(np.abs(b.new-b.old))),winner_changes=int((oldwinner!=newwinner).sum()),winner_agreement=float((oldwinner==newwinner).mean()),logscore_disagreement_original=float((stat!=oldwinner).mean()),logscore_disagreement_alternative=float((stat!=newwinner).mean()),mean_rank_correlation=float(pd.Series([pd.Series(x).corr(pd.Series(y),method='spearman') for x,y in zip(a.to_numpy(),c.to_numpy())]).mean())))
            for model,pair in series.items():
                p0,p1=map(annualized_metrics,pair); perf_rows.append(dict(panel=name,holding=h,model=model,**{f'original_{k}':v for k,v in p0.items()},**{f'alternative_{k}':v for k,v in p1.items()}))
    for f,rows in [('input_checks.csv',input_rows),('fixed_weight_sensitivity.csv',eval_rows),('fixed_weight_performance.csv',perf_rows)]:
        pd.DataFrame(rows).to_csv(out/f,index=False)
    print(pd.DataFrame(input_rows).to_string(index=False)); print(pd.DataFrame(eval_rows).to_string(index=False))
if __name__=='__main__': main()
