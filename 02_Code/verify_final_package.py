from pathlib import Path
import json
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '04_Real_Market_Data'
RES = ROOT / '05_Real_Market_Results'

# ---------- Primary nine-sector panel ----------
ret = pd.read_csv(DATA / 'sector_etf_daily_returns.csv')
assert ret.shape[0] == 6999, ret.shape
assert ret.shape[1] == 10, ret.shape
assert ret.isna().sum().sum() == 0
assert ret.iloc[:, 0].duplicated().sum() == 0
assert str(ret.iloc[0, 0]).startswith('1999-01-05')
assert str(ret.iloc[-1, 0]).startswith('2026-10-30')

summary = pd.read_csv(RES / 'robustness_summary.csv')
assert len(summary) == 9
required = {(h, r) for h in (21,63,126) for r in ('Baseline CPT','High distortion','Linear benchmark')}
observed = set(zip(summary['horizon'], summary['regime']))
assert required == observed
base = summary[summary['regime']=='Baseline CPT'].set_index('horizon')
for h in (21,63,126):
    assert 0.70 < base.loc[h,'disagreement'] < 0.90
    assert base.loc[h,'rho_fw'] > base.loc[h,'rho_log']
    d = RES / 'Full_Grid' / f'h{h}_baseline'
    for f in ('block_level_results.csv','model_summary.csv','criterion_disagreement.csv','run_metadata.json'):
        assert (d/f).exists(), d/f

# ---------- Cross-asset 12-ETF replication ----------
REP_DATA = DATA / '12_ETF_Replication'
REP_RES = RES / '12_ETF_Replication'
r12 = pd.read_csv(REP_DATA / 'daily_etf_returns.csv')
expected_assets = ['SPY','QQQ','IWM','EFA','EEM','TLT','IEF','GLD','VNQ','HYG','XLF','XLK']
assert r12.shape == (4938, 13), r12.shape
assert list(r12.columns[1:]) == expected_assets
assert r12.isna().sum().sum() == 0
assert r12.iloc[:,0].duplicated().sum() == 0
assert str(r12.iloc[0,0]).startswith('2007-04-12')
assert str(r12.iloc[-1,0]).startswith('2026-11-24')

rep = pd.read_csv(REP_RES / 'replication_robustness_summary.csv')
assert len(rep) == 9
assert required == set(zip(rep['horizon'], rep['regime']))
rbase = rep[rep['regime']=='Baseline CPT'].set_index('horizon')
for h in (21,63,126):
    assert 0.75 <= rbase.loc[h,'disagreement'] <= 0.95
    assert rbase.loc[h,'rho_fw'] > rbase.loc[h,'rho_log']
    d = REP_RES / 'Full_Grid' / f'h{h}_baseline'
    for f in ('block_level_results.csv','model_summary.csv','criterion_disagreement.csv','run_metadata.json'):
        assert (d/f).exists(), d/f

# Exact checksum verification for frozen replication files.
def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()
checksums={}
for line in (REP_DATA/'SHA256SUMS.txt').read_text().splitlines():
    digest, name = line.split(None,1)
    name=name.strip()
    assert sha256(REP_DATA/name) == digest
    checksums[name]=digest

checks = {
    'primary_panel': {
        'daily_return_rows': int(ret.shape[0]),
        'assets': list(ret.columns[1:]),
        'first_date': str(ret.iloc[0,0]),
        'last_date': str(ret.iloc[-1,0]),
        'robustness_grid_rows': int(len(summary)),
        'baseline_disagreement': {str(h): float(base.loc[h,'disagreement']) for h in (21,63,126)},
        'baseline_rho_log': {str(h): float(base.loc[h,'rho_log']) for h in (21,63,126)},
        'baseline_rho_fw': {str(h): float(base.loc[h,'rho_fw']) for h in (21,63,126)},
    },
    'replication_12etf': {
        'daily_return_rows': int(r12.shape[0]),
        'assets': expected_assets,
        'first_date': str(r12.iloc[0,0]),
        'last_date': str(r12.iloc[-1,0]),
        'robustness_grid_rows': int(len(rep)),
        'baseline_disagreement': {str(h): float(rbase.loc[h,'disagreement']) for h in (21,63,126)},
        'baseline_rho_log': {str(h): float(rbase.loc[h,'rho_log']) for h in (21,63,126)},
        'baseline_rho_fw': {str(h): float(rbase.loc[h,'rho_fw']) for h in (21,63,126)},
        'frozen_file_sha256': checksums,
    },
    'status': 'PASS'
}
(ROOT / 'FINAL_VERIFICATION.json').write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2))
