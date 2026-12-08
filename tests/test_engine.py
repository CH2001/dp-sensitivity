from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from engine import compare, forecast, explain_t1
D=ROOT/'app'/'demo_data'
M=json.loads((D/'model.json').read_text())
S=pd.read_csv(D/'scoring.csv.gz')

def test_zero_scenario():
    x=compare(S,0,M)
    for h in [1,2]:
        assert np.allclose(x[f'lift_t{h}'],0)
        assert np.allclose(x[f'cost_t{h}'],0)

def test_rate_percentage_points():
    x=compare(S,.10,M)
    assert np.allclose(x.scenario_rate_pct-S.ca_rate_pct,.1)
    assert (x.lift_t1>0).all()
    assert (x.lift_t2>=0).all()
    assert (x.loc[~x.clipped,'lift_t2']>0).all()
    assert (compare(S,-.2,M).lift_t1<0).all()

def test_t1_driver_reconciliation():
    for i in [0,1,20,71,1200]:
        for delta in [-.20,0,.1,.50]:
            one=S.iloc[[i]]
            x=compare(one,delta,M).iloc[0]
            assert sum(explain_t1(one,delta,M).values())==pytest.approx(x.scenario_move_t1,abs=.00001)

def test_aggregate_reconciliation():
    delta=.2
    total=compare(S,delta,M).lift_t2.sum()
    parts=sum(compare(g,delta,M).lift_t2.sum() for _,g in S.groupby(['sbu','sector']))
    assert total==pytest.approx(parts,abs=.0001)

def test_cost():
    x=compare(S,.1,M)
    for h in [1,2]:
        expected=x[f'scenario_t{h}']*x.scenario_rate_pct/1200-x[f'baseline_t{h}']*x.ca_rate_pct/1200
        assert np.allclose(x[f'cost_t{h}'],expected)

def test_account_reconciliation():
    for name,col,source in [('ca_accounts','ca_avg_balance','avg_balance'),('fd_accounts','fd_avg_balance','avg_balance'),('loans','monthly_loan_repayment','monthly_repayment'),('loans','loan_outstanding','outstanding_balance')]:
        a=pd.read_csv(D/(name+'.csv.gz'))
        grouped=a.groupby('cif_key')[source].sum()
        expected=S.cif_key.map(grouped).fillna(0)
        assert np.allclose(S[col],expected,atol=.00001,rtol=0)
    ca=pd.read_csv(D/'ca_accounts.csv.gz'); ca['weighted']=ca.avg_balance*ca.rate_pct
    weighted=ca.groupby('cif_key').weighted.sum()/ca.groupby('cif_key').avg_balance.sum()
    assert np.allclose(S.ca_rate_pct,S.cif_key.map(weighted),atol=.000002)

def test_data_quality_and_training_cutoff():
    p=pd.read_csv(ROOT/'data'/'customer_monthly.csv.gz')
    assert len(p)==M['row_counts']['customer_monthly']
    assert not p.duplicated(['snapshot_month','cif_key']).any()
    assert p[['ca_avg_balance','fd_avg_balance','monthly_loan_repayment']].ge(0).all().all()
    assert S.cif_key.is_unique and S.snapshot_month.eq('2026-10').all()
    assert M['train_outcome_end']=='2026-04'
    assert not any('future' in c or 'target' in c for c in S.columns)
    assert abs(M['coefficients']['rate_advantage_pp']/M['true_coefficients']['rate_advantage_pp']-1)<.20
    assert abs(M['coefficients']['eb_rate_advantage_pp']/M['true_coefficients']['eb_rate_advantage_pp']-1)<.20

def test_negative_rate_blocked():
    with pytest.raises(ValueError): forecast(S,-10,M)

def test_empty_cohort_engine():
    x=compare(S.iloc[:0],.1,M)
    assert x.empty

def test_validation_present():
    d=pd.read_csv(D/'metrics.csv.gz')
    assert len(d)==8 and set(d.split)=={'TEST','OOT'}
    assert np.isfinite(d.mae_myr).all()
    assert d[d.policy.str.startswith('Known')].eval('mae_myr < naive_mae_myr').all()

def test_dash_smoke_if_installed():
    pytest.importorskip('dash')
    import app
    client=app.server.test_client()
    assert client.get('/').status_code==200
    assert client.get('/_dash-layout').status_code==200
    assert client.get('/_dash-dependencies').status_code==200
    assert client.get('/health').status_code==200
    result=app.update('All','All',[app.RATE_MIN,app.RATE_MAX],.1)
    assert len(result)==10 and len(result[-2])==len(S)
    key=result[-2][0]['cif_key']
    assert app.customer_detail([key],[0],result[-2],.1) is not None
    assert not app.update('invalid','All',[app.RATE_MIN,app.RATE_MAX],.1)[-2]
