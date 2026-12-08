from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from insights import BANKS, LEVERS, market_snapshot, market_trend, portfolio_drivers, effect_curve, market_data
from engine import compare, forecast, explain_t1
D=ROOT/'app'/'demo_data'; M=json.loads((D/'model.json').read_text()); S=pd.read_csv(D/'scoring.csv.gz'); P=pd.read_csv(D/'competitor.csv.gz'); H=pd.read_csv(D/'market_history.csv.gz')

def test_mock_rates_reconcile():
    assert set(P.competitor)==set(BANKS)
    assert H.opr_pct.groupby(H.snapshot_month).nunique().eq(1).all()
    peers=P.groupby('sbu').ca_rate_pct.mean()
    assert np.allclose(S.peer_rate_pct,S.sbu.map(peers),atol=1e-6,rtol=0)
    for _,s in S.groupby('sbu'):
        a=market_snapshot(s,P,.1)
        assert a.loc[a.label.isin(BANKS),'rate_pct'].mean()==pytest.approx(s.peer_rate_pct.mean(),abs=1e-6)
        assert a.rate_pct.iloc[1]-a.rate_pct.iloc[0]==pytest.approx(.1)
    a=market_snapshot(S,P,.1)
    assert a.loc[a.label.isin(BANKS),'rate_pct'].mean()==pytest.approx(np.average(S.peer_rate_pct,weights=S.ca_avg_balance),abs=1e-6)
    trend=market_trend(S,H)
    last=trend[trend.snapshot_month.eq('2026-10')].set_index('competitor').weighted
    assert np.allclose(a.set_index('label').loc[BANKS,'rate_pct'],last.reindex(BANKS))

def test_portfolio_driver_bridge():
    for s in [S,S[S.sector=='Construction'],S.iloc[:1]]:
        for delta in [-.2,0,.1,.5]:
            c=portfolio_drivers(s,delta,M)
            assert sum(c.values())==pytest.approx(compare(s,delta,M).scenario_move_t1.sum(),abs=1e-5)
            if len(s)==1:
                assert c==pytest.approx(explain_t1(s,delta,M),abs=1e-5)

def test_effects_zero_and_direction():
    for key in LEVERS:
        c=effect_curve(S,.1,key,M)
        assert np.allclose(c.loc[c['index'].eq(0),['t1','t2']],0)
        assert len(c)==9
    own=effect_curve(S,.1,'own_rate',M)
    assert own.t1.is_monotonic_increasing
    peer=effect_curve(S,.1,'peer_rate',M)
    assert peer.t1.is_monotonic_decreasing
    repay=effect_curve(S,.1,'repayment',M)
    assert repay.t1.is_monotonic_decreasing
    assert own.loc[own['index'].eq(2),'t1'].iloc[0]==pytest.approx((forecast(S,.2,M).t1-forecast(S,.1,M).t1).sum())

def test_invalid_negative_rate():
    c=effect_curve(S,-.2,'own_rate',M)
    assert c.invalid.any() and c.loc[c.invalid,'t1'].isna().all()

def test_dash_insights_if_installed():
    pytest.importorskip('dash')
    import app
    band=[app.RATE_MIN,app.RATE_MAX]
    assert len(app.update_insights('All','All',band,.1))==4
    assert len(app.update_effect('repayment',2,'All','All',band,.1))==5
    assert len(app.update_effect('own_rate',-4,'All','All',band,-.2))==5
    assert len(app.update_insights('invalid','All',band,.1))==4
