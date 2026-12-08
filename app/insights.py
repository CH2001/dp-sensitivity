"""Portfolio market context and model what-if calculations (synthetic demo)."""
import numpy as np
import pandas as pd
from engine import FEATURES, LABELS, FLOOR, features, forecast, step

BANKS = ['Maybank', 'RHB', 'Public Bank']
BANK_MAP = dict(zip(['Mock Bank A', 'Mock Bank B', 'Mock Bank C'], BANKS))
# The OPR series is deliberately synthetic; not a BNM historical series.

def market_data(peers):
    out = peers.copy()
    out['competitor'] = out.competitor.replace(BANK_MAP)
    out['opr_pct'] = np.where(out.snapshot_month < '2025-07', 3.00, 2.75)
    return out


def market_snapshot(df, peers, delta):
    """Match banks to the scoring cohort's SBU mix; CA-exposure weighted."""
    if df.empty:
        return pd.DataFrame(columns=['label', 'rate_pct'])
    weights = df.groupby('sbu').ca_avg_balance.sum()
    if weights.sum() == 0:
        weights = df.groupby('sbu').size().astype(float)
    weights /= weights.sum()
    current = np.average(df.ca_rate_pct, weights=df.ca_avg_balance) if df.ca_avg_balance.sum() else df.ca_rate_pct.mean()
    rows = [('Our current CA', current), ('Our simulated CA', current + delta)]
    for bank in BANKS:
        rates = peers[peers.competitor.eq(bank)].set_index('sbu').ca_rate_pct.reindex(weights.index)
        if rates.isna().any():
            raise ValueError('Missing comparable mock peer rate for ' + bank)
        rows.append((bank, float(rates.dot(weights))))
    return pd.DataFrame(rows, columns=['label', 'rate_pct'])


def market_trend(df, history):
    """Historical synthetic peer rates at a fixed scoring-cohort SBU mix."""
    weights = df.groupby('sbu').ca_avg_balance.sum()
    if weights.sum() == 0:
        weights = df.groupby('sbu').size().astype(float)
    weights /= weights.sum()
    h = history[history.sbu.isin(weights.index)].copy()
    h['weighted'] = h.ca_rate_pct * h.sbu.map(weights)
    return h.groupby(['snapshot_month','competitor'],as_index=False).weighted.sum()


def _monthly_drivers(df, rate, model):
    """Exact one-month movement bridge for the supplied starting state."""
    nxt, raw, x = step(df, rate, model)
    beta = pd.Series(model['coefficients'])
    ref = pd.Series(model['feature_means'])
    exposure = df.ca_avg_balance.clip(lower=FLOOR)/100
    c = (x-ref).mul(beta).mul(exposure, axis=0).sum()
    price = c.pop('rate_advantage_pp') + c.pop('eb_rate_advantage_pp')
    result = {'Customer reference': float(((df.customer_effect+ref.dot(beta))*exposure).sum()), 'CA rate vs peer':float(price)}
    result.update({LABELS[k]:float(c[k]) for k in c.index})
    adjustment = float((nxt.ca_avg_balance-raw).sum())
    if abs(adjustment)>1e-6:
        result['Nonnegative balance adjustment'] = adjustment
    return result, nxt


def portfolio_drivers(df, delta, model, horizon=1):
    """Cumulative movement bridge from scoring month to T+1 or T+2.

    T+2 sums the two monthly bridges, recalculating features and exposure
    at the recursively predicted T+1 state. Not causal feature attribution.
    """
    if horizon not in (1, 2):
        raise ValueError('Horizon must be 1 or 2')
    rate = df.ca_rate_pct + delta
    if (rate < 0).any():
        raise ValueError('Scenario would produce a negative CA rate')
    result, nxt = _monthly_drivers(df, rate, model)
    if horizon == 2:
        second, _ = _monthly_drivers(nxt, rate, model)
        for key, value in second.items():
            result[key] = result.get(key, 0.0) + value
    return result


# Explorer uses a discrete slider index. Each lever has its own human-readable unit.
LEVERS = {
    'own_rate': ('Own CA rate', .05, 'pp'),
    'peer_rate': ('Competitor CA rate', .05, 'pp'),
    'repayment': ('Monthly loan repayment', 10, '%'),
    'fd': ('FD average balance', 10, '%'),
    'activity': ('Transaction count', 10, '%'),
    'previous': ('Previous CA movement', .5, 'pp'),
}

def lever_value(key, index):
    return float(index)*LEVERS[key][1]


def lever_label(key, value):
    return f'{value:+.2f} pp' if LEVERS[key][2]=='pp' else f'{value:+.0f}%'


def altered(df, delta, key, value):
    """Perturb one scoring input; all changes are hypothetical and noncausal."""
    d = df.copy()
    if key=='own_rate':
        delta += value
    elif key=='peer_rate':
        d['peer_rate_pct'] += value
    elif key=='repayment':
        d['monthly_loan_repayment'] *= 1+value/100
    elif key=='fd':
        d['fd_avg_balance'] *= 1+value/100
    elif key=='activity':
        d['txn_count'] = d.txn_count * (1+value/100)
    elif key=='previous':
        d['previous_growth_pct'] += value
    else:
        raise ValueError('Unknown lever')
    if (d.ca_rate_pct+delta<0).any() or (d.peer_rate_pct<0).any():
        return None, delta
    return d, delta


def effect_curve(df, delta, key, model):
    """Relative to the active slider scenario, not the unchanged-rate baseline."""
    base = forecast(df, delta, model)
    baseline = forecast(df, 0, model)
    totals = (float(baseline.t1.sum()), float(baseline.t2.sum()), float(base.t1.sum()), float(base.t2.sum()))
    rows=[]
    for index in range(-4,5):
        value=lever_value(key,index)
        d, rate=altered(df,delta,key,value)
        if d is None:
            rows.append((index,value,np.nan,np.nan,True,False,*totals,np.nan,np.nan))
            continue
        f=forecast(d,rate,model)
        outside = bool((~f.rate.between(model['training_rate_min'],model['training_rate_max'])).any())
        rows.append((index,value,float((f.t1-base.t1).sum()),float((f.t2-base.t2).sum()),False,outside,*totals,float(f.t1.sum()),float(f.t2.sum())))
    return pd.DataFrame(rows,columns=['index','value','t1','t2','invalid','rate_outside','baseline_t1','baseline_t2','active_t1','active_t2','adjusted_t1','adjusted_t2'])
