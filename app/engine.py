"""Shared forecast engine. Rates are annual human percentages, changes are pp."""
import numpy as np
import pandas as pd

FEATURES = ['rate_advantage_pp','eb_rate_advantage_pp','previous_growth_pct','loan_burden_pct','fd_share_pct','activity_100']
LABELS = dict(zip(FEATURES,['CA rate vs peer','Additional EB rate sensitivity','Previous CA movement','Loan repayment burden','FD share of deposits','Transaction activity']))
FLOOR = 10000.0

def features(df, rate):
    x = pd.DataFrame(index=df.index)
    x['rate_advantage_pp'] = rate - df.peer_rate_pct
    x['eb_rate_advantage_pp'] = x.rate_advantage_pp * (df.sbu == 'EB').astype(float)
    x['previous_growth_pct'] = df.previous_growth_pct
    x['loan_burden_pct'] = 100 * df.monthly_loan_repayment / df.ca_avg_balance.clip(lower=FLOOR)
    x['fd_share_pct'] = 100 * df.fd_avg_balance / (df.ca_avg_balance + df.fd_avg_balance).clip(lower=1)
    x['activity_100'] = df.txn_count / 100
    return x[FEATURES]

def step(df, rate, model):
    x = features(df, rate)
    slope = pd.Series(model['coefficients'])
    growth = df.customer_effect + x.dot(slope)
    exposure = df.ca_avg_balance.clip(lower=FLOOR)
    raw = df.ca_avg_balance + exposure * growth / 100
    balance = raw.clip(lower=0)
    nxt = df.copy()
    nxt['previous_growth_pct'] = 100 * (balance - df.ca_avg_balance) / exposure
    nxt['ca_avg_balance'] = balance
    return nxt, raw, x

def forecast(df, delta, model):
    rate = df.ca_rate_pct + delta
    if (rate < 0).any():
        raise ValueError('Scenario would produce a negative CA rate')
    first, raw1, _ = step(df, rate, model)
    second, raw2, _ = step(first, rate, model)
    out = pd.DataFrame(index=df.index)
    out['cif_key'] = df.cif_key
    out['current'] = df.ca_avg_balance
    out['rate'] = rate
    out['t1'] = first.ca_avg_balance
    out['t2'] = second.ca_avg_balance
    out['cost1'] = out.t1 * rate / 1200
    out['cost2'] = out.t2 * rate / 1200
    out['clipped'] = (raw1 < 0) | (raw2 < 0)
    return out

def compare(df, delta, model):
    a = forecast(df, 0, model)
    b = forecast(df, delta, model)
    out = df.copy()
    for h in [1,2]:
        out[f'baseline_t{h}'] = a[f't{h}']
        out[f'scenario_t{h}'] = b[f't{h}']
        out[f'lift_t{h}'] = b[f't{h}'] - a[f't{h}']
        out[f'baseline_move_t{h}'] = a[f't{h}'] - a.current
        out[f'scenario_move_t{h}'] = b[f't{h}'] - b.current
        out[f'cost_t{h}'] = b[f'cost{h}'] - a[f'cost{h}']
    out['scenario_rate_pct'] = b.rate
    out['clipped'] = a.clipped | b.clipped
    return out

def explain_t1(df, delta, model):
    """Exact additive T+1 MYR bridge, including floor adjustment."""
    x = features(df, df.ca_rate_pct + delta)
    beta = pd.Series(model['coefficients'])
    reference = pd.Series(model['feature_means'])
    exposure = float(df.ca_avg_balance.clip(lower=FLOOR).iloc[0]) / 100
    # Merge two price terms for a business-readable driver.
    contrib = ((x.iloc[0] - reference) * beta * exposure).to_dict()
    price = contrib.pop('rate_advantage_pp') + contrib.pop('eb_rate_advantage_pp')
    base = (float(df.customer_effect.iloc[0]) + reference.dot(beta)) * exposure
    raw_move = base + price + sum(contrib.values())
    predicted = float(forecast(df, delta, model).t1.iloc[0] - df.ca_avg_balance.iloc[0])
    result = {'Customer reference':base, 'CA rate vs peer':price}
    result.update({LABELS[k]:v for k,v in contrib.items()})
    if abs(predicted - raw_move) > 1e-6:
        result['Nonnegative balance adjustment'] = predicted - raw_move
    return result
