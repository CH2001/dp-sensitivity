"""Model specification and exact per-customer equation audit."""
import pandas as pd
from engine import FEATURES, FLOOR, features, step

# Each standard change is expressed in the units of the actual model feature.
SPEC = [
    ('rate_advantage_pp', 'CA rate advantage', 'Own CA rate − peer CA rate (pp)', .10, '+0.10 pp rate advantage (CB)'),
    ('eb_rate_advantage_pp', 'Additional EB rate effect', 'Rate advantage × EB indicator (pp)', .10, '+0.10 pp rate advantage (EB extra)'),
    ('previous_growth_pct', 'Previous CA movement', 'Previous normalized movement (%)', 1., '+1 pp previous movement'),
    ('loan_burden_pct', 'Loan repayment burden', '100 × monthly repayment / exposure (%)', 1., '+1 pp repayment burden'),
    ('fd_share_pct', 'FD share of deposits', '100 × FD / max(CA + FD, RM1) (%)', 1., '+1 pp FD share'),
    ('activity_100', 'Transaction activity', 'Monthly transaction count / 100', 1., '+100 transactions'),
]


def coefficient_rows(model):
    return [{'key':key,'driver':name,'definition':definition,'coefficient':float(model['coefficients'][key]),'change':change,'example':example,'effect_pp':float(model['coefficients'][key])*change} for key,name,definition,change,example in SPEC]


def equation_audit(df, delta, model):
    """Exact month-by-month calculation for one CIF, not centered contributions."""
    if len(df)!=1:
        raise ValueError('Select exactly one customer')
    rate=df.ca_rate_pct+float(delta)
    if (rate<0).any():
        raise ValueError('Negative CA rate')
    beta=pd.Series(model['coefficients'])
    audits=[]
    for h in [1,2]:
        x=features(df,rate).iloc[0]
        alpha=float(df.customer_effect.iloc[0])
        exposure=max(float(df.ca_avg_balance.iloc[0]),FLOOR)
        opening=float(df.ca_avg_balance.iloc[0])
        terms=[{'key':key,'value':float(x[key]),'coefficient':float(beta[key]),'product':float(x[key]*beta[key])} for key in FEATURES]
        g=alpha+sum(t['product'] for t in terms)
        nxt,raw,_=step(df,rate,model)
        balance=float(nxt.ca_avg_balance.iloc[0])
        audits.append({'horizon':h,'opening':opening,'exposure':exposure,'alpha':alpha,'terms':terms,'growth':g,'raw_balance':float(raw.iloc[0]),'balance':balance,'floor_adjustment':balance-float(raw.iloc[0]),'movement':balance-opening})
        df=nxt
    return audits
