"""Generate synthetic customer/account/loan panel, train FE, backtest and publish demo."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from engine import FEATURES, FLOOR, features, forecast, step
from insights import market_data

SECTORS = ['Manufacturing','Wholesale & retail','Construction','Professional services','Transport & logistics','Agriculture']
LOANS = ['Term loan','Hire purchase','Trade financing','Property financing','Working capital loan']
TRUE = dict(zip(FEATURES,[4.0,1.7,0.23,-0.17,0.012,0.12]))

def save(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False,compression='gzip' if str(path).endswith('.gz') else None,float_format='%.6f')

def generate(n, seed):
    rng = np.random.default_rng(seed)
    months = pd.period_range('2024-01','2026-10',freq='M').astype(str)
    cif = np.array([f'CIF{i+1:06d}' for i in range(n)])
    sbu = rng.choice(['EB','CB'],n,p=[.72,.28])
    sector = rng.choice(SECTORS,n)
    initial = np.clip(rng.lognormal(11.1,0.95,n)*np.where(sbu=='CB',4,1),10000,4000000)
    effect = rng.normal(-1.4,.65,n)
    ca_count = rng.choice([1,2,3],n,p=[.65,.30,.05])
    fd_count = rng.choice([0,1,2],n,p=[.43,.48,.09])
    loan_count = rng.choice([0,1,2],n,p=[.35,.50,.15])
    cust = pd.DataFrame({'cif_key':cif,'sbu':sbu,'sector':sector,'customer_name':['Mock Business %06d'%(i+1) for i in range(n)]})
    def make_ids(counts,prefix):
        owners = np.repeat(np.arange(n),counts)
        ids = np.array([f'{prefix}{i+1:07d}' for i in range(len(owners))])
        weights = rng.uniform(.2,1,len(owners))
        weights /= np.bincount(owners,weights,minlength=n)[owners]
        return owners,ids,weights
    co,ca_ids,cw = make_ids(ca_count,'CA')
    fo,fd_ids,fw = make_ids(fd_count,'FD')
    lo,loan_ids,lw = make_ids(loan_count,'LN')
    loan_type = rng.choice(LOANS,len(lo))
    loan_principal = initial[lo]*rng.uniform(.3,3,len(lo))*lw
    loan_rate = rng.uniform(3.8,7.2,len(lo))
    term = rng.integers(60,181,len(lo))
    monthly_rate = loan_rate/1200
    payment = loan_principal*monthly_rate/(1-(1+monthly_rate)**(-term))
    ca_products = rng.choice(['Business CA','Interest-bearing CA'],len(co),p=[.35,.65])
    # Fixed account rate offsets have zero balance-weighted mean for each CIF.
    off = rng.uniform(-.08,.08,len(co)); off -= np.bincount(co,cw*off,minlength=n)[co]
    fd_term = rng.choice([3,6,12],len(fo))
    peer_rows=[]; ca_rows=[]; fd_rows=[]; loan_rows=[]; panel=[]
    prev = np.zeros(n); balance = initial.copy()
    fd_base = initial*rng.uniform(.1,1.8,n)*(fd_count>0)
    prev_state = None
    for j,month in enumerate(months):
        market = .98 + .09*np.sin(j/4) - .13*(j>=18)
        peers = {'EB':market,'CB':market+.18}
        for group in ['EB','CB']:
            for bank,offset in [('Mock Bank A',-.12),('Mock Bank B',0),('Mock Bank C',.12)]:
                peer_rows.append((month,group,bank,peers[group]+offset,2.65+offset+.12*(group=='CB')-.2*(j>=18)))
        peer = np.where(sbu=='EB',peers['EB'],peers['CB'])
        # Rate independently assigned at start of month; varies across CIFs/months.
        rate = np.round(np.clip(peer+rng.uniform(-.62,.72,n),.30,2.35),3)
        if prev_state is not None:
            xx=features(prev_state,rate)
            xx['rate_advantage_pp']=rate-prev_state.peer_rate_pct
            xx['eb_rate_advantage_pp']=xx.rate_advantage_pp*(sbu=='EB')
            growth=effect+xx.dot(pd.Series(TRUE)).to_numpy()+rng.normal(0,1.35,n)
            new=np.maximum(balance+np.maximum(balance,FLOOR)*growth/100,1000)
            prev=100*(new-balance)/np.maximum(balance,FLOOR)
            balance=new
        fd_bal = fd_base*np.clip(1+.13*np.sin(j/3)+rng.normal(0,.12,n),.4,1.7)
        fd_rate = 2.65+.12*(sbu=='CB')-.2*(j>=18)+rng.normal(0,.07,n)
        # Contractual amortization with occasional extra repayment; actual paid principal + interest.
        interest = loan_principal*monthly_rate
        paid = np.minimum(loan_principal+interest,payment*rng.choice([1.,1.6,.5],len(lo),p=[.75,.15,.10]))
        loan_principal=np.maximum(0,loan_principal+interest-paid)
        repayment=np.bincount(lo,paid,minlength=n)
        outstanding=np.bincount(lo,loan_principal,minlength=n)
        txn=rng.poisson(np.clip((35+balance/6500)*rng.lognormal(0,.55,n),15,700))
        state=pd.DataFrame({'snapshot_month':month,'cif_key':cif,'sbu':sbu,'sector':sector,'ca_avg_balance':balance,'ca_rate_pct':rate,'peer_rate_pct':peer,'fd_avg_balance':fd_bal,'monthly_loan_repayment':repayment,'loan_outstanding':outstanding,'txn_count':txn,'previous_growth_pct':prev,'ca_accounts':ca_count,'fd_accounts':fd_count,'loan_accounts':loan_count})
        panel.append(state); prev_state=state
        ca_rows.append(pd.DataFrame({'snapshot_month':month,'cif_key':cif[co],'account_id':ca_ids,'product':ca_products,'avg_balance':balance[co]*cw,'rate_pct':rate[co]+off}))
        fd_rows.append(pd.DataFrame({'snapshot_month':month,'cif_key':cif[fo],'account_id':fd_ids,'product':'Fixed deposit','avg_balance':fd_bal[fo]*fw,'rate_pct':fd_rate[fo],'tenor_months':fd_term}))
        loan_rows.append(pd.DataFrame({'snapshot_month':month,'cif_key':cif[lo],'loan_id':loan_ids,'loan_type':loan_type,'monthly_repayment':paid,'outstanding_balance':loan_principal,'rate_pct':loan_rate}))
    return cust,pd.concat(panel,ignore_index=True),pd.concat(ca_rows,ignore_index=True),pd.concat(fd_rows,ignore_index=True),pd.concat(loan_rows,ignore_index=True),pd.DataFrame(peer_rows,columns=['snapshot_month','sbu','competitor','ca_rate_pct','fd_rate_pct'])

def train(panel):
    d=panel.sort_values(['cif_key','snapshot_month']).copy()
    g=d.groupby('cif_key',sort=False)
    d['future_balance']=g.ca_avg_balance.shift(-1)
    d['future_rate']=g.ca_rate_pct.shift(-1)
    d['future_month']=g.snapshot_month.shift(-1)
    d['target']=100*(d.future_balance-d.ca_avg_balance)/d.ca_avg_balance.clip(lower=FLOOR)
    t=d[(d.future_month<='2026-04') & d.future_balance.notna() & (d.snapshot_month>'2024-01')].copy()
    x=features(t,t.future_rate); x['cif_key']=t.cif_key
    xm=x[FEATURES]-x.groupby('cif_key')[FEATURES].transform('mean')
    ym=t.target-t.groupby('cif_key').target.transform('mean')
    beta,_,rank,_=np.linalg.lstsq(xm.to_numpy(),ym.to_numpy(),rcond=None)
    if rank!=len(FEATURES): raise ValueError('Rank deficient design')
    coef=dict(zip(FEATURES,map(float,beta)))
    eff=(t.target-x[FEATURES].dot(pd.Series(coef))).groupby(t.cif_key).mean()
    model={'model_version':'customer-fe-v2','coefficients':coef,'feature_means':x[FEATURES].mean().to_dict(),'true_coefficients':TRUE,'training_rows':len(t),'training_customers':len(eff),'train_outcome_end':'2026-04','scoring_month':'2026-10','rate_delta_min':-.20,'rate_delta_max':.50,'training_rate_min':float(t.future_rate.min()),'training_rate_max':float(t.future_rate.max()),'fixed_effect_fallback':float(eff.mean()),'features':FEATURES}
    d['customer_effect']=d.cif_key.map(eff).fillna(eff.mean())
    d['future_balance2']=d.groupby('cif_key').ca_avg_balance.shift(-2)
    d['future_rate2']=d.groupby('cif_key').ca_rate_pct.shift(-2)
    d['future_peer']=d.groupby('cif_key').peer_rate_pct.shift(-1)
    # Backtest uses frozen current rate for both horizons, matching app policy.
    metrics=[]
    for split,origins in [('TEST',['2026-05','2026-06']),('OOT',['2026-07','2026-08','2026-09'])]:
        for h in [1,2]:
            sub=d[d.snapshot_month.isin(origins)].copy()
            target='future_balance' if h==1 else 'future_balance2'
            sub=sub[sub[target].notna()]
            frozen=forecast(sub,0,model)[f't{h}']
            first,_,_=step(sub,sub.future_rate,model)
            planned=first.ca_avg_balance
            if h==2:
                second,_,_=step(first,sub.future_rate2,model)
                planned=second.ca_avg_balance
            actual=sub[target]
            for policy,pred in [('Frozen current rate',frozen),('Known future offer (conditional)',planned)]:
                err=pred-actual
                metrics.append({'split':split,'horizon':h,'policy':policy,'rows':len(sub),'origins':','.join(sorted(sub.snapshot_month.unique())),'mae_myr':float(err.abs().mean()),'naive_mae_myr':float((sub.ca_avg_balance-actual).abs().mean()),'bias_pct':float(100*err.sum()/actual.sum()),'portfolio_monthly_abs_error_pct':float((err.groupby(sub.snapshot_month).sum().abs()/actual.groupby(sub.snapshot_month).sum()*100).mean())})
    return d,model,pd.DataFrame(metrics)

def main(n=6000,seed=42,output=None,publish=None):
    output=Path(output or ROOT/'data'); publish=Path(publish or ROOT/'app'/'demo_data')
    output.mkdir(parents=True,exist_ok=True); publish.mkdir(parents=True,exist_ok=True)
    cust,panel,ca,fd,loan,peer=generate(n,seed)
    peer=market_data(peer)
    d,model,metrics=train(panel)
    for name,df in [('customer_master',cust),('customer_monthly',panel),('ca_monthly',ca),('fd_monthly',fd),('loan_monthly',loan),('competitor_monthly',peer)]:
        save(df,output/(name+'.csv.gz'))
    score=d[d.snapshot_month=='2026-10'][list(panel.columns)+['customer_effect']].merge(cust[['cif_key','customer_name']],on='cif_key',validate='one_to_one')
    history=panel[panel.snapshot_month>='2025-11'][['snapshot_month','cif_key','ca_avg_balance','fd_avg_balance','monthly_loan_repayment','ca_rate_pct']]
    for name,df in [('scoring',score),('history',history),('ca_accounts',ca[ca.snapshot_month=='2026-10']),('fd_accounts',fd[fd.snapshot_month=='2026-10']),('loans',loan[loan.snapshot_month=='2026-10']),('competitor',peer[peer.snapshot_month=='2026-10']),('market_history',peer),('metrics',metrics)]:
        save(df,publish/(name+'.csv.gz'))
    model['row_counts']={'customers':len(cust),'customer_monthly':len(panel),'ca_monthly':len(ca),'fd_monthly':len(fd),'loan_monthly':len(loan),'competitor_monthly':len(peer)}
    model['seed']=seed
    (publish/'model.json').write_text(json.dumps(model,indent=2))
    print(json.dumps(model,indent=2)); print(metrics.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--customers',type=int,default=6000); p.add_argument('--seed',type=int,default=42); p.add_argument('--output'); p.add_argument('--publish'); a=p.parse_args(); main(a.customers,a.seed,a.output,a.publish)
