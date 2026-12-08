# Databricks notebook source
# MAGIC %md
# MAGIC # Deposit portfolio analytics | V2.1
# MAGIC **End-to-end customer panel regression · Synthetic commercial banking data**
# MAGIC
# MAGIC This notebook reproduces the V2.1 modelling methodology and explicitly reconstructs the customer panel from CA, FD, loan, customer and competitor sources. It can run independently of the Dash project: the default generates the same synthetic source tables; optionally point to the existing V2.1 `data/` directory. No private or actual bank data is used. All named bank rates and OPR are mock values.
# MAGIC
# MAGIC **Workflow:** data generation/loading → quality checks → customer-month aggregation → joins → EDA → feature engineering → temporal split → fixed-effects regression → backtests → scenario scoring → explanation → optional export.
# MAGIC
# MAGIC The target is the change in monthly **CA average balance**, not actual cash flow. FD and loans provide context and predictors; FD balances and loan repayments are not themselves forecast. One customer model is applied recursively at T+1 and T+2. Rate changes are percentage points (1.20% + 0.10 pp = 1.30%).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 00 | Environment and configuration
# MAGIC Run the install cell only if your environment is missing packages. On Databricks, attach Python compute and restart the Python process after installing if prompted. For persistence, set an authorized `/Volumes/catalog/schema/volume/...` output path. The default runs locally in memory with 6,000 customers × 34 months.

# COMMAND ----------

# Optional: uncomment if packages are missing.
# %pip install "numpy>=1.24,<3" "pandas>=2,<3" "matplotlib>=3.7" "ipywidgets>=8"

# COMMAND ----------

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

SEED = 42
N_CUSTOMERS = 6000
USE_EXISTING_DATA = False
DATA_DIR = Path("./data")
EXPORT_APP_FILES = False
OUTPUT_DIR = Path("./deposit_notebook_output")
TRAIN_OUTCOME_END = "2026-04"
TEST_ORIGINS = ["2026-05", "2026-06"]
OOT_ORIGINS = ["2026-07", "2026-08", "2026-09"]
SCORING_MONTH = "2026-10"
RATE_CHANGE_PP = 0.10
FLOOR = 10000.0
FEATURES = ['rate_advantage_pp','eb_rate_advantage_pp','previous_growth_pct','loan_burden_pct','fd_share_pct','activity_100']
LABELS = dict(zip(FEATURES,['CA rate vs peer','Additional EB rate sensitivity','Previous CA movement','Loan repayment burden','FD share of deposits','Transaction activity']))
TRUE = dict(zip(FEATURES,[4.0,1.7,0.23,-0.17,0.012,0.12]))
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", "{:,.4f}".format)
plt.rcParams.update({'figure.figsize':(10,4),'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 01 | Generate or load source data
# MAGIC The generator is the V2.1 synthetic fixture. It assigns monthly rates independently across CIFs, simulates CA balances from known coefficients, apportions balances to accounts, and amortizes loan facilities. The supplied customer-month table is used ONLY for transaction counts and independent reconciliation, not for precomputed balance features. The mock generator’s internal feature function is also the modelling feature contract.

# COMMAND ----------

def features(df, rate):
    x = pd.DataFrame(index=df.index)
    x['rate_advantage_pp'] = rate - df.peer_rate_pct
    x['eb_rate_advantage_pp'] = x.rate_advantage_pp * (df.sbu == 'EB').astype(float)
    x['previous_growth_pct'] = df.previous_growth_pct
    x['loan_burden_pct'] = 100 * df.monthly_loan_repayment / df.ca_avg_balance.clip(lower=FLOOR)
    x['fd_share_pct'] = 100 * df.fd_avg_balance / (df.ca_avg_balance + df.fd_avg_balance).clip(lower=1)
    x['activity_100'] = df.txn_count / 100
    return x[FEATURES]

# COMMAND ----------

SECTORS = ['Manufacturing','Wholesale & retail','Construction','Professional services','Transport & logistics','Agriculture']
LOANS = ['Term loan','Hire purchase','Trade financing','Property financing','Working capital loan']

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

# COMMAND ----------

BANKS = ['Maybank', 'RHB', 'Public Bank']
BANK_MAP = dict(zip(['Mock Bank A', 'Mock Bank B', 'Mock Bank C'], BANKS))
# The OPR series is deliberately synthetic; not a BNM historical series.

def market_data(peers):
    out = peers.copy()
    out['competitor'] = out.competitor.replace(BANK_MAP)
    out['opr_pct'] = np.where(out.snapshot_month < '2025-07', 3.00, 2.75)
    return out

# COMMAND ----------

if USE_EXISTING_DATA:
    customer = pd.read_csv(DATA_DIR / 'customer_master.csv.gz', dtype={'cif_key':str})
    source_panel = pd.read_csv(DATA_DIR / 'customer_monthly.csv.gz', dtype={'cif_key':str,'snapshot_month':str})
    ca = pd.read_csv(DATA_DIR / 'ca_monthly.csv.gz', dtype={'cif_key':str,'account_id':str,'snapshot_month':str})
    fd = pd.read_csv(DATA_DIR / 'fd_monthly.csv.gz', dtype={'cif_key':str,'account_id':str,'snapshot_month':str})
    loan = pd.read_csv(DATA_DIR / 'loan_monthly.csv.gz', dtype={'cif_key':str,'loan_id':str,'snapshot_month':str})
    peer = pd.read_csv(DATA_DIR / 'competitor_monthly.csv.gz', dtype={'snapshot_month':str})
else:
    customer, source_panel, ca, fd, loan, peer = generate(N_CUSTOMERS, SEED)
peer = market_data(peer) if 'opr_pct' not in peer else peer
KEY = ['snapshot_month','cif_key']
activity = source_panel[KEY+['txn_count']].copy()
raw = {'Customer master':customer,'Customer monthly source':source_panel,'CA monthly':ca,'FD monthly':fd,'Loan monthly':loan,'Competitor monthly':peer}
display(pd.DataFrame([{'table':k,'rows':len(v),'columns':len(v.columns)} for k,v in raw.items()]))
for name, frame in raw.items():
    print(name)
    display(frame.head(2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 02 | Data cleaning and quality gates
# MAGIC Strict validation is intentional: unexpected nulls, duplicate business keys, invalid dates, orphan CIFs and negative amounts are errors rather than silently discarded. Missing FD/loan records are interpreted as zero only because this synthetic source is complete. In production, validate feed completeness before using this rule. Account rates are human percentages, not decimals. Monthly average balance is supplied by the mock source; real data should compute it from daily balances with a documented day-count convention.

# COMMAND ----------

def clean_table(df, keys, numeric, name):
    d = df.copy()
    for col in keys:
        d[col] = d[col].astype('string').str.strip()
        assert d[col].notna().all() and d[col].ne('').all(), f'{name}: missing key {col}'
    if 'snapshot_month' in d:
        d['snapshot_month'] = pd.to_datetime(d.snapshot_month, format='%Y-%m', errors='raise').dt.strftime('%Y-%m')
    for col in numeric:
        d[col] = pd.to_numeric(d[col], errors='raise')
        assert np.isfinite(d[col]).all(), f'{name}: missing/nonfinite {col}'
        assert d[col].ge(0).all(), f'{name}: negative {col}'
    duplicates = int(d.duplicated(keys).sum())
    assert duplicates == 0, f'{name}: {duplicates} duplicate keys; resolve upstream'
    return d

customer = clean_table(customer,['cif_key'],[],'Customer')
ca = clean_table(ca,KEY+['account_id'],['avg_balance','rate_pct'],'CA')
fd = clean_table(fd,KEY+['account_id'],['avg_balance','rate_pct','tenor_months'],'FD')
loan = clean_table(loan,KEY+['loan_id'],['monthly_repayment','outstanding_balance','rate_pct'],'Loan')
activity = clean_table(activity,KEY,['txn_count'],'Activity')
peer = clean_table(peer,['snapshot_month','sbu','competitor'],['ca_rate_pct','fd_rate_pct','opr_pct'],'Peer')
assert customer[['sbu','sector','customer_name']].notna().all().all()
assert set(customer.sbu) <= {'EB','CB'}
assert loan.loan_type.notna().all()
for name,d in [('CA',ca),('FD',fd),('Loan',loan),('Activity',activity)]:
    assert d.cif_key.isin(customer.cif_key).all(), f'{name}: orphan CIF'
for d in [ca,fd,loan,peer]:
    for col in [c for c in d if c.endswith('rate_pct')]:
        assert d[col].le(100).all(), f'Check rate units: {col}'
assert peer.groupby(['snapshot_month','sbu']).competitor.nunique().eq(3).all()
assert peer.groupby('snapshot_month').opr_pct.nunique().eq(1).all()
quality = pd.DataFrame([{'table':name,'rows':len(d),'null_cells':int(d.isna().sum().sum()),'duplicate_keys':int(d.duplicated(k).sum())} for name,d,k in [('Customer',customer,['cif_key']),('CA',ca,KEY+['account_id']),('FD',fd,KEY+['account_id']),('Loan',loan,KEY+['loan_id']),('Activity',activity,KEY),('Peer',peer,['snapshot_month','sbu','competitor'])]])
display(quality)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 03 | Aggregate accounts to customer-month grain
# MAGIC Avoid a many-to-many join between CA, FD and loans: aggregate each source separately first. The CA interest rate is balance-weighted across accounts, with a simple mean fallback if all balances are zero. Loan type remains available at facility level and as a monthly customer type summary. The model uses repayment burden rather than separate static loan-type dummies; static attributes are absorbed by customer fixed effects.

# COMMAND ----------

ca['weighted_interest'] = ca.avg_balance * ca.rate_pct
ca_agg = ca.groupby(KEY,as_index=False).agg(ca_avg_balance=('avg_balance','sum'),ca_accounts=('account_id','nunique'),weighted_interest=('weighted_interest','sum'),simple_rate=('rate_pct','mean'))
ca_agg['ca_rate_pct'] = np.where(ca_agg.ca_avg_balance.gt(0),ca_agg.weighted_interest/ca_agg.ca_avg_balance.replace(0,np.nan),ca_agg.simple_rate)
ca_agg = ca_agg.drop(columns=['weighted_interest','simple_rate'])
fd_agg = fd.groupby(KEY,as_index=False).agg(fd_avg_balance=('avg_balance','sum'),fd_accounts=('account_id','nunique'))
loan_agg = loan.groupby(KEY,as_index=False).agg(monthly_loan_repayment=('monthly_repayment','sum'),loan_outstanding=('outstanding_balance','sum'),loan_accounts=('loan_id','nunique'),loan_types=('loan_type',lambda s: ', '.join(sorted(set(s)))))
peer_agg = peer.groupby(['snapshot_month','sbu'],as_index=False).agg(peer_rate_pct=('ca_rate_pct','mean'),peer_fd_rate_pct=('fd_rate_pct','mean'),opr_pct=('opr_pct','first'))
for name,d in [('CA',ca_agg),('FD',fd_agg),('Loan',loan_agg),('Peer',peer_agg)]:
    print(name, len(d))
    display(d.head(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 04 | Merge and reconcile
# MAGIC CA defines the eligible customer-month population. Left joins preserve its rows. FD and loan zero fills apply to unmatched synthetic customer-months only. Missing market or activity inputs are blocked. Compare the rebuilt panel to the original mock customer totals to verify no double counting.

# COMMAND ----------

panel = ca_agg.merge(customer,on='cif_key',how='left',validate='many_to_one')
panel = panel.merge(fd_agg,on=KEY,how='left',validate='one_to_one',indicator='fd_match')
panel = panel.merge(loan_agg,on=KEY,how='left',validate='one_to_one',indicator='loan_match')
panel = panel.merge(activity,on=KEY,how='left',validate='one_to_one',indicator='activity_match')
panel = panel.merge(peer_agg,on=['snapshot_month','sbu'],how='left',validate='many_to_one',indicator='peer_match')
for col in ['fd_match','loan_match','activity_match','peer_match']:
    print(col, panel[col].value_counts().to_dict())
for match, cols in [('fd_match',['fd_avg_balance','fd_accounts']),('loan_match',['monthly_loan_repayment','loan_outstanding','loan_accounts'])]:
    assert panel.loc[panel[match].eq('both'),cols].notna().all().all()
    panel.loc[panel[match].eq('left_only'),cols] = 0
panel['loan_types'] = panel.loan_types.fillna('No loan')
assert panel.activity_match.eq('both').all() and panel.peer_match.eq('both').all()
panel = panel.drop(columns=['fd_match','loan_match','activity_match','peer_match'])
assert len(panel)==len(ca_agg) and not panel.duplicated(KEY).any()
assert panel.notna().all().all()
for col in ['ca_accounts','fd_accounts','loan_accounts','txn_count']:
    panel[col] = panel[col].astype(int)
recon_cols = ['ca_avg_balance','fd_avg_balance','monthly_loan_repayment','loan_outstanding','ca_rate_pct','peer_rate_pct']
recon = panel[KEY+recon_cols].merge(source_panel[KEY+recon_cols],on=KEY,suffixes=('_rebuilt','_source'),validate='one_to_one')
recon_report = pd.DataFrame([{'field':c,'max_abs_difference':(recon[c+'_rebuilt']-recon[c+'_source']).abs().max()} for c in recon_cols])
display(recon_report)
assert recon_report.max_abs_difference.max()<0.02, 'Unexpected reconciliation difference'
display(panel.head())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 05 | Exploratory data analysis
# MAGIC Inspect coverage, balance movement, loan mix and rates before fitting. Market rates are fictional and used only to demonstrate the approach. OPR is displayed as market context, not used as a regression feature in V2.1.

# COMMAND ----------

monthly = panel.groupby('snapshot_month').agg(customers=('cif_key','nunique'),ca=('ca_avg_balance','sum'),fd=('fd_avg_balance','sum'),repayment=('monthly_loan_repayment','sum'))
display(monthly)
ax = (monthly[['ca','fd']]/1e6).plot(marker='o',title='Monthly portfolio average balances (RM million)')
ax.set_ylabel('RM million'); plt.xticks(rotation=45); plt.tight_layout(); plt.show()
ax = (monthly.repayment/1e6).plot(marker='o',title='Total monthly loan repayments (RM million)')
ax.set_ylabel('RM million'); plt.tight_layout(); plt.show()
latest = panel[panel.snapshot_month.eq(SCORING_MONTH)]
display(latest.groupby(['sbu','sector']).agg(customers=('cif_key','nunique'),ca_balance=('ca_avg_balance','sum'),fd_balance=('fd_avg_balance','sum'),repayment=('monthly_loan_repayment','sum')).sort_values('ca_balance',ascending=False))
loan_mix = loan[loan.snapshot_month.eq(SCORING_MONTH)].groupby('loan_type').agg(facilities=('loan_id','nunique'),repayment=('monthly_repayment','sum'),outstanding=('outstanding_balance','sum')).sort_values('repayment',ascending=False)
display(loan_mix)
(loan_mix.repayment/1e6).sort_values().plot.barh(title='Monthly repayments by loan type (RM million)'); plt.tight_layout(); plt.show()

# COMMAND ----------

# Fixed scoring-cohort SBU weights make historical comparisons consistent.
weights = latest.groupby('sbu').ca_avg_balance.sum()
weights = weights/weights.sum()
market = peer.assign(weighted_rate=peer.ca_rate_pct*peer.sbu.map(weights))
market = market.groupby(['snapshot_month','competitor']).weighted_rate.sum().unstack()
market['Mock OPR'] = peer.groupby('snapshot_month').opr_pct.first()
our_history = panel.assign(weighted=panel.ca_avg_balance*panel.ca_rate_pct).groupby('snapshot_month').agg(weighted=('weighted','sum'),balance=('ca_avg_balance','sum'))
market['Our CA'] = our_history.weighted/our_history.balance
market.plot(title='Mock market rate history (% p.a.)',marker='.',grid=True); plt.xticks(rotation=45); plt.ylabel('% p.a.'); plt.tight_layout(); plt.show()
display(market.tail())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 06 | Feature engineering and target construction
# MAGIC At origin month t, use historical data observed at t. The planned bank rate for t+1 is a scenario input; during training it is the historical realized next-month offer (known by construction in the synthetic generator). The peer benchmark stays at t. In real data, a historical realized future rate is not automatically a known planned offer. The target is 100 × (next average balance − current average balance) / max(current average balance, RM10,000). The floor is a stability scale, not an eligibility criterion. Calendar checks avoid treating nonconsecutive snapshots as adjacent months.

# COMMAND ----------

d = panel.sort_values(['cif_key','snapshot_month']).reset_index(drop=True)
d['month_ord'] = pd.PeriodIndex(d.snapshot_month,freq='M').asi8
g = d.groupby('cif_key',sort=False)
d['prior_balance'] = g.ca_avg_balance.shift(1)
d['prior_ord'] = g.month_ord.shift(1)
d['previous_growth_pct'] = 100*(d.ca_avg_balance-d.prior_balance)/d.prior_balance.clip(lower=FLOOR)
d.loc[d.month_ord-d.prior_ord!=1,'previous_growth_pct'] = np.nan
for h in [1,2]:
    suffix = '' if h==1 else '2'
    d['future_balance'+suffix] = g.ca_avg_balance.shift(-h)
    d['future_rate'+suffix] = g.ca_rate_pct.shift(-h)
    d['future_month'+suffix] = g.snapshot_month.shift(-h)
    valid = g.month_ord.shift(-h)-d.month_ord==h
    d.loc[~valid,['future_balance'+suffix,'future_rate'+suffix,'future_month'+suffix]] = np.nan
    d['target_t'+str(h)] = 100*(d['future_balance'+suffix]-d.ca_avg_balance)/d.ca_avg_balance.clip(lower=FLOOR)
d['target'] = d.target_t1
# No future balance enters the model design matrix.
display(d[KEY+['ca_avg_balance','previous_growth_pct','future_balance','future_rate','target','future_balance2','target_t2']].head(8))
display(pd.DataFrame({'feature':FEATURES,'meaning':[LABELS[k] for k in FEATURES]}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 07 | Time-based train, test, OOT and scoring splits
# MAGIC Training outcomes must occur no later than April 2026. May–June origins form TEST and July–September origins form OOT, only when the outcome is observed. September cannot have a T+2 actual with October as the latest snapshot. This matches V2.1's origin-based reporting; TEST T+2 outcomes through August overlap OOT outcome months, so OOT is not fully outcome-disjoint. A separate strict outcome-disjoint sensitivity check is included later. October has no future labels and is used only for scoring. No random split.

# COMMAND ----------

train = d[d.future_month.le(TRAIN_OUTCOME_END)&d.target.notna()&d.previous_growth_pct.notna()].copy()
train = train[train.groupby('cif_key').target.transform('count').ge(2)].copy()
assert train.future_month.max()<=TRAIN_OUTCOME_END
assert not train.empty
split_rows = []
for label, origins in [('TRAIN',sorted(train.snapshot_month.unique())),('TEST',TEST_ORIGINS),('OOT',OOT_ORIGINS),('SCORING',[SCORING_MONTH])]:
    for h in [1,2]:
        if label=='TRAIN' and h==2:
            continue  # only one fitted T+1 model
        base = train if label=='TRAIN' else d[d.snapshot_month.isin(origins)]
        subset = base if label=='SCORING' else base[base['target_t'+str(h)].notna()]
        split_rows.append({'split':label,'horizon':h,'rows':len(subset),'customers':subset.cif_key.nunique(),'origin_start':subset.snapshot_month.min(),'origin_end':subset.snapshot_month.max(),'outcome_end':None if label=='SCORING' else subset['future_month'+('' if h==1 else '2')].max()})
display(pd.DataFrame(split_rows))
X = features(train,train.future_rate)
y = train.target
assert np.isfinite(X.to_numpy()).all() and np.isfinite(y).all()
display(X.describe().T)
display(X.corr())
rate_diag = train.assign(rate_change_pp=train.future_rate-train.ca_rate_pct)
display(rate_diag.groupby('sbu').agg(rows=('cif_key','size'),customers=('cif_key','nunique'),changed_pct=('rate_change_pp',lambda x:100*x.abs().gt(1e-5).mean()),rate_change_std=('rate_change_pp','std')))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 08 | Fit customer fixed-effects panel regression
# MAGIC For each customer, subtract their historical training mean from the target and every predictor (within transformation). Estimate common slopes by least squares, then recover a customer intercept from the average training residual. There are no log transforms or month dummies. The EB interaction allows a separate rate slope. A static SBU or sector main effect cannot be separately identified from a CIF fixed effect.
# MAGIC
# MAGIC This is a predictive fixed-effects specification, not a causal identification strategy. Including lagged growth in a fixed-effects model can induce finite-panel dynamic bias. Real data may have endogenous pricing, time-varying confounding and common market shocks. Synthetic truth recovery is an implementation check only.

# COMMAND ----------

X_mean = X.groupby(train.cif_key).transform('mean')
y_mean = y.groupby(train.cif_key).transform('mean')
X_within = X-X_mean
y_within = y-y_mean
A = X_within.to_numpy()
b = y_within.to_numpy()
beta, _, rank, singular = np.linalg.lstsq(A,b,rcond=None)
assert rank==len(FEATURES), 'Rank deficient within-customer design'
coefficients = pd.Series(beta,index=FEATURES)
customer_effects = (y-X.dot(coefficients)).groupby(train.cif_key).mean()
d['customer_effect'] = d.cif_key.map(customer_effects).fillna(customer_effects.mean())
model = {'model_version':'customer-fe-v2-notebook','coefficients':coefficients.to_dict(),'feature_means':X.mean().to_dict(),'true_coefficients':TRUE,'training_rows':len(train),'training_customers':len(customer_effects),'train_outcome_end':TRAIN_OUTCOME_END,'scoring_month':SCORING_MONTH,'rate_delta_min':-.20,'rate_delta_max':.50,'training_rate_min':float(train.future_rate.min()),'training_rate_max':float(train.future_rate.max()),'fixed_effect_fallback':float(customer_effects.mean()),'features':FEATURES,'seed':SEED}
print('Training rows:',len(train),' | CIFs:',len(customer_effects),' | rank:',rank,' | condition number:',round(singular[0]/singular[-1],2))
within_resid = b-A@beta
within_r2 = 1-(within_resid@within_resid)/(b@b)
print('Within R²:',round(within_r2,4))
# CIF-clustered sandwich covariance (CR1 adjustment, including absorbed CIF effects in df).
cluster_scores = pd.DataFrame(A*within_resid[:,None],index=train.index,columns=FEATURES).groupby(train.cif_key).sum().to_numpy()
G,N,K = len(cluster_scores),len(train),len(FEATURES)
bread = np.linalg.inv(A.T@A)
cov = bread@(cluster_scores.T@cluster_scores)@bread*(G/(G-1))*((N-1)/(N-G-K))
se = np.sqrt(np.diag(cov))
coef_table = pd.DataFrame({'feature':FEATURES,'label':[LABELS[k] for k in FEATURES],'coefficient':beta,'cluster_se':se,'ci95_low':beta-1.96*se,'ci95_high':beta+1.96*se,'mock_true':[TRUE[k] for k in FEATURES]})
display(coef_table)
print('CB rate slope:',coefficients.rate_advantage_pp)
print('EB rate slope:',coefficients.rate_advantage_pp+coefficients.eb_rate_advantage_pp)
plt.errorbar(coef_table.coefficient,coef_table.label,xerr=1.96*coef_table.cluster_se,fmt='o',label='Estimate, approx. 95% CI')
plt.scatter(coef_table.mock_true,coef_table.label,marker='x',label='Mock truth'); plt.axvline(0,color='gray',lw=1); plt.legend(); plt.title('Panel coefficients (different input units)'); plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 09 | Forecast engine and recursive T+2
# MAGIC The following functions are the V2.1 engine. T+1 substitutes the planned rate; T+2 updates CA average balance and previous movement using T+1 predictions, holds FD, repayment, transaction count, peer rates and offered rate fixed, and predicts again. Floor negative predicted balances at RM0. Both horizons use the same initial scoring cohort. Interest cost is estimated using predicted monthly average balance × annual rate / 12.

# COMMAND ----------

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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10 | Performance evaluation and model comparison
# MAGIC Compare fixed effects with the last-balance baseline and a pooled regression challenger (same features, no CIF intercepts). Frozen-rate forecasts match the app's default assumptions. Known historical future offers are a conditional backtest and must not be interpreted as a deployable forecast unless offers are genuinely known ahead of time. No model is selected on OOT. Evaluate per customer and aggregated portfolio by month; positive bias means overprediction.

# COMMAND ----------

pooled_X = np.column_stack([np.ones(len(X)),X.to_numpy()])
pooled_beta = np.linalg.lstsq(pooled_X,y.to_numpy(),rcond=None)[0]
pooled_model = dict(model,coefficients=dict(zip(FEATURES,pooled_beta[1:])))

def conditional_forecast(sub, h, fitted):
    first,_,_ = step(sub,sub.future_rate,fitted)
    if h==1:
        return first.ca_avg_balance
    second,_,_ = step(first,sub.future_rate2,fitted)
    return second.ca_avg_balance

predictions = []
for split,origins in [('TEST',TEST_ORIGINS),('OOT',OOT_ORIGINS)]:
    for h in [1,2]:
        target = 'future_balance' if h==1 else 'future_balance2'
        sub = d[d.snapshot_month.isin(origins)&d[target].notna()&d.previous_growth_pct.notna()].copy()
        pooled_sub = sub.assign(customer_effect=pooled_beta[0])
        candidates = [('Last balance','Frozen current rate',sub.ca_avg_balance),('Panel FE','Frozen current rate',forecast(sub,0,model)[f't{h}']),('Panel FE','Known future offer (conditional)',conditional_forecast(sub,h,model)),('Pooled','Frozen current rate',forecast(pooled_sub,0,pooled_model)[f't{h}']),('Pooled','Known future offer (conditional)',conditional_forecast(pooled_sub,h,pooled_model))]
        for estimator,policy,pred in candidates:
            p = sub[KEY+['sbu','sector','ca_avg_balance']].copy()
            p['actual'] = sub[target]
            p['prediction'] = pred
            p['split'] = split
            p['horizon'] = h
            p['model'] = estimator
            p['policy'] = policy
            predictions.append(p)
backtest = pd.concat(predictions,ignore_index=True)
backtest['error'] = backtest.prediction-backtest.actual
backtest['absolute_error'] = backtest.error.abs()
backtest['direction_correct'] = np.sign(backtest.prediction-backtest.ca_avg_balance)==np.sign(backtest.actual-backtest.ca_avg_balance)

def evaluate(frame):
    total = frame.groupby('snapshot_month')[['error','actual']].sum()
    return {'rows':len(frame),'mae_myr':frame.absolute_error.mean(),'rmse_myr':np.sqrt(np.mean(frame.error**2)),'wape_pct':100*frame.absolute_error.sum()/frame.actual.sum(),'bias_pct':100*frame.error.sum()/frame.actual.sum(),'portfolio_monthly_abs_error_pct':(100*total.error.abs()/total.actual).mean(),'direction_accuracy_pct':100*frame.direction_correct.mean()}
metric_keys = ['split','horizon','model','policy']
metrics_full = pd.DataFrame([dict(zip(metric_keys,k),**evaluate(v)) for k,v in backtest.groupby(metric_keys)])
display(metrics_full.sort_values(metric_keys))
# Preserve V2.1 export schema for the app's model metrics.
metrics = metrics_full[metrics_full.model.eq('Panel FE')].copy()
naive = metrics_full[metrics_full.model.eq('Last balance')][['split','horizon','mae_myr']].rename(columns={'mae_myr':'naive_mae_myr'})
metrics = metrics.merge(naive,on=['split','horizon'],validate='many_to_one')
metrics['origins'] = metrics.apply(lambda r: ','.join(sorted(backtest[(backtest.split==r['split'])&(backtest.horizon==r['horizon'])].snapshot_month.unique())),axis=1)
display(metrics[['split','horizon','policy','rows','mae_myr','naive_mae_myr','bias_pct','portfolio_monthly_abs_error_pct']])

# COMMAND ----------

# Strict outcome-disjoint view: TEST T+1 May–June origins -> June–July outcomes;
# OOT starts at August outcomes. TEST T+2 restrict to May origin -> July outcome.
strict = backtest[~((backtest.split=='TEST')&(backtest.horizon==2)&(backtest.snapshot_month=='2026-06'))]
strict = strict[~((strict.split=='OOT')&(strict.horizon==1)&(strict.snapshot_month<'2026-07'))]
strict_metrics = pd.DataFrame([dict(zip(metric_keys,k),**evaluate(v)) for k,v in strict.groupby(metric_keys)])
display(strict_metrics.sort_values(metric_keys))
# Holdout comparison chart, like-for-like frozen-rate policy.
plot_metrics = metrics_full[metrics_full.policy.eq('Frozen current rate')].copy()
plot_metrics['period'] = plot_metrics.split+' T+'+plot_metrics.horizon.astype(str)
plot_metrics.pivot(index='period',columns='model',values='mae_myr').plot.bar(title='Frozen-rate forecast MAE (RM)',rot=0)
plt.ylabel('MAE (RM)'); plt.tight_layout(); plt.show()
sub = backtest[(backtest['model']=='Panel FE')&(backtest.policy=='Frozen current rate')&(backtest.horizon==1)]
monthly_bt = sub.groupby(['snapshot_month'])[['actual','prediction']].sum()/1e6
monthly_bt.plot(marker='o',title='T+1 portfolio actual vs frozen-rate forecast (RM million)'); plt.ylabel('RM million'); plt.tight_layout(); plt.show()
sub.sample(min(4000,len(sub)),random_state=SEED).plot.scatter(x='actual',y='prediction',alpha=.2,s=9,title='Holdout T+1 customer predicted vs actual (RM)')
lim = max(sub.actual.max(),sub.prediction.max()); plt.plot([0,lim],[0,lim],'k--',lw=1); plt.tight_layout(); plt.show()
segment_metrics = pd.DataFrame([dict(sbu=k[0],sector=k[1],**evaluate(v)) for k,v in sub.groupby(['sbu','sector'])])
display(segment_metrics.sort_values('mae_myr',ascending=False))
sub.error.plot.hist(bins=60,title='T+1 customer residual distribution (prediction − actual)'); plt.xlabel('RM'); plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11 | Score October and simulate interest rate changes
# MAGIC Choose SBU, sector and a current-rate band. The baseline freezes rates at October levels; the scenario applies a sustained rate adjustment. T+2 additional balance is the December scenario-minus-baseline gap, not a sum of November and December lifts. Changes in monthly averages are not transaction-level inflow/outflow.

# COMMAND ----------

scoring = d[d.snapshot_month.eq(SCORING_MONTH)].copy()
assert scoring.target.isna().all() and scoring.target_t2.isna().all()
assert scoring.previous_growth_pct.notna().all()
print('Scoring CIFs:',len(scoring),' | Unknown CIF fallback:',int((~scoring.cif_key.isin(customer_effects.index)).sum()))
SBU = 'All'
SECTOR = 'All'
RATE_BAND = (0.0, 3.0)
def select_cohort(sbu='All',sector='All',rate_band=(0,3)):
    mask = scoring.ca_rate_pct.between(*rate_band)
    if sbu!='All': mask &= scoring.sbu.eq(sbu)
    if sector!='All': mask &= scoring.sector.eq(sector)
    return scoring.loc[mask].copy()
cohort = select_cohort(SBU,SECTOR,RATE_BAND)
assert not cohort.empty
result = compare(cohort,RATE_CHANGE_PP,model)
summary = pd.DataFrame([{'horizon':f'T+{h}','current_balance':result.ca_avg_balance.sum(),'baseline':result[f'baseline_t{h}'].sum(),'scenario':result[f'scenario_t{h}'].sum(),'additional_balance':result[f'lift_t{h}'].sum(),'baseline_net_move':result[f'baseline_move_t{h}'].sum(),'scenario_net_move':result[f'scenario_move_t{h}'].sum(),'positive_customer_movement':result[f'scenario_move_t{h}'].clip(lower=0).sum(),'negative_customer_movement':-result[f'scenario_move_t{h}'].clip(upper=0).sum(),'incremental_monthly_cost':result[f'cost_t{h}'].sum()} for h in [1,2]])
display(summary)
print('Two-month incremental interest cost:',round(result.cost_t1.sum()+result.cost_t2.sum(),2))
print('Customers floored in either forecast:',int(result.clipped.sum()))
print('Customers with scenario rate outside historical train min/max:',int((~result.scenario_rate_pct.between(model['training_rate_min'],model['training_rate_max'])).sum()))
assert np.allclose(result.lift_t1,result.scenario_move_t1-result.baseline_move_t1)
assert np.allclose(compare(cohort,0,model)[['lift_t1','lift_t2']],0)
summary.set_index('horizon')[['baseline','scenario']].div(1e6).plot.bar(rot=0,title='Current vs simulated rate forecast (RM million)'); plt.tight_layout(); plt.show()
sector_impact = result.groupby('sector')[['lift_t1','lift_t2']].sum().sort_values('lift_t2')
sector_impact.div(1e6).plot.barh(title='Additional average balance by sector (RM million)'); plt.tight_layout(); plt.show()
display(result[['cif_key','sbu','sector','ca_avg_balance','fd_avg_balance','monthly_loan_repayment','ca_rate_pct','scenario_rate_pct','baseline_move_t1','scenario_move_t1','lift_t1','baseline_move_t2','scenario_move_t2','lift_t2']].sort_values('lift_t2',ascending=False).head(15))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12 | Market competitiveness
# MAGIC Compare the selected cohort's CA rate (balance-weighted) to synthetic Maybank, RHB and Public Bank rates. The peer rates are weighted using the selected cohort's SBU mix. OPR is not a fitted predictor; no OPR sensitivity is inferred.

# COMMAND ----------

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

# COMMAND ----------

market_view = market_snapshot(cohort,peer[peer.snapshot_month.eq(SCORING_MONTH)],RATE_CHANGE_PP).sort_values('rate_pct')
display(market_view)
print('Mock OPR (% p.a.):',peer.loc[peer.snapshot_month.eq(SCORING_MONTH),'opr_pct'].iloc[0])
market_view.set_index('label').rate_pct.plot.barh(title='Current and simulated rate vs mock peers (% p.a.)'); plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13 | Explainability: marginal effects and exact contributions
# MAGIC A regression coefficient is the predicted normalized growth response per unit of its feature. Coefficients have different units; compare monetary contributions or realistic feature perturbations instead of comparing raw coefficient magnitudes. A customer's fixed effect represents stable historical differences, not an actionable driver. T+1 contributions relative to training feature means reconcile exactly to the simulated movement including the nonnegative balance adjustment. EB and CB share group-specific slopes, not individually fitted rate elasticities.

# COMMAND ----------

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


def portfolio_drivers(df, delta, model):
    """Exact T+1 movement decomposition, relative to training feature means."""
    x = features(df, df.ca_rate_pct + delta)
    beta = pd.Series(model['coefficients'])
    ref = pd.Series(model['feature_means'])
    exposure = df.ca_avg_balance.clip(lower=FLOOR)/100
    c = (x-ref).mul(beta).mul(exposure, axis=0).sum()
    price = c.pop('rate_advantage_pp') + c.pop('eb_rate_advantage_pp')
    result = {'Customer reference': float(((df.customer_effect+ref.dot(beta))*exposure).sum()), 'CA rate vs peer':float(price)}
    result.update({LABELS[k]:float(c[k]) for k in c.index})
    actual = float((forecast(df,delta,model).t1-df.ca_avg_balance).sum())
    adjustment = actual-sum(result.values())
    if abs(adjustment)>1e-6:
        result['Nonnegative balance adjustment'] = adjustment
    return result

# COMMAND ----------

exposure = 500000
marginal = pd.DataFrame({'sbu':['CB','EB'],'rate_slope':[coefficients.rate_advantage_pp,coefficients.rate_advantage_pp+coefficients.eb_rate_advantage_pp]})
marginal['impact_RM_for_0.10pp'] = exposure*marginal.rate_slope*.10/100
display(marginal)
portfolio_contrib = pd.Series(portfolio_drivers(cohort,RATE_CHANGE_PP,model)).sort_values()
assert np.isclose(portfolio_contrib.sum(),result.scenario_move_t1.sum(),atol=1e-5)
display(portfolio_contrib.to_frame('contribution_myr'))
(portfolio_contrib/1e6).plot.barh(title='T+1 portfolio movement contributions (RM million)',color=['#b6534f' if v<0 else '#087f75' for v in portfolio_contrib]); plt.axvline(0,color='gray'); plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 14 | Interactive effects explorer: portfolio PDP-style and customer ICE
# MAGIC Change one input relative to the active scenario, recompute both horizons, and hold other assumptions fixed. The portfolio curve sums individual changes (a monetary PDP-style sensitivity curve, not classical unweighted PDP). The customer curve is an ICE-style conditional sensitivity. Rate changes use pp; repayments, FD and activity changes use relative %. Changing FD or repayments also changes derived ratios; T+2 recomputes dynamic features. Unsupported negative rates are rejected; outside historical own-rate range is flagged. These curves are predictive associations, not causal estimates.

# COMMAND ----------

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
    rows=[]
    for index in range(-4,5):
        value=lever_value(key,index)
        d, rate=altered(df,delta,key,value)
        if d is None:
            rows.append((index,value,np.nan,np.nan,True,False))
            continue
        f=forecast(d,rate,model)
        outside = bool((~f.rate.between(model['training_rate_min'],model['training_rate_max'])).any())
        rows.append((index,value,float((f.t1-base.t1).sum()),float((f.t2-base.t2).sum()),False,outside))
    return pd.DataFrame(rows,columns=['index','value','t1','t2','invalid','rate_outside'])

# COMMAND ----------

def plot_effects(frame,delta,driver):
    curve = effect_curve(frame,delta,driver,model)
    unit = LEVERS[driver][2]
    ax = curve.set_index('value')[['t1','t2']].plot(marker='o',title=LEVERS[driver][0]+' sensitivity: balance impact vs active scenario')
    ax.set_xlabel('Adjustment ('+unit+')'); ax.set_ylabel('Additional balance (RM)'); ax.axhline(0,color='gray'); plt.tight_layout(); plt.show()
    display(curve)
    return curve
portfolio_curve = plot_effects(cohort,RATE_CHANGE_PP,'repayment')
assert np.allclose(portfolio_curve.loc[portfolio_curve.value.eq(0),['t1','t2']],0)
# Run this on any chosen customer; default is the largest T+2 lift.
CIF = result.sort_values('lift_t2',ascending=False).cif_key.iloc[0]
selected = cohort[cohort.cif_key.eq(CIF)]
display(selected[['cif_key','sbu','sector','ca_avg_balance','fd_avg_balance','monthly_loan_repayment','loan_types','ca_rate_pct']])
display(ca[ca.cif_key.eq(CIF)&ca.snapshot_month.eq(SCORING_MONTH)].drop(columns=['weighted_interest']))
display(fd[fd.cif_key.eq(CIF)&fd.snapshot_month.eq(SCORING_MONTH)])
display(loan[loan.cif_key.eq(CIF)&loan.snapshot_month.eq(SCORING_MONTH)])
customer_contrib = pd.Series(explain_t1(selected,RATE_CHANGE_PP,model)).sort_values()
assert np.isclose(customer_contrib.sum(),compare(selected,RATE_CHANGE_PP,model).scenario_move_t1.iloc[0],atol=1e-5)
customer_contrib.plot.barh(title=CIF+' T+1 driver contributions (RM)',color=['#b6534f' if v<0 else '#087f75' for v in customer_contrib]); plt.axvline(0,color='gray'); plt.tight_layout(); plt.show()
customer_curve = plot_effects(selected,RATE_CHANGE_PP,'own_rate')

# COMMAND ----------

# Optional interactive Jupyter controls. If widgets are unavailable, the preceding cells still run.
try:
    import ipywidgets as widgets
except ImportError:
    widgets = None
if widgets is not None:
    sbu_control = widgets.Dropdown(options=['All']+sorted(scoring.sbu.unique()),description='SBU')
    sector_control = widgets.Dropdown(options=['All']+sorted(scoring.sector.unique()),description='Sector')
    band_control = widgets.FloatRangeSlider(value=[0,3],min=0,max=3,step=.05,description='Rate band')
    rate_control = widgets.FloatSlider(value=.10,min=-.20,max=.50,step=.05,description='Rate pp',continuous_update=False)
    driver_control = widgets.Dropdown(options=[(v[0],k) for k,v in LEVERS.items()],description='Driver')
    cif_control = widgets.Text(value='',placeholder='Blank = portfolio',description='CIF')
    @widgets.interact_manual(sbu=sbu_control,sector=sector_control,band=band_control,delta=rate_control,driver=driver_control,cif=cif_control)
    def explore(sbu,sector,band,delta,driver,cif):
        frame = select_cohort(sbu,sector,band)
        if cif.strip(): frame = frame[frame.cif_key.eq(cif.strip())]
        if frame.empty:
            print('No matching customers.'); return
        if (frame.ca_rate_pct+delta<0).any():
            print('Negative rates not allowed.'); return
        comp = compare(frame,delta,model)
        display(pd.DataFrame({'baseline':[comp.baseline_t1.sum(),comp.baseline_t2.sum()],'scenario':[comp.scenario_t1.sum(),comp.scenario_t2.sum()],'additional_balance':[comp.lift_t1.sum(),comp.lift_t2.sum()]},index=['T+1','T+2']))
        plot_effects(frame,delta,driver)
else:
    print('Optional ipywidgets not installed. Set parameters in Step 11 or 14 and rerun.')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 15 | Optional export and review conclusion
# MAGIC The notebook can write the exact V2.1 app data filenames to `OUTPUT_DIR/demo_data` and the rebuilt panel, raw source tables, coefficients and expanded backtests to `OUTPUT_DIR`. Export is disabled by default to prevent unexpected writes. On Databricks, use a permitted Unity Catalog Volume for full data and only deploy compact mock scoring files to Apps. Real customer records require governed runtime access rather than app bundling.
# MAGIC
# MAGIC Review frozen-rate MAE against last balance first; conditional offer performance is not evidence of unconditional forecast superiority. If the baseline wins, do not present the model as a better predictive forecast. For production, validate data definitions, rate assignment timing, time-varying confounding, dynamic panel bias, regime shifts, treatment support, model calibration and preferably randomized or quasi-experimental rate effects. The mock model is not approved for pricing decisions.

# COMMAND ----------

if EXPORT_APP_FILES:
    publish = OUTPUT_DIR/'demo_data'
    raw_dir = OUTPUT_DIR/'raw'
    publish.mkdir(parents=True,exist_ok=True)
    raw_dir.mkdir(parents=True,exist_ok=True)
    panel_cols = ['snapshot_month','cif_key','sbu','sector','ca_avg_balance','ca_rate_pct','peer_rate_pct','fd_avg_balance','monthly_loan_repayment','loan_outstanding','txn_count','previous_growth_pct','ca_accounts','fd_accounts','loan_accounts']
    score_export = scoring[panel_cols+['customer_effect','customer_name']]
    history_export = d[d.snapshot_month.ge('2025-11')][['snapshot_month','cif_key','ca_avg_balance','fd_avg_balance','monthly_loan_repayment','ca_rate_pct']]
    model['row_counts'] = {'customers':len(customer),'customer_monthly':len(panel),'ca_monthly':len(ca),'fd_monthly':len(fd),'loan_monthly':len(loan),'competitor_monthly':len(peer)}
    tables = {'scoring':score_export,'history':history_export,'ca_accounts':ca[ca.snapshot_month.eq(SCORING_MONTH)].drop(columns=['weighted_interest']),'fd_accounts':fd[fd.snapshot_month.eq(SCORING_MONTH)],'loans':loan[loan.snapshot_month.eq(SCORING_MONTH)],'competitor':peer[peer.snapshot_month.eq(SCORING_MONTH)],'market_history':peer,'metrics':metrics[['split','horizon','policy','rows','origins','mae_myr','naive_mae_myr','bias_pct','portfolio_monthly_abs_error_pct']]}
    for name,frame in tables.items():
        frame.to_csv(publish/(name+'.csv.gz'),index=False,compression='gzip',float_format='%.6f')
    (publish/'model.json').write_text(json.dumps(model,indent=2))
    for name,frame in {'customer_master':customer,'customer_monthly':d[panel_cols],'ca_monthly':ca.drop(columns=['weighted_interest']),'fd_monthly':fd,'loan_monthly':loan,'competitor_monthly':peer}.items():
        frame.to_csv(raw_dir/(name+'.csv.gz'),index=False,compression='gzip',float_format='%.6f')
    coef_table.to_csv(OUTPUT_DIR/'coefficients.csv',index=False)
    metrics_full.to_csv(OUTPUT_DIR/'backtest_metrics.csv',index=False)
    strict_metrics.to_csv(OUTPUT_DIR/'strict_backtest_metrics.csv',index=False)
    print('Exported to',OUTPUT_DIR.resolve())
else:
    print('Export disabled; set EXPORT_APP_FILES=True to publish files.')