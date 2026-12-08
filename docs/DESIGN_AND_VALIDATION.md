# V2 design, functional specification and validation

## 1. Decision and scope

Model at CIF level to capture the customer's combined banking relationship, not independently at CA account level. Account-level CA, FD, and loan information is shown as context; the application deliberately does not assign the CIF forecast to individual accounts. The portfolio is the sum of distinct CIF forecasts. This avoids double counting loan repayment or FD balance across multiple CA accounts. The simulation reprices all CA accounts in the selected CIF cohort by the same percentage-point change. FD balances are context only. Rates and all businesses are fictional.

## 2. Data contract

Monthly records from January 2024 to October 2026 (34 consecutive months). Every synthetic CIF is present for all months; new/closed accounts are not simulated. All money is MYR. All rates are annual percentages, not fractions. Average balance is defined for future production data as sum of daily closing balances divided by the number of calendar days in that month. The generator directly simulates monthly average balances, not daily ledgers or EOP balances. For a customer the monthly average balances of all in-scope CA accounts add up to its CA average balance. A new account with partial-month history needs a common calendar-day denominator before aggregation.

| File (CSV gzip) | Grain / key | Main fields |
|---|---|---|
| customer_master | cif_key | customer_name, sbu (EB/CB), sector |
| customer_monthly | snapshot_month, cif_key | ca_avg_balance, ca_rate_pct (weighted), peer_rate_pct, fd_avg_balance, monthly_loan_repayment, loan_outstanding, txn_count, previous_growth_pct, account counts, SBU/sector |
| ca_monthly | snapshot_month, account_id | cif_key, product, avg_balance, rate_pct |
| fd_monthly | snapshot_month, account_id | cif_key, avg_balance, rate_pct, tenor_months |
| loan_monthly | snapshot_month, loan_id | cif_key, loan_type, monthly_repayment (principal plus interest actually paid), outstanding_balance, rate_pct |
| competitor_monthly | snapshot_month, sbu, competitor | mock CA and FD annual rate |

Loan types: term loan, hire purchase, trade financing, property financing and working capital loan. Each simulated facility uses amortizing repayment for illustration (not a faithful contractual model for every product); some months include partial or extra payments. Loan type is a drill-down field. The total repayment burden, not loan type itself, enters the fixed-effects model. If loan type response is required, add time-varying repayments by facility type and validate separately. No-loan and no-FD cases have known zero values in the synthetic panel. In production, distinguish missing information from actual zero.

## 3. Model

One within-CIF ordinary least squares fixed-effects regression, estimated on the normalized next-month change:

`target_growth = 100 * (CA_avg_balance[t+1] - CA_avg_balance[t]) / max(CA_avg_balance[t], 10000)`

`predicted_growth = customer_effect + sum(beta_j * feature_j)`

`predicted_balance = max(0, current_balance + max(current_balance, 10000) * predicted_growth / 100)`

The RM10,000 floor stabilizes low-balance percentage calculations; it is not an account eligibility rule. It implies that some low-balance predictions may be floored at zero. Customer effects are fit only from training observations. The full demo has no unseen customers. A stored global mean effect exists as a provisional fallback for future CIFs but no new-CIF validation is performed. No log transforms or YYYYMM effects. No causal claim.

| Feature | Definition | Scenario handling |
|---|---|---|
| CA rate advantage | Offered next-month CA rate minus current peer benchmark (pp) | Add selected rate change |
| EB rate advantage | Same advantage multiplied by EB indicator | Allows EB vs CB sensitivity |
| Previous movement | Latest normalized CA change (%) | Recompute for T+2 |
| Loan repayment burden | 100 × latest repayment / max(CA average, RM10k) | Hold absolute repayment, recompute burden |
| FD share | 100 × FD average / total deposit average | Hold FD amount, recompute share |
| Activity | Latest monthly transaction count / 100 | Hold count fixed |

The generator independently assigns customer rates at the start of each month, with an embedded EB sensitivity interaction. Historical model fitting uses the known effective offer for the outcome month, not its outcome balance or future transactions. Future peer rates are not used; latest peer benchmark is held flat. T+2 rolls forward the T+1 predicted balance and growth, uses the same adjusted CA rate, and recomputes loan and FD ratios. For live data, use effective rate offers, not retrospectively inferred or post-outcome realized rates.

Current vs simulated rates: baseline holds the latest CA rate for both future months; scenario applies a uniform delta for both. T+1 and T+2 movement are cumulative from the October scoring average (not separate monthly cash flow). Incremental balance compares the two forecasts at each horizon. Positive and negative customer-level net movements are not actual gross inflows/outflows. Interest uses forecast monthly average × annual rate / 1200, an approximation of accrual; cumulative additional cost sums both months. Fixed CA account weights and rate offsets are used to construct the synthetic customer rate, not as a separate account forecast. Negative rates are rejected; out-of-training-range offers are warned, not blocked, for demonstration.

## 4. Dashboard specification

Global controls: SBU dropdown, sector dropdown, current CIF weighted rate range slider; rate-adjustment slider from -0.20 to +0.50 percentage points. All results share the fixed filtered cohort (selection is based on current rate, not simulated rate). Customer table supports native filter, sort and single-row selection. Table filtering is local to that view, not a portfolio filter. Scenario changes reset selection to the highest T+2 retained CIF.

**Tab 1 Portfolio overview:** four KPIs, forecast line chart, positive/negative movement comparison, sorted horizontal sector impact, and portfolio sensitivity curve. No separate model diagnostics tab. Metrics are in the published validation artifact. No portfolio chart is computed from an arbitrary page of the customer table.

**Tab 2 Customer & account:** sortable/filterable CIF table, customer-level summary, CA/FD history and CA forecast, signed driver contributions, individual conditional expectation (ICE) curve, monthly loan repayment chart, and current CA/FD/loan account tables. Click a customer row selection control to drill down. A zero-loan or zero-FD customer has an explicit empty state. Only the customer's CA forecast is modelled.

**Explainability:** for T+1, the driver bridge is exact in MYR. Each feature contribution is `beta × (customer_feature - training_mean) × current_exposure / 100`. Two price terms combine into a single rate driver; the customer reference equals the fixed effect plus mean feature contributions. Any zero floor correction is shown separately. The bars sum to simulated T+1 net movement, not scenario uplift. The ICE curve shows how the same customer's forecast changes as only the offered rate changes, including the recursive T+2 effects. Portfolio sensitivity is the sum of those changes on a fixed cohort. ICE is not an independently fit customer-specific causal elasticity. No SHAP is needed for the linear T+1 model.

## 5. Validation and limitations

Train: outcome months March 2024–April 2026, 156,000 customer-month training records. Test: origins May–June 2026. OOT: origins July–September for T+1 and July–August for T+2. October 2026 is scoring only. No outcomes later than October are fabricated for validation. The conditional known-offer backtest uses actual future offers as retrospective planned policy inputs (not available by default for forecasting); the frozen-rate backtest uses only the latest observed rate. Both are reported against the unchanged balance benchmark. Synthetic rates intentionally vary substantially month to month, so frozen-rate forecasts may be weaker than the benchmark. Do not conflate rate-response recovery with forecasting performance.

The synthetic FE model does not establish causal effects on real data. Time-varying confounding, selection into pricing, rate variation, loan repayment scheduling, FD substitution, attrition, real transaction flows and customer mix all need separate checks. Synthetic driver coefficients for FD share and repayment can deviate from the generator. No clustered confidence intervals, real-data uncertainty or challenger approval are provided in this v2 prototype. Real implementation requires documented schema mapping, causal identification and performance gates before a pricing decision.

### Actual generated data counts

| Table | Rows |
|---|---:|
| customers | 6,000 |
| customer_monthly | 204,000 |
| ca_monthly | 286,042 |
| fd_monthly | 135,184 |
| loan_monthly | 165,036 |
| competitor_monthly | 204 |

### Fitted coefficients vs embedded synthetic coefficients

| Feature | Fitted | Embedded |
|---|---:|---:|
| rate_advantage_pp | 3.9774 | 4.0000 |
| eb_rate_advantage_pp | 1.7072 | 1.7000 |
| previous_growth_pct | 0.2162 | 0.2300 |
| loan_burden_pct | -0.1526 | -0.1700 |
| fd_share_pct | 0.0247 | 0.0120 |
| activity_100 | 0.1068 | 0.1200 |

### Backtest results

| Split | Horizon | Policy | MAE RM | Naive MAE RM | Portfolio monthly abs. error % |
|---|---|---|---:|---:|---:|
| TEST | T+1 | Frozen current rate | 3,320 | 3,185 | 0.118 |
| TEST | T+1 | Known future offer (conditional) | 1,509 | 3,185 | 0.021 |
| TEST | T+2 | Frozen current rate | 6,120 | 5,306 | 0.173 |
| TEST | T+2 | Known future offer (conditional) | 2,359 | 5,306 | 0.129 |
| OOT | T+1 | Frozen current rate | 3,254 | 3,101 | 0.096 |
| OOT | T+1 | Known future offer (conditional) | 1,515 | 3,101 | 0.043 |
| OOT | T+2 | Frozen current rate | 6,176 | 5,220 | 0.263 |
| OOT | T+2 | Known future offer (conditional) | 2,378 | 5,220 | 0.094 |

All-cohort +0.10pp example: CA average RM810,297,636; incremental T+1 RM3,788,976; incremental T+2 RM8,340,951; extra two-month interest RM145,259. These are calculated model outputs on synthetic data.

## V2.1 enhancement
Named competitor series are fictional relabelings of the original peer-rate series; a synthetic OPR series (3.00% before July 2025, 2.75% afterward) is display-only, not an official history. No coefficients were refitted because the feature inputs are unchanged. Portfolio driver decomposition sums exactly to T+1 movement. The independent one-driver effect explorer perturbs own rate, peer rate, loan repayment, FD balance, transaction activity or previous CA movement and compares with the active rate scenario. It holds other initial inputs fixed but allows the engine's recursive T+2 features to update. Values are sensitivity checks, not causal estimates.
