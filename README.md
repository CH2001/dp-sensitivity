# Deposit portfolio simulator v2.1

A self-contained **synthetic** demo for commercial banking. It replaces the account-level month-end target with customer-level monthly CA average-balance movement. The included data and trained model are ready to use; no generation or retraining is required to launch the app.

## Windows CMD quick start

Extract the entire archive and open CMD in the `databricks_deposit_portfolio_v2` folder. Use Python 3.11 or 3.12.

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe scripts\check_package.py
.venv\Scripts\python.exe app\app.py
```

Open http://127.0.0.1:8050. No environment variables are necessary. `LOCAL_DATA_DIR` can optionally point to a directory containing the nine published demo artifacts, not the raw-data folder. If that directory has no `model.json`, the app falls back to bundled demo data. Stop with Ctrl+C.

## Regenerate / retrain locally

```cmd
.venv\Scripts\python.exe scripts\build_demo.py --customers 6000 --seed 42
```

This overwrites generated data and the published demo artifacts. Change `--customers` for a smaller or larger synthetic run. The notebook `notebooks/01_generate_train_publish.py` performs the same steps on Databricks compute. Raw history is under `data/`, while the app reads only `app/demo_data/`.

## Deploy to Databricks Apps

1. Extract the archive on your computer. Upload/sync **only the `app` directory** to a Databricks Workspace folder (e.g. via the Databricks CLI `databricks sync ./app /Workspace/Users/<your-email>/deposit-v2-app` from the project root after authenticating). Do not upload `.venv` or the full raw data into the deployment directory.
2. In Databricks, create a custom App. Deploy the uploaded Workspace folder as its source. `app.yaml` runs `python app.py`; the app binds to the Databricks-provided `DATABRICKS_APP_PORT` on `0.0.0.0`. The platform installs `requirements.txt`.
3. Open the app URL. No SQL warehouse or external network service is needed for this bundled synthetic demo. The app includes a `/health` endpoint.
4. To retrain in Databricks, upload the project source and import the notebook, set the project-root and volume widgets, and run it on compute with appropriate access. Copy the newly published demo files into the app's workspace source folder and redeploy. Keep the raw data in the Unity Catalog volume. For real banking data, replace bundled data with governed Delta/SQL access, authorization, audit, model registry, and operational controls before release.

Databricks references: [App execution](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/app-runtime), [Environment](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/system-env), [Development](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/app-development). App files are kept below the documented 10 MB per-file limit.

## Structure

```
app/                      Dash code, CSS, app.yaml, requirements, scoring artifacts
scripts/build_demo.py     Generate mock data, fit customer FE, validate and publish
scripts/check_package.py  Check deployable artifact presence and sizes
notebooks/                Databricks retraining entry point
 data/                    Six compressed CSV source tables; synthetic only
 tests/                   Model, reconciliation and conditional Dash smoke tests
 docs/                    Revised design and validation notes
```

Read `docs/DESIGN_AND_VALIDATION.md` for data definitions, modelling assumptions and actual backtest results. All rate adjustments are percentage points: +0.10% turns 1.20% into 1.30%. No real customer information or competitor quotations are included.

**Validation boundary:** Model training and numeric tests have been run. Dash is not installed in the build environment and package downloads were blocked, so actual HTTP/browser smoke testing and Databricks deployment remain unverified. Run the included tests after installing dependencies. A synthetic demo is not a production-approved pricing model.

## V2.1 portfolio enhancements

The portfolio tab now includes a CA market comparison and market trend with Maybank, RHB and Public Bank **fictional demo rates** and a synthetic OPR series. These are not official quotations or BNM historical observations. Bank labels replace the original Mock Bank A/B/C without changing the peer-average inputs, fitted coefficients, or forecasts. OPR is displayed as context only and is not a fitted driver. The peer rates use the selected cohort's CA-balance SBU weights; the historical chart holds those weights fixed.

The portfolio driver chart decomposes T+1 forecast movement exactly (including the customer reference and nonnegative-balance adjustment). The effect explorer varies one selected lever relative to the active simulation and reports the T+1/T+2 difference. It is separate from the main scenario, does not update the global controls, and shows associations, not causal intervention effects. Relative loan/FD/activity changes leave zero balances unchanged. The rate perturbations are percentage points.

For an existing V2 deployment, merge the supplied app folder (including all demo_data files), then redeploy. If LOCAL_DATA_DIR points outside the app directory, copy the updated competitor.csv.gz and new market_history.csv.gz there as well.
