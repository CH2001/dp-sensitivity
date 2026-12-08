# Databricks notebook source
# MAGIC %md
# MAGIC # Generate synthetic data, train and publish v2
# MAGIC Use a Python 3.11-compatible Databricks Runtime. Attach compute with permission to read Workspace Files and write to your chosen Unity Catalog volume. Run on the driver. The bundled demo already contains trained outputs; this notebook is for rebuilding them.

# COMMAND ----------
# MAGIC %pip install "numpy>=1.24,<3" "pandas>=2.0,<3"

# COMMAND ----------
from pathlib import Path
import sys

# Set both paths to your actual environment.
dbutils.widgets.text('project_root','/Workspace/Users/your_email/databricks_deposit_portfolio_v2')
dbutils.widgets.text('output_volume','/Volumes/main/default/my_volume/deposit_v2')
dbutils.widgets.text('customers','6000')
ROOT=Path(dbutils.widgets.get('project_root'))
OUTPUT=Path(dbutils.widgets.get('output_volume'))
assert ROOT.joinpath('scripts','build_demo.py').exists(), 'Set project_root to the extracted project directory'
sys.path.insert(0,str(ROOT/'scripts'))
from build_demo import main
main(int(dbutils.widgets.get('customers')),42,OUTPUT/'raw',OUTPUT/'demo_data')

# COMMAND ----------
import pandas as pd
from IPython.display import display
display(pd.read_csv(OUTPUT/'demo_data'/'metrics.csv.gz'))

# COMMAND ----------
# MAGIC %md
# MAGIC To refresh the app, copy the eight compressed demo tables and model.json from the output volume into the Workspace project's app/demo_data folder using an authorized driver or CLI, then redeploy the app. Do not deploy raw history files. For production, implement governed Unity Catalog data access rather than bundling customer data.
