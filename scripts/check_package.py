from pathlib import Path
import json
import pandas as pd
root=Path(__file__).resolve().parents[1]; app=root/'app'; data=app/'demo_data'
for filename in ['app.py','engine.py','insights.py','app.yaml','requirements.txt','assets/style.css','demo_data/model.json']:
    assert (app/filename).is_file(),filename
for filename in ['scoring','history','ca_accounts','fd_accounts','loans','competitor','market_history','metrics']:
    p=data/(filename+'.csv.gz'); assert p.is_file(),filename
    print(f'{filename}: {len(pd.read_csv(p)):,} rows')
for p in app.rglob('*'):
    if p.is_file(): assert p.stat().st_size < 10_000_000, f'{p}: exceeds app limit'
m=json.loads((data/'model.json').read_text()); print('Model:',m['model_version']); print('Package checks passed.')
