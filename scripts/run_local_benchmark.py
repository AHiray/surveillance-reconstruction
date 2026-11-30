"""Fresh original-benchmark workflow; live data can differ from archived evidence.

This does not recreate the historical adaptive research sequence or its locks.
Downloads occur only with --download. Run in a new checkout/output workspace.
"""
from pathlib import Path
import argparse,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--download',action='store_true',help='Acquire public data and pinned model')
p.add_argument('--smoke',action='store_true',help='One site/phase per source and zero lag')
a=p.parse_args()
def run(name,*args):
 subprocess.run([sys.executable,str(ROOT/'scripts'/name),*map(str,args)],cwd=ROOT,check=True)
if a.download:
 for name in ['acquire_cdc.py','acquire_stanford.py','acquire_swiss.py','acquire_model.py']:run(name)
required=['data/raw/swiss/dPCR_time_series_until_2025-05-31.csv','data/processed/cdc_observations.csv','data/processed/stanford_observations.csv','models/chronos-bolt-small/model.safetensors']
missing=[s for s in required if not (ROOT/s).exists()]
if missing:p.error('Missing local inputs: '+', '.join(missing)+'. Use --download or restore matching snapshots.')
run('prepare_swiss.py')
for dataset in ['cdc','stanford']:
 for lag in ([0] if a.smoke else [0,2,7]):
  extra=['--site-limit','1','--seed-limit','1'] if a.smoke else []
  run('run_forecasts.py','--dataset',dataset,'--lag',lag,*extra)
run('evaluate.py')
run('run_proposal.py',*(['--smoke'] if a.smoke else []))
print('Fresh benchmark complete. Outputs: results/proposal_'+('smoke' if a.smoke else 'run'))
