"""Isolated matched-information context sensitivity; never overwrite historical runs."""
from pathlib import Path
import json, sys, time, shutil
from datetime import datetime, timezone
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_ideation as ex
import ideation_bank as bank
import run_ideation_confirmation as conf
from context_components import build_run
OUT=ROOT/'results/context_sensitivity'
CONTEXTS=(28,56,112,256)
METHODS=('fgr4','equal4','chronos_missing','kalman','persistence','static_diverse','shrunk_unique','bias_diverse','utility_diverse')

def write_json(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');temp.replace(path)

def protected():
 paths=[]
 for directory in ('src','configs','data/processed','data/ideation_confirmation','results/cache','results/proposal_run/cache','results/ideation/confirmation','results/ideation/refit'):
  paths.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in str(p))
 paths.extend(ROOT/'scripts'/n for n in ('ideation_bank.py','run_ideation.py','run_ideation_confirmation.py'))
 return {str(p.relative_to(ROOT)):ex.fc.digest(p) for p in paths}

def sources():
 for dataset in ('cdc','stanford','swiss'):
  for run in bank._source_runs(dataset,0):
   yield 'original',run
 lock=ROOT/'results/ideation/method_lock.json';selection=ROOT/'results/ideation/refit/selection.json'
 signature,frame=conf.verify_inputs(lock,ex.fc.digest(lock),selection,ex.fc.digest(selection))
 manifest=json.loads((conf.OUT/'forecast_manifest.json').read_text())
 assert manifest['status']=='complete' and manifest['signature']==signature
 groups={s:g for s,g in frame.groupby('stream_id')}
 validation,test,_=ex.fc.dataset_dates('cdc')
 for entry in manifest['runs']:
  if entry['status']!='generated':continue
  group=groups[entry['meta']['stream_id']];cache=conf.load_raw(entry,signature,group)
  days=group.day.to_numpy(int);values=group.y.to_numpy(float);exact=group.label_exact.to_numpy(bool)
  train=cache['mask']&exact&(days<validation)
  scale=max(float(np.median(np.abs(np.diff(values[train])))),.1) if train.sum()>1 else 1.
  yield 'oregon',dict(meta=entry['meta'],group=group,days=days,values=values,exact=exact,mask=cache['mask'],cache=cache,scale=scale,role='confirmation',validation_start=validation,test_start=test)

class LazyModel:
 def __init__(self):self.model=None
 def predict(self,contexts):
  if self.model is None:self.model=ex.fc.ChronosForecaster()
  return self.model.predict(contexts)

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'manifest.json').exists():raise FileExistsError('Completed sensitivity exists; preserve it')
 if shutil.disk_usage(ROOT).free<500*1024**2:raise RuntimeError('Need500MiB free')
 before=protected()
 spec=dict(context_days=list(CONTEXTS),short_window_reason='Four-week wastewater feature precedent; adapted sequence length, not claimed optimal',horizon=14,lag=0,methods=list(METHODS),scenarios=['native','weekly','outage'],seeds='Native0; weekly/outage0,1,2',parameters='Frozen original refit parameters and thresholds; no new tuning',feedback_days=84,baseline_days=14,minimum_visible_samples=3,maximum_staleness_days=42,comparison='All methods receive same truncated history. Primary common-origin intersection across four lengths; secondary available-origin results and coverage.',status='Exploratory sensitivity on previously inspected data; not new confirmation',selection_sha256=ex.fc.digest(ROOT/'results/ideation/refit/selection.json'),code_sha256={n:ex.fc.digest(ROOT/'scripts'/n) for n in ('run_context_sensitivity.py','context_components.py')})
 protocol=OUT/'protocol.json'
 if protocol.exists():assert json.loads(protocol.read_text())==spec,'Resume signature changed'
 else:write_json(protocol,spec)
 write_json(OUT/'protected_inputs.json',before)
 selected=json.loads((ROOT/'results/ideation/refit/selection.json').read_text())
 model=LazyModel();frames=[];coverage=[];parity=[];start=time.perf_counter();runs=0
 for cohort,source in sources():
  meta=source['meta'];stem=f"{cohort}_{meta['dataset']}_{meta['stream_id']}_{meta['scenario']}_{meta['seed']}"
  for length in CONTEXTS:
   dest=OUT/'cache'/f'{stem}_{length}.npz';meta_path=dest.with_suffix('.json')
   sig=dict(protocol_sha256=ex.fc.digest(protocol),meta=meta,cohort=cohort,context_days=length)
   if dest.exists():
    saved=json.loads(meta_path.read_text());assert saved['signature']==sig and saved['sha256']==ex.fc.digest(dest)
    with np.load(dest,allow_pickle=False) as archive:arrays={k:archive[k] for k in archive.files}
    run=dict(source);run.pop('cache');run.update(arrays,names=list(bank.NAMES),horizon=14)
   else:
    built=build_run(source,length,model)
    run=built[0] if isinstance(built,tuple) else built
    arrays={k:run[k] for k in bank.ARRAY_KEYS}
    dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**arrays)
    write_json(meta_path,dict(signature=sig,sha256=ex.fc.digest(dest)))
   ntest=int((run['origins']>=run['test_start']).sum())
   coverage.append(dict(cohort=cohort,**meta,context_days=length,baseline_test_origins=int((source['cache']['origins']>=source['test_start']).sum()),eligible_test_origins=ntest))
   if length==256:
    expected=bank._build_arrays(source,14)
    for key in bank.ARRAY_KEYS:
     if not np.allclose(run[key],expected[key],rtol=1e-10,atol=1e-10,equal_nan=True):raise AssertionError(f'256 parity:{stem}:{key}')
    parity.append(dict(run=stem,arrays_checked=len(expected)))
   if len(run['origins']):
    for method in METHODS:
     setting=selected[f"{meta['dataset']}|{meta['scenario']}"][method]
     pred=ex.predict(run,method,setting['parameters'])
     frame=ex.score_run(run,pred,'refit')
     if frame.empty:continue
     frame=frame[frame.split=='test'].copy()
     frame['context_days']=length;frame['method']=method;frame['cohort']=cohort
     frame['alarm_threshold']=setting['calibration']['threshold']
     frames.append(frame)
  runs+=1
  pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
  print(f'{runs} runs complete: {stem}; elapsed {(time.perf_counter()-start)/60:.1f} min',flush=True)
 pd.concat(frames,ignore_index=True).to_csv(OUT/'origins.csv.gz',index=False)
 pd.DataFrame(parity).to_csv(OUT/'parity.csv',index=False)
 after=protected();assert before==after,'Historical input mutation'
 files={str(p.relative_to(OUT)):ex.fc.digest(p) for p in OUT.rglob('*') if p.is_file()}
 write_json(OUT/'manifest.json',dict(status='complete',completed=datetime.now(timezone.utc).isoformat(),runs=runs,scored_rows=sum(len(f) for f in frames),elapsed_seconds=time.perf_counter()-start,protected_inputs_unchanged=True,files=files))
 print('SENSITIVITY COMPLETE',flush=True)
if __name__=='__main__':main()
