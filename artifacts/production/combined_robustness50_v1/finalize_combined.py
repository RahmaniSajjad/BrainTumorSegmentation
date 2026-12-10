#!/usr/bin/env python3
"""Merge/audit complete external combined 50-case robustness artifacts."""
from __future__ import annotations
import argparse,json,os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from sam21 import metrics as M
from sam21.jitter import JITTER_LABELS

STATES=('state3','state4','state5'); METRICS=('dice','iou','sensitivity','precision','volume_rel_err','pred_volume_ml','gt_volume_ml','hd95','nsd','seconds')
def atomic(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False));os.replace(q,p)
def desc(rows,key):
 x=np.asarray([r[key] for r in rows if r.get(key) is not None and np.isfinite(float(r[key]))],float)
 return {'n':int(len(x)),'mean':float(x.mean()),'std':float(x.std(ddof=1)) if len(x)>1 else 0.0,'median':float(np.median(x)),'iqr':[float(np.percentile(x,25)),float(np.percentile(x,75))],'range':[float(x.min()),float(x.max())]} if len(x) else None
def merge(parts):
 out={}
 for p in parts:
  x=json.loads(p.read_text())
  if not isinstance(x,dict) or set(out)&set(x):raise SystemExit(f'invalid/overlap part {p}')
  out.update(x)
 return out
def wil(a,b):return M.paired_wilcoxon(a,b)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args();d=Path(a.root);m=ROOT/'runs/metrics';cases=json.loads((d/'chunks/subset.json').read_text())
 if len(cases)!=50 or len(set(cases))!=50:raise SystemExit('invalid locked subset')
 allout={'schema':1,'cases':cases,'states':{}}
 for state in STATES:
  jp=[m/f'robust50_jitter_{state}_part{i}.json' for i in range(4)];sp=[m/f'robust50_sensitivity_{state}_part{i}.json' for i in range(4)]
  if not all(p.is_file() for p in jp+sp):raise SystemExit(f'missing parts for {state}')
  j=merge(jp);s=merge(sp)
  if set(j)!=set(cases) or set(s)!=set(cases):raise SystemExit(f'coverage mismatch {state}')
  for c in cases:
   if len(j[c].get('shifts',[]))!=6 or [r.get('label') for r in j[c]['shifts']]!=list(JITTER_LABELS):raise SystemExit(f'jitter schema {state}:{c}')
   if len(s[c])!=10 or [r.get('point_index') for r in s[c]]!=list(range(10)):raise SystemExit(f'sensitivity schema {state}:{c}')
  atomic(m/f'robust50_jitter_{state}_all_records.json',j);atomic(m/f'robust50_sensitivity_{state}_all_records.json',s)
  central=[j[c]['central'] for c in cases]; shifts=[r for c in cases for r in j[c]['shifts']]; flat=[r for c in cases for r in s[c]];success=[r for r in flat if not r.get('failed')]
  pcase={c:{'mean_dice':float(np.mean([r['dice'] for r in s[c]])),'median_dice':float(np.median([r['dice'] for r in s[c]])),'std_dice':float(np.std([r['dice'] for r in s[c]],ddof=1)),'range_dice':[float(min(r['dice'] for r in s[c])),float(max(r['dice'] for r in s[c]))],'failure_rate':float(np.mean([r['failed'] for r in s[c]]))} for c in cases}
  summary={'schema':1,'state':state,'n_cases':50,'jitter':{'n_shifted':len(shifts),'central_metrics':{k:desc(central,k) for k in METRICS},'shifted_metrics':{k:desc(shifts,k) for k in METRICS},'central_failure_rate':float(np.mean([r['failed'] for r in central])),'shifted_failure_rate':float(np.mean([r['failed'] for r in shifts])),'by_direction':{lab:{k:desc([r for r in shifts if r['label']==lab],k) for k in METRICS} for lab in JITTER_LABELS}},'sensitivity':{'n_prompts':len(flat),'all_metrics':{k:desc(flat,k) for k in METRICS},'successful_metrics':{k:desc(success,k) for k in METRICS},'failure_rate':float(np.mean([r['failed'] for r in flat])),'per_case':pcase,'by_type':{t:{k:desc([r for r in flat if r['type']==t],k) for k in METRICS} for t in sorted({r['type'] for r in flat})},'by_subregion':{z:{k:desc([r for r in flat if r['subregion']==z],k) for k in METRICS} for z in sorted({r['subregion'] for r in flat})},'sensitivity_analysis':M.sensitivity_analysis({c:[r['dice'] for r in s[c]] for c in cases})}}
  atomic(m/f'robust50_{state}_summary.json',summary);allout['states'][state]={'jitter_records':str(m/f'robust50_jitter_{state}_all_records.json'),'sensitivity_records':str(m/f'robust50_sensitivity_{state}_all_records.json'),'summary':str(m/f'robust50_{state}_summary.json'),'sensitivity_patient_means':{c:pcase[c]['mean_dice'] for c in cases},'jitter_central_dice':{c:j[c]['central']['dice'] for c in cases}}
 for left,right in (('state3','state4'),('state4','state5'),('state3','state5')):
  allout.setdefault('paired',{})[f'{left}_vs_{right}']={'sensitivity_patient_mean_dice':wil(allout['states'][left]['sensitivity_patient_means'],allout['states'][right]['sensitivity_patient_means']),'jitter_central_dice':wil(allout['states'][left]['jitter_central_dice'],allout['states'][right]['jitter_central_dice'])}
 atomic(m/'robust50_combined_index.json',allout);print('COMBINED-50 FINALIZE PASS')
if __name__=='__main__':main()
