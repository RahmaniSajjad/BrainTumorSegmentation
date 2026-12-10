"""Read-only paired case-level analysis of locked Stage-06 test records."""
import csv, json, math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
FILES={'state3':'prod_test_state3_all_records.json','state4':'prod_test_state4_all_records.json','state5':'prod_test_all_records.json'}
# Benefit direction for a positive paired difference.
METRICS={
 'dice':1,'iou':1,'sensitivity':1,'precision':1,'nsd':1,
 'volume_rel_err':-1,'hd95':-1,'drift_outside_extent_frac':-1,'drift_max_mm':-1,
 'pred_volume_ml':None,'gt_volume_ml':None,
}

def finite(v):
 try:return math.isfinite(float(v))
 except (TypeError,ValueError):return False

def q(a,x): return float(np.quantile(a,x))
def boot_mean(x,seed=20260925,n=20000):
 rng=np.random.default_rng(seed); nobs=len(x)
 # Chunked to keep allocation modest.
 vals=[]
 for _ in range(20):
  ix=rng.integers(0,nobs,size=(n//20,nobs));vals.append(x[ix].mean(axis=1))
 b=np.concatenate(vals); return [q(b,.025),q(b,.975)]
def wilcoxon_p(x):
 try:
  from scipy.stats import wilcoxon
  y=x[np.abs(x)>1e-12]
  if len(y)==0:return None
  return float(wilcoxon(y,alternative='two-sided',method='auto').pvalue)
 except Exception:return None

def main():
 data={s:json.loads((ROOT/'runs/metrics'/f).read_text()) for s,f in FILES.items()}
 cases=sorted(data['state3'])
 assert all(set(data[s])==set(cases) for s in data)
 # Core protocol identities must be shared: compare state4/5 against state3.
 for c in cases:
  a=data['state3'][c]
  for s in ('state4','state5'):
   b=data[s][c]
   assert b['point_ijk']==a['point_ijk'] and b['point_bank_index']==a['point_bank_index'] and b['point_type']==a['point_type'] and b['subregion']==a['subregion'],c
 scalar=['dice','iou','sensitivity','precision','volume_rel_err','pred_volume_ml','gt_volume_ml','hd95','nsd','drift_outside_extent_frac','drift_max_mm','failed']
 rows=[]
 for c in cases:
  a=data['state3'][c];row={'case_id':c,'point_ijk':','.join(map(str,a['point_ijk'])),'point_bank_index':a['point_bank_index'],'point_type':a['point_type'],'subregion':a['subregion']}
  for s in data:
   for m in scalar: row[f'{s}_{m}']=data[s][c].get(m)
   if s=='state5':
    row['state5_stability_failure_rate']=data[s][c].get('stability_failure_rate')
    row['state5_center_failed_runtime_hotfix_count']=data[s][c].get('center_failed_runtime_hotfix_count')
  for s in ('state4','state5'):
   for m in METRICS:
    x,y=data['state3'][c].get(m),data[s][c].get(m)
    row[f'{s}_minus_state3_{m}']=(float(y)-float(x)) if finite(x) and finite(y) else None
  rows.append(row)
 # detailed tables
 with (OUT/'casewise_all_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (OUT/'casewise_all_metrics.json').write_text(json.dumps({'schema':'statewise_test_comparison_v1','n_cases':len(cases),'rows':rows},indent=2,allow_nan=False))
 summary={'schema':'statewise_test_comparison_v1','source_files':FILES,'n_cases':len(cases),'comparisons':{},'failure_patterns':{}}
 for s in ('state4','state5'):
  comp={}
  for m,direction in METRICS.items():
   vals=np.array([r[f'{s}_minus_state3_{m}'] for r in rows if r[f'{s}_minus_state3_{m}'] is not None],dtype=float)
   raw=[r for r in rows if r[f'{s}_minus_state3_{m}'] is not None]
   if not len(vals):continue
   beneficial=vals*direction if direction is not None else None
   entry={'n_paired_defined':int(len(vals)),'mean_delta':float(vals.mean()),'median_delta':float(np.median(vals)),'iqr_delta':[q(vals,.25),q(vals,.75)],'ci95_mean_delta':boot_mean(vals,seed=20260925+len(m)+({'state4':0,'state5':100}[s])),'min_delta':float(vals.min()),'max_delta':float(vals.max())}
   if direction is not None:
    entry.update({'benefit_direction':'higher' if direction==1 else 'lower','better_count':int((beneficial>1e-12).sum()),'worse_count':int((beneficial<-1e-12).sum()),'tie_count':int((np.abs(beneficial)<=1e-12).sum()),'wilcoxon_two_sided_p':wilcoxon_p(vals)})
   # top by raw effect, enough provenance to inspect individual cases.
   ix=np.argsort(vals)
   entry['five_largest_raw_decreases']=[{'case_id':raw[i]['case_id'],'delta':float(vals[i]),'state3':raw[i][f'state3_{m}'],s:raw[i][f'{s}_{m}']} for i in ix[:5]]
   entry['five_largest_raw_increases']=[{'case_id':raw[i]['case_id'],'delta':float(vals[i]),'state3':raw[i][f'state3_{m}'],s:raw[i][f'{s}_{m}']} for i in ix[-5:][::-1]]
   comp[m]=entry
  summary['comparisons'][s+'_minus_state3']=comp
 # Failure transition contingency.
 for s in ('state4','state5'):
  pat={}
  for c in cases:
   key=f"state3_{int(bool(data['state3'][c]['failed']))}_to_{s}_{int(bool(data[s][c]['failed']))}"
   pat.setdefault(key,[]).append(c)
  summary['failure_patterns'][s+'_vs_state3']={k:{'count':len(v),'case_ids':v} for k,v in sorted(pat.items())}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
 # Compact human-readable document (all individual values remain in CSV/JSON).
 lines=['# Patient-level comparison: State 3 vs State 4 vs State 5','',f'Locked Stage-06 test records; n = {len(cases)}. Positive delta is State 4/5 minus State 3. For Dice/IoU/sensitivity/precision/NSD, positive is beneficial; for RVE/HD95/drift, negative is beneficial. HD95 and NSD use only paired-defined observations.','','## Failure transitions','']
 for s,x in summary['failure_patterns'].items():
  lines.append(f'### {s}')
  for k,v in x.items():lines.append(f'- `{k}`: {v["count"]} — {", ".join(v["case_ids"])}')
  lines.append('')
 for nm,x in summary['comparisons'].items():
  lines += [f'## {nm}','', '| Metric | n | Mean Δ | Median Δ | 95% bootstrap CI of mean Δ | Better / worse / tie | Wilcoxon p |','|---|---:|---:|---:|---|---:|---:|']
  for m,e in x.items():
   bw='—' if 'better_count' not in e else f"{e['better_count']} / {e['worse_count']} / {e['tie_count']}"
   p='—' if e.get('wilcoxon_two_sided_p') is None else f"{e['wilcoxon_two_sided_p']:.4g}"
   ci=e['ci95_mean_delta'];lines.append(f"| {m} | {e['n_paired_defined']} | {e['mean_delta']:.6f} | {e['median_delta']:.6f} | [{ci[0]:.6f}, {ci[1]:.6f}] | {bw} | {p} |")
  lines.append('')
  for m in ('dice','hd95','nsd','volume_rel_err'):
   if m not in x:continue
   e=x[m];lines.append(f'### Largest changes — {m}')
   lines.append('Largest raw decreases: '+ '; '.join(f"{z['case_id']} ({z['delta']:+.4f})" for z in e['five_largest_raw_decreases']))
   lines.append('Largest raw increases: '+ '; '.join(f"{z['case_id']} ({z['delta']:+.4f})" for z in e['five_largest_raw_increases']))
   lines.append('')
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 print('STATEWISE TEST ANALYSIS PASS')
 print(OUT)
 for s in ('state4','state5'):
  e=summary['comparisons'][s+'_minus_state3']['dice'];print(s,'dice mean',e['mean_delta'],'median',e['median_delta'],'better/worse/tie',e['better_count'],e['worse_count'],e['tie_count'],'CI',e['ci95_mean_delta'])

if __name__=='__main__': main()
