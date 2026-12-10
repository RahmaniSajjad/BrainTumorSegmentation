"""Create a read-only low-Dice cohort and all-metric report from locked Stage-06 records."""
import csv,json
from pathlib import Path
D=Path(__file__).resolve().parent;ROOT=D.parents[2];R=ROOT/'runs/metrics'
files={'state3':'prod_test_state3_all_records.json','state4':'prod_test_state4_all_records.json','state5':'prod_test_all_records.json'}
x={s:json.loads((R/f).read_text()) for s,f in files.items()}
cases=sorted(c for c in x['state3'] if x['state4'][c]['dice']<.30 or x['state5'][c]['dice']<.30)
assert len(cases)==14 and all(c in x['state4'] and c in x['state5'] for c in cases)
for i in range(3):(D/'chunks'/f'part{i}.json').write_text(json.dumps(cases[i::3],indent=2))
sel={'kind':'low_dice_state45_visuals_v1','selection_rule':'union of locked Stage-06 test cases with State 4 Dice < 0.30 or State 5 Dice < 0.30','threshold_dice_strictly_less_than':.30,'n_cases':len(cases),'cases':cases,'states':['state3','state4','state5'],'gt':'WT connected component containing the locked main positive point'}
(D/'selection.json').write_text(json.dumps(sel,indent=2))
metrics=['dice','iou','sensitivity','precision','volume_rel_err','pred_volume_ml','gt_volume_ml','hd95','nsd','drift_outside_extent_frac','drift_max_mm','failed']
rows=[]
for c in cases:
 a=x['state3'][c]; row={'case_id':c,'point_ijk':','.join(map(str,a['point_ijk'])),'point_bank_index':a['point_bank_index'],'point_type':a['point_type'],'subregion':a['subregion'],'selected_because_state4_lt_030':a is not None and x['state4'][c]['dice']<.30,'selected_because_state5_lt_030':x['state5'][c]['dice']<.30}
 for s in x:
  for m in metrics:row[f'{s}_{m}']=x[s][c].get(m)
  if s=='state5':row['state5_stability_failure_rate']=x[s][c].get('stability_failure_rate');row['state5_center_failed_runtime_hotfix_count']=x[s][c].get('center_failed_runtime_hotfix_count')
 rows.append(row)
with (D/'casewise_locked_stage06_metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(D/'casewise_locked_stage06_metrics.json').write_text(json.dumps({'schema':'low_dice_state45_visuals_v1','source_files':files,'rows':rows},indent=2))
lines=['# Low-Dice State 4/State 5 test cases: full locked Stage-06 metrics','',f'Cohort: union of cases whose locked Stage-06 State 4 or State 5 Dice is strictly below 0.30 (`n={len(cases)}`). All numerical values below come directly from locked Stage-06 record files; figures are a separate visualization-only re-inference pass.','','| Case | Point type / region | State 3 Dice / IoU / HD95 / NSD | State 4 Dice / IoU / HD95 / NSD | State 5 Dice / IoU / HD95 / NSD | Failure (3/4/5) |','|---|---|---|---|---|---|']
for r in rows:
 f=lambda s:f"{r[s+'_dice']:.4f} / {r[s+'_iou']:.4f} / {r[s+'_hd95'] if r[s+'_hd95'] is not None else 'NA'} / {r[s+'_nsd'] if r[s+'_nsd'] is not None else 'NA'}"
 lines.append(f"| {r['case_id']} | {r['point_type']} / {r['subregion']} | {f('state3')} | {f('state4')} | {f('state5')} | {int(r['state3_failed'])}/{int(r['state4_failed'])}/{int(r['state5_failed'])} |")
lines += ['','## Complete per-case metrics','', 'The CSV and JSON files beside this report include all stored scalar Stage-06 metrics for every state: Dice, IoU, sensitivity, precision, relative-volume error, predicted/GT volume, HD95, NSD, drift fraction, drift maximum distance, failure, and State-5 stability diagnostics.','', '## Image convention','', 'For each case, the PNG has four rows (GT, State 3, State 4, State 5) and three columns (axial, coronal, sagittal FLAIR views). Green contour is GT, red is prediction, and yellow cross is the locked prompt.']
(D/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('LOW-DICE PREPARE+REPORT PASS n_cases=',len(cases));print('\n'.join(cases))
