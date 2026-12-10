import glob,json,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; D=Path(__file__).resolve().parent
parts=[json.load(open(p)) for p in sorted(glob.glob(str(D/'part*.json')))]
rows=[r for p in parts for r in p['records']];assert len(rows)==250 and len({(r['case_id'],r['point_index']) for r in rows})==250
names=['t1/axial','t1/coronal','t1/sagittal','t1ce/axial','t1ce/coronal','t1ce/sagittal','t2/axial','t2/coronal','t2/sagittal','flair/axial','flair/coronal','flair/sagittal']
summary={'schema_version':1,'kind':'validation_learned_fusion_weight_audit','n_prompts':len(rows),'candidate_order':names,'uniform_effective_weight':1/12,'states':{}}
for state in ('state4','state5'):
 st={}
 for scope in ('all','target'):
  eff=np.asarray([r['models'][state][scope+'_effective12_mean'] for r in rows]); mod=np.asarray([r['models'][state][scope+'_modality4_mean'] for r in rows]); view=np.asarray([r['models'][state][scope+'_view12_mean'] for r in rows]); mad=np.asarray([r['models'][state][scope+'_effective12_absdev_uniform_mean'] for r in rows]); l1=np.asarray([r['models'][state][scope+'_effective12_l1_from_uniform_per_voxel_mean'] for r in rows])
  st[scope]={'effective12_mean':eff.mean(0).tolist(),'effective12_case_sd':eff.std(0,ddof=1).tolist(),'effective12_case_q25':np.quantile(eff,.25,axis=0).tolist(),'effective12_case_q75':np.quantile(eff,.75,axis=0).tolist(),'modality4_mean':mod.mean(0).tolist(),'view12_mean':view.mean(0).tolist(),'mean_abs_deviation_from_1_12':float(mad.mean()),'median_abs_deviation_from_1_12':float(np.median(mad)),'mean_l1_distance_from_uniform_per_voxel':float(l1.mean()),'median_l1_distance_from_uniform_per_voxel':float(np.median(l1))}
 summary['states'][state]=st
out=D/'fusion_weight_audit_val_summary.json';out.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
# Machine-readable wide table for later analysis and graphics.
(D/'fusion_weight_audit_val_records.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
