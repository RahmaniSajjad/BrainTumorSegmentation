"""Read-only re-inference for visualizing 10 locked-test cases; not a metric run."""
import argparse, json, os, sys, time
from pathlib import Path
import nibabel as nib
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; D=Path(__file__).resolve().parent; HOTFIX=ROOT/'runs/production/hotfix_center_failed_v1'
sys.path[:0]=[str(HOTFIX),str(ROOT/'src'),str(ROOT)]
from paths import BRATS_ROOT, MANIFEST_DIR
from sam21.core import load_video_predictor,postprocess,wt_and_component
from sam21.runner import CaseRunner,simple_fusion
from sam21.evaluation import learned_fusion,load_fusion_checkpoint
from sam21 import metrics as M
from shared_lora_evaluation import central_candidates_and_stability
from runtime_adapter import apply_center_failed_v1
STATES=('state3','state4','state5')
def atomic(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));os.replace(t,p)
def save(p,a,ref): nib.save(nib.Nifti1Image(a.astype(np.uint8),ref.affine,ref.header),str(p))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cases',required=True);ap.add_argument('--device',required=True);ap.add_argument('--part',required=True);a=ap.parse_args()
 cases=json.load(open(a.cases));out=D/f'part{a.part}.json'; existing=json.load(open(out)) if out.exists() else {'records':{}}
 records=existing['records'];man=json.load(open(ROOT/'runs/manifest/manifest_v1.json'));assert set(cases)<=set(man['split']['test'])
 bank=json.load(open(ROOT/'runs/manifest/points_test.json'))
 basic,_=load_fusion_checkpoint(str(ROOT/'runs/checkpoints/fusion_basic_main/fusion_final.pt'),a.device)
 full,_=load_fusion_checkpoint(str(ROOT/'runs/checkpoints/fusion_full_main/fusion_final.pt'),a.device)
 predictor=load_video_predictor(a.device,weights_path=str(ROOT/'runs/checkpoints/lora_main/lora_best.pt'))
 prior={s:json.load(open(ROOT/'runs/metrics'/f'{"prod_test_all_records.json" if s=="state5" else "prod_test_"+s+"_all_records.json"}')) for s in STATES}
 for n,case in enumerate(cases,1):
  if case in records: continue
  ref=nib.load(str(Path(BRATS_ROOT)/case/f'{case}_seg.nii.gz'));seg=ref.get_fdata().astype(np.uint8); pi=int(bank[case]['main_point_idx']);info=bank[case]['points'][pi];ijk=tuple(map(int,info['ijk'])) 
  gt=wt_and_component(seg,ijk); assert gt is not None
  runner=CaseRunner(predictor,str(Path(BRATS_ROOT)/case),case);runner.load();start=time.time()
  try:
   cand,qual,stab,diag=central_candidates_and_stability(runner,ijk,ref.affine)
   repaired,diags,changed=apply_center_failed_v1([stab],[diag]);stab,diag=repaired[0],diags[0]
   probs={'state3':simple_fusion(cand)}
   probs['state4'],_=learned_fusion(basic,cand,qual,ijk,ref,stability=None,device=a.device)
   probs['state5'],_=learned_fusion(full,cand,qual,ijk,ref,stability=stab,device=a.device)
  finally: runner.release()
  cd=D/'masks'/case;cd.mkdir(parents=True,exist_ok=True);save(cd/'gt_component.nii.gz',gt,ref)
  row={'point_ijk':list(ijk),'point_bank_index':pi,'point_type':info['type'],'subregion':info['subregion'],'seconds':time.time()-start,'states':{},'runtime_hotfix_changed_modalities':int(changed)}
  sampling=tuple(float(x) for x in ref.header.get_zooms()[:3])
  for s,p in probs.items():
   mask,failed=postprocess(p,ijk);mask=np.zeros(p.shape,bool) if mask is None else mask.astype(bool);save(cd/f'{s}_mask.nii.gz',mask,ref)
   metric=M.full_metrics(mask,gt,failed=bool(failed),sampling=sampling)
   old=prior[s][case]
   row['states'][s]={'metrics':metric,'stage06_dice':float(old['dice']),'dice_delta_vs_stage06':float(metric['dice']-old['dice']),'failed':bool(failed)}
  atomic(cd/'record.json',row);records[case]=row;atomic(out,{'kind':'test10_state_comparison_v1','part':a.part,'records':records})
  print(f'[test10-vis] part={a.part} {n}/{len(cases)} {case} '+ ' '.join(f'{s}={row["states"][s]["metrics"]["dice"]:.4f}' for s in STATES),flush=True)
 print(f'[test10-vis] part={a.part} DONE cases={len(records)}',flush=True)
if __name__=='__main__':main()
