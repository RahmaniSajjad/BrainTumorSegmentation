"""Read-only learned-Fusion weight audit on saved validation candidates."""
import argparse, hashlib, json, os, sys
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from paths import BRATS_ROOT, MANIFEST_DIR, MODALITIES, VIEWS
from sam21.evaluation import load_fusion_checkpoint
from sam21.fusion_inputs import (build_inputs, load_candidate_npz, load_stability,
                                 select_boundary_inner_indices, tensorize_inputs)
from sam21.core import wt_and_component

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(path,obj):
 t=str(path)+'.tmp';Path(t).write_text(json.dumps(obj,ensure_ascii=False,indent=2));os.replace(t,path)
def flat(t):return [float(x) for x in t.detach().float().cpu().reshape(-1)]
def stats(out,target):
 # out contains voxelwise softmax weights.  Product gives each of 12 candidates.
 wv=out['w_view'];wm=out['w_mod'][0]
 eff=torch.stack([wm[mi]*wv[m][0,vi] for mi,m in enumerate(MODALITIES) for vi in range(len(VIEWS))])
 mask=torch.as_tensor(target.astype(bool),device=eff.device)
 ans={}
 for scope, x in [('all',eff),('target',eff[:,mask])]:
  ans[scope+'_effective12_mean']=flat(x.mean(dim=tuple(range(1,x.ndim))))
  ans[scope+'_effective12_absdev_uniform_mean']=float((x-1/12).abs().mean().detach().float().cpu())
  ans[scope+'_effective12_l1_from_uniform_per_voxel_mean']=float((x-1/12).abs().sum(dim=0).mean().detach().float().cpu())
  # marginals: modality first, then views nested by modality
  m=wm if scope=='all' else wm[:,mask]
  ans[scope+'_modality4_mean']=flat(m.mean(dim=tuple(range(1,m.ndim))))
  v=torch.stack([wv[mod][0] for mod in MODALITIES])
  v=v if scope=='all' else v[:,:,mask]
  ans[scope+'_view12_mean']=flat(v.mean(dim=tuple(range(2,v.ndim))))
 return ans
def main():
 p=argparse.ArgumentParser();p.add_argument('--cases',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--part',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 cases=json.load(open(a.cases));bank=json.load(open(Path(MANIFEST_DIR)/'points_val.json'))
 cand=ROOT/'runs/candidates/prod_lora_val'; stab=ROOT/'runs/production/hotfix_center_failed_v1/bundle/val'
 ckpts={'state4':ROOT/'runs/checkpoints/fusion_basic_main/fusion_final.pt','state5':ROOT/'runs/checkpoints/fusion_full_main/fusion_final.pt'}
 models={s:load_fusion_checkpoint(str(q),a.device)[0] for s,q in ckpts.items()}
 output=Path(a.output)
 existing=json.loads(output.read_text()) if output.is_file() else None
 if existing is not None:
  if existing.get('part') != a.part or existing.get('kind') != 'validation_learned_fusion_weight_audit': raise RuntimeError('incompatible audit resume file')
  rows=list(existing.get('records',[]))
 else: rows=[]
 done={(r['case_id'],int(r['point_index'])) for r in rows}
 for ci,case in enumerate(cases,1):
  ref=nib.load(str(Path(BRATS_ROOT)/case/f'{case}_seg.nii.gz'));seg=ref.get_fdata().astype(np.uint8)
  for pi in select_boundary_inner_indices(bank[case]):
   if (case,int(pi)) in done: continue
   point=tuple(map(int,bank[case]['points'][pi]['ijk']));target=wt_and_component(seg,point)
   if target is None:raise RuntimeError(f'target missing {case} p{pi}')
   c,q,stored=load_candidate_npz(str(cand/case/f'p{pi:02d}.npz'),expected_bank_index=pi)
   if tuple(stored)!=point:raise RuntimeError(f'candidate point mismatch {case} p{pi}')
   full_stab=load_stability(str(stab/case/f'p{pi:02d}.npz'),expected_bank_index=pi,expected_point=point)
   record={'case_id':case,'point_index':int(pi),'point_ijk':list(point),'target_voxels':int(target.sum()),'models':{}}
   for state,model in models.items():
    s1,s2=build_inputs(c,q,point,ref,full_stab if state=='state5' else None)
    s1t,s2t=tensorize_inputs(s1,s2,a.device)
    with torch.inference_mode():out=model(s1t,s2t)
    record['models'][state]=stats(out,target)
    del s1t,s2t,out,s1,s2
   rows.append(record)
   atomic(output,{'schema_version':1,'kind':'validation_learned_fusion_weight_audit','part':a.part,'n_cases':len(cases),'n_prompts':len(rows),'candidate_root':str(cand),'stability_root':str(stab),'checkpoint_sha256':{s:sha(q) for s,q in ckpts.items()},'records':rows})
   print(f'[weight-audit] part={a.part} {ci}/{len(cases)} {case} p{pi}',flush=True)
   del target,c,q,full_stab
   torch.cuda.empty_cache()
 atomic(a.output,{'schema_version':1,'kind':'validation_learned_fusion_weight_audit','part':a.part,'n_cases':len(cases),'n_prompts':len(rows),'candidate_root':str(cand),'stability_root':str(stab),'checkpoint_sha256':{s:sha(q) for s,q in ckpts.items()},'records':rows})
 print('[weight-audit] DONE',flush=True)
if __name__=='__main__':main()
