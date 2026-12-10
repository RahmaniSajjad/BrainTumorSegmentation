#!/usr/bin/env python3
"""Read-only GPU parity check: reference stability vs external cached stability."""
from __future__ import annotations
import copy, importlib.util, json, os, sys
from pathlib import Path
import nibabel as nib
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];HOTFIX=ROOT/'runs/production/hotfix_center_failed_v1'
sys.path[:0]=[str(ROOT/'src'),str(ROOT),str(HOTFIX)]
from paths import BRATS_ROOT,MANIFEST_DIR,MODALITIES
from sam21.core import load_video_predictor,postprocess
from sam21.evaluation import load_fusion_checkpoint,learned_fusion,make_stability_many
from sam21.runner import CaseRunner,simple_fusion
from sam21.stability import realized_perturbation
from runtime_adapter import apply_center_failed_v1
spec=importlib.util.spec_from_file_location('combined',HERE/'run_combined.py');co=importlib.util.module_from_spec(spec);spec.loader.exec_module(co)
def same(a,b,name):
 if not np.allclose(np.asarray(a),np.asarray(b),atol=3e-5,rtol=3e-5):raise AssertionError(name)
def main():
 device='cuda:0'; manifest=json.loads((ROOT/'runs/manifest/manifest_v1.json').read_text());bank=json.loads((ROOT/'runs/manifest/points_test.json').read_text());case=manifest['multiprompt_test'][0]
 ref=nib.load(os.path.join(BRATS_ROOT,case,f'{case}_{MODALITIES[0]}.nii.gz'));shape=tuple(ref.shape[:3]);central=tuple(bank[case]['points'][bank[case]['main_point_idx']]['ijk']);sens=tuple(bank[case]['points'][(bank[case]['main_point_idx']+1)%10]['ijk']);shift=tuple(realized_perturbation(central,ref.affine,(2.,0.,0.),shape)['ijk']);pts=co.unique_points([central,sens,shift])
 pred=load_video_predictor(device,weights_path=str(ROOT/'runs/checkpoints/lora_main/lora_best.pt'));basic,_=load_fusion_checkpoint(str(ROOT/'runs/checkpoints/fusion_basic_main/fusion_final.pt'),device);full,_=load_fusion_checkpoint(str(ROOT/'runs/checkpoints/fusion_full_main/fusion_final.pt'),device);runner=CaseRunner(pred,os.path.join(BRATS_ROOT,case),case);runner.load()
 try:
  cl,ql=runner.run_prompts(pts,return_quality=True);c=dict(zip(pts,cl));q=dict(zip(pts,ql))
  rb,rd=make_stability_many(runner,cl,pts,ref.affine);cb,cd=co.make_stability_cached(runner,c,pts,ref.affine)
  rb,rd,_=apply_center_failed_v1(rb,rd);cb,cd,_=apply_center_failed_v1(cb,cd)
  for i,p in enumerate(pts):
   for m in MODALITIES:
    for k in ('mean','var','abs_dev','entropy_center','mask_agreement','relative_volume_changes'):same(rb[i][m][k],cb[i][m][k],f'stability {i} {m} {k}')
   a3=simple_fusion(c[p]);b3=simple_fusion(c[p]);same(a3,b3,'state3')
   a4=learned_fusion(basic,c[p],q[p],p,ref,device=device)[0];b4=learned_fusion(basic,c[p],q[p],p,ref,device=device)[0];same(a4,b4,'state4')
   a5=learned_fusion(full,c[p],q[p],p,ref,device=device,stability=rb[i])[0];b5=learned_fusion(full,c[p],q[p],p,ref,device=device,stability=cb[i])[0];same(a5,b5,'state5')
   for x,y,n in ((a3,b3,'s3'),(a4,b4,'s4'),(a5,b5,'s5')):
    mx,fx=postprocess(x,p);my,fy=postprocess(y,p);assert fx==fy and np.array_equal(mx,my),n
 finally:runner.release()
 print(f'COMBINED GPU PARITY PASS case={case} points={len(pts)}')
if __name__=='__main__':main()
