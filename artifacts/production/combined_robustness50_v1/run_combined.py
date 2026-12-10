#!/usr/bin/env python3
"""External, shared 50-case Stage-07/08 evaluation for states 3/4/5.

No source-tree file is changed.  For each case, all Stage-07 and Stage-08
prompts share a single LoRA candidate cache, and State-5 stability packets
share cached axial candidates whenever their realized voxel coordinate matches.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import nibabel as nib
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
HOTFIX=ROOT/'runs/production/hotfix_center_failed_v1'
sys.path[:0]=[str(ROOT/'src'),str(ROOT),str(HOTFIX)]
from paths import BRATS_ROOT, MANIFEST_DIR, METRICS, MODALITIES
from sam21 import metrics as M
from sam21.core import load_video_predictor, postprocess, wt_and_component
from sam21.evaluation import (EVALUATION_SCHEMA_VERSION, load_fusion_checkpoint,
    learned_fusion, memory_snapshot, reset_peak_memory, sha256,
    state_run_signature, validate_locked_test_inputs)
from sam21.jitter import JITTER_LABELS, JITTER_SCHEMA_VERSION, named_offsets_mm, mask_dice, point_in_original_target
from sam21.runner import CaseRunner, simple_fusion
from sam21.stability import (ModalityStabilityAccumulator, operational_failure,
    perturbation_offsets_mm, shifted_ijk, realized_perturbation)
from runtime_adapter import HOTFIX_ID, REPAIR_RULE, apply_center_failed_v1

SCHEMA=1
STATES=('state3','state4','state5')

def atomic(path: Path, obj):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    with open(tmp,'w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=1,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def digest_json(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def point_key(p): return tuple(int(v) for v in p)

def unique_points(points):
    out=[]; seen=set()
    for p in points:
        p=point_key(p)
        if p not in seen: seen.add(p);out.append(p)
    return out

def combined_signature(base, subset_hash, state):
    return digest_json({'combined_robustness_schema_version':SCHEMA,'base_signature':base,
                        'subset_sha256':subset_hash,'state':state,
                        'protocol':'shared-stage07-jitter-and-stage08-sensitivity-50case'})

def make_stability_cached(runner, cands_by_point, points, affine):
    """Semantics-preserving make_stability_many with exact-coordinate reuse.

    Candidate maps are deterministic functions of (modality, view, prompt). A
    shifted axial candidate is reused only if its realized ijk matches a cached
    point for this same case/modality/view; otherwise unique shifted prompts are
    inferred once per modality.
    """
    shape=tuple(next(iter(cands_by_point[points[0]].values()))['axial'].shape)
    shifts={p:[shifted_ijk(p,affine,d,shape) for d in perturbation_offsets_mm()] for p in points}
    accum=[]; diags=[]
    for p in points:
        by={}; diag={'shifted_ijk':[list(q) for q in shifts[p]],'modalities':{}}
        for mod in MODALITIES:
            center=np.asarray(cands_by_point[p][mod]['axial'],dtype=np.float32)
            a=ModalityStabilityAccumulator(shape); a.add_center(center,bool(operational_failure(center,p)));by[mod]=a
        accum.append(by);diags.append(diag)
    for mod in MODALITIES:
        needed=[]
        for p in points:
            for q in shifts[p]:
                if q not in cands_by_point: needed.append(q)
        needed=unique_points(needed)
        generated={}
        if needed:
            outs=runner.run_prompts(needed,modalities=[mod],views=['axial'],return_quality=False)
            generated={q:np.asarray(o[mod]['axial'],dtype=np.float32) for q,o in zip(needed,outs)}
        for i,p in enumerate(points):
            a=accum[i][mod]; fails=[]
            for q in shifts[p]:
                cand=(np.asarray(cands_by_point[q][mod]['axial'],dtype=np.float32)
                      if q in cands_by_point else generated[q])
                failed=bool(operational_failure(cand,q));fails.append(failed);a.add_perturbation(cand,failed)
            diags[i]['modalities'][mod]={'n_failure':a.n_fail,'failure_rate':float(a.n_fail/6),
                'center_failed':bool(a.center_failed),'failures':fails,
                'relative_volume_changes':a.features()['relative_volume_changes'].tolist()}
    bundles=[]
    for i,by in enumerate(accum):
        bundle={}; total=0
        for mod,a in by.items():
            f=a.features();bundle[mod]={k:f[k] for k in ('mean','var','abs_dev','entropy_center','mask_agreement','fail_rate','relative_volume_changes')};total+=a.n_fail
        bundle['global']={'overall_fail_rate':float(total/24)};diags[i]['overall_failure_rate']=float(total/24);bundles.append(bundle)
    return bundles,diags

def metric_record(mask, failed, target, sampling, point, seconds, extra=None):
    r=M.full_metrics(mask,target,bool(failed),sampling=sampling)
    r.update({'seconds':float(seconds),'failed':bool(failed),'point_ijk':list(point)})
    if extra:r.update(extra)
    return r

def load_map(path, cases, signature):
    if not path.exists():return {}
    x=json.loads(path.read_text())
    if not isinstance(x,dict) or set(x)-set(cases):raise RuntimeError(f'invalid/stale output: {path}')
    for c,r in x.items():
        if r.get('combined_signature')!=signature:raise RuntimeError(f'incompatible resume record {path}:{c}')
    return x

def main():
 p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--cases',required=True)
 p.add_argument('--selection-lock',required=True);p.add_argument('--lora-ckpt',required=True);p.add_argument('--basic-ckpt',required=True);p.add_argument('--full-ckpt',required=True)
 p.add_argument('--jitter-tags',nargs=3,required=True);p.add_argument('--sensitivity-tags',nargs=3,required=True);a=p.parse_args()
 manifest_path=Path(MANIFEST_DIR)/'manifest_v1.json'; points_path=Path(MANIFEST_DIR)/'points_test.json'
 lock=json.loads(Path(a.selection_lock).read_text()); manifest=json.loads(manifest_path.read_text());bank=json.loads(points_path.read_text())
 if lock.get('selected_state')!='state5' or lock.get('test_results_seen') is not False:raise RuntimeError('requires pre-test State-5 selection lock')
 cases=json.loads(Path(a.cases).read_text()); locked=list(manifest['multiprompt_test'])
 if len(cases)!=len(set(cases)) or not cases or set(cases)-set(locked):raise RuntimeError('cases must be a unique multiprompt_test subset')
 mh,ph=validate_locked_test_inputs(lock,str(manifest_path),str(points_path)); subset_hash=sha256(a.cases)
 hashes={'lora':sha256(a.lora_ckpt),'basic':sha256(a.basic_ckpt),'full':sha256(a.full_ckpt)}
 if hashes['lora']!=lock['all_checkpoint_hashes']['lora'] or hashes['basic']!=lock['all_checkpoint_hashes']['fusion_basic'] or hashes['full']!=lock['all_checkpoint_hashes']['fusion_full']:raise RuntimeError('checkpoint hash mismatch')
 bases={s:state_run_signature(a.selection_lock,lock,mh,ph,s) for s in STATES}; sig={s:combined_signature(bases[s],subset_hash,s) for s in STATES}
 tags={'state3':(a.jitter_tags[0],a.sensitivity_tags[0]),'state4':(a.jitter_tags[1],a.sensitivity_tags[1]),'state5':(a.jitter_tags[2],a.sensitivity_tags[2])}
 jit={s:load_map(Path(METRICS)/(tags[s][0]+'.json'),cases,sig[s]) for s in STATES}; sen={s:load_map(Path(METRICS)/(tags[s][1]+'.json'),cases,sig[s]) for s in STATES}
 existing=[set(jit[s])==set(sen[s]) for s in STATES]
 if not all(existing):raise RuntimeError('partial per-state resume is forbidden')
 predictor=load_video_predictor(a.device,weights_path=a.lora_ckpt); basic,_=load_fusion_checkpoint(a.basic_ckpt,a.device); full,_=load_fusion_checkpoint(a.full_ckpt,a.device)
 offsets=named_offsets_mm()
 for ordinal,case in enumerate(cases,1):
  if all(case in jit[s] for s in STATES):continue
  ref=nib.load(os.path.join(BRATS_ROOT,case,f'{case}_{MODALITIES[0]}.nii.gz'));shape=tuple(ref.shape[:3]); aff=ref.affine
  pts=[point_key(x['ijk']) for x in bank[case]['points'][:10]]; mi=int(bank[case]['main_point_idx']);central=point_key(bank[case]['points'][mi]['ijk'])
  if central not in pts:raise RuntimeError(f'main point absent from sensitivity bank {case}')
  # Exact locked jitter geometry contract, including realized displacement and clipping.
  shift_meta=[(label,delta,realized_perturbation(central,aff,delta,shape)) for label,delta in offsets]
  jitter_points=[point_key(z['ijk']) for _,_,z in shift_meta]; allpts=unique_points(pts+jitter_points)
  runner=CaseRunner(predictor,os.path.join(BRATS_ROOT,case),case); load_started=time.perf_counter(); runner.load(); case_load_seconds=time.perf_counter()-load_started; reset_peak_memory(a.device);started=time.perf_counter()
  try:
   cand_list,qual_list=runner.run_prompts(allpts,return_quality=True); cands=dict(zip(allpts,cand_list)); quals=dict(zip(allpts,qual_list))
   bundles,diags=make_stability_cached(runner,cands,allpts,aff);bundles,diags,hotfix_count=apply_center_failed_v1(bundles,diags);stability=dict(zip(allpts,bundles));diag=dict(zip(allpts,diags))
   probs={s:{} for s in STATES}
   for q in allpts:
    probs['state3'][q]=simple_fusion(cands[q]);probs['state4'][q]=learned_fusion(basic,cands[q],quals[q],q,ref,device=a.device)[0];probs['state5'][q]=learned_fusion(full,cands[q],quals[q],q,ref,device=a.device,stability=stability[q])[0]
   masks={s:{q:postprocess(probs[s][q],q) for q in allpts} for s in STATES}
  finally: runner.release()
  elapsed=time.perf_counter()-started;mem=memory_snapshot(a.device)
  segnii=nib.load(os.path.join(BRATS_ROOT,case,f'{case}_seg.nii.gz'));seg=segnii.get_fdata().astype(np.uint8);sampling=tuple(float(x) for x in segnii.header.get_zooms()[:3]);voxel_ml=float(np.prod(sampling)/1000);target0=wt_and_component(seg,central)
  if target0 is None:raise RuntimeError(f'central point outside WT {case}')
  for s in STATES:
   # State outputs share inference time; this fact is explicit in each record.
   common={'combined_robustness_schema_version':SCHEMA,'combined_signature':sig[s],'base_evaluation_signature':bases[s],'state':s,'case_load_seconds':float(case_load_seconds),'shared_case_seconds':float(elapsed),'shared_unique_points':len(allpts),'runtime_hotfix':HOTFIX_ID if s=='state5' else None,'runtime_hotfix_count':int(hotfix_count if s=='state5' else 0),**mem}
   cm,cf=masks[s][central];cmet=metric_record(cm,cf,target0,sampling,central,elapsed,{'pred_volume_ml':0.0 if cf else float(cm.sum()*voxel_ml),**common})
   shifts=[]
   for label,delta,z in shift_meta:
    q=point_key(z['ijk']);mask,failed=masks[s][q]; met=metric_record(mask,failed,target0,sampling,q,elapsed,{'label':label,'world_offset_mm':list(delta),'requested_offset_mm':np.asarray(z['requested_mm'],dtype=float).tolist(),'realized_offset_mm':np.asarray(z['realized_mm'],dtype=float).tolist(),'perturbation_clipped':z['clipped'],'point_collapsed_to_central':q==central,'shifted_point_outside_original_target':bool(not point_in_original_target(target0,q)),'pred_volume_ml':0.0 if failed else float(mask.sum()*voxel_ml),'volume_delta_ml_vs_central':float((0 if failed else mask.sum()*voxel_ml)-cmet['pred_volume_ml']),'volume_rel_change_vs_central':float(((0 if failed else mask.sum()*voxel_ml)-cmet['pred_volume_ml'])/max(cmet['pred_volume_ml'],voxel_ml)),'mask_dice_vs_central':mask_dice(cm,mask,cf,failed),**common})
    if s=='state5':met['internal_stability_failure_rate']=diag[q]['overall_failure_rate']
    shifts.append(met)
   jit[s][case]={'jitter_schema_version':JITTER_SCHEMA_VERSION,'evaluation_schema_version':EVALUATION_SCHEMA_VERSION,'combined_signature':sig[s],'state':s,'point_bank_index':mi,'central_point_ijk':list(central),'central':cmet,'shifts':shifts,**common}
   srows=[]
   for pi,q in enumerate(pts):
    target=wt_and_component(seg,q)
    if target is None:raise RuntimeError(f'sensitivity point outside WT {case}:{pi}')
    mask,failed=masks[s][q]; pmeta=bank[case]['points'][pi]
    row=metric_record(mask,failed,target,sampling,q,elapsed,{'point_index':pi,'type':pmeta['type'],'subregion':pmeta['subregion'],'dist_to_border_mm':float(pmeta['dist_to_border_mm']),**common})
    if s=='state5':row['stability_failure_rate']=diag[q]['overall_failure_rate']
    srows.append(row)
   sen[s][case]=srows
   atomic(Path(METRICS)/(tags[s][0]+'.json'),jit[s]);atomic(Path(METRICS)/(tags[s][1]+'.json'),sen[s])
  print(f'[combined] {ordinal}/{len(cases)} {case}; unique={len(allpts)} elapsed={elapsed:.1f}s',flush=True)
 print('[combined] DONE',flush=True)
if __name__=='__main__':main()
