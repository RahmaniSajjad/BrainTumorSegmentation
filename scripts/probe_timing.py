#!/usr/bin/env python3
"""Diagnostic, repeated end-to-end timing for the locked full learned-fusion path."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paths import BRATS_ROOT, MANIFEST_DIR, METRICS
from sam21.core import load_video_predictor, postprocess
from sam21.runner import CaseRunner
from sam21.evaluation import load_fusion_checkpoint, make_stability, memory_snapshot, reset_peak_memory
from sam21.fusion_inputs import build_inputs, tensorize_inputs
from sam21.provenance import write_runtime_record

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as h:
        json.dump(value,h,indent=2,ensure_ascii=False); h.flush(); os.fsync(h.fileno())
    os.replace(tmp,path)

def one_run(predictor, fusion, case, point, ref, device):
    t=time.perf_counter(); runner=CaseRunner(predictor, str(Path(BRATS_ROOT)/case),case); runner.load(); load=time.perf_counter()-t
    try:
        t=time.perf_counter(); candidates,quality=runner.run_prompt(point,return_quality=True); central=time.perf_counter()-t
        t=time.perf_counter(); stability,diag=make_stability(runner,candidates,point,ref.affine); shifted=time.perf_counter()-t
        t=time.perf_counter(); s1,s2=build_inputs(candidates,quality,point,ref,stability); s1t,s2t=tensorize_inputs(s1,s2,device); inputs=time.perf_counter()-t
        t=time.perf_counter()
        with torch.inference_mode(): prob=fusion(s1t,s2t)['prob_final']; torch.cuda.synchronize(device)
        fusion_s=time.perf_counter()-t
        t=time.perf_counter(); _,failed=postprocess(prob[0,0].detach().float().cpu().numpy(),point); post=time.perf_counter()-t
        return {'load_preprocess':load,'central_candidate_setup_and_12_propagations':central,'shifted_24_propagations':shifted,'fusion_input_construction':inputs,'fusion_inference':fusion_s,'postprocess':post,'total':load+central+shifted+inputs+fusion_s+post,'failed':bool(failed),'stability_failure_rate':diag['overall_failure_rate']}
    finally: runner.release()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',required=True); ap.add_argument('--lora-ckpt',required=True); ap.add_argument('--fusion-ckpt',required=True); ap.add_argument('--case'); ap.add_argument('--point-index',type=int,default=0); ap.add_argument('--output',default=str(Path(METRICS)/'probe_full_method_timing.json')); ap.add_argument('--warmup',type=int,default=1); ap.add_argument('--repetitions',type=int,default=3); a=ap.parse_args()
    if a.warmup<0 or a.repetitions<1: raise SystemExit('warmup must be nonnegative and repetitions positive')
    manifest=json.load(open(Path(MANIFEST_DIR)/'manifest_v1.json')); case=a.case or manifest['split']['val'][0]
    if case not in set(manifest['split']['val']): raise SystemExit('timing probe may use only locked validation')
    bank=json.load(open(Path(MANIFEST_DIR)/'points_val.json')); point=tuple(map(int,bank[case]['points'][a.point_index]['ijk']))
    predictor=load_video_predictor(a.device,weights_path=a.lora_ckpt); fusion,meta=load_fusion_checkpoint(a.fusion_ckpt,a.device)
    if not fusion.use_stability: raise SystemExit('timing probe is defined only for full learned fusion')
    ref=nib.load(Path(BRATS_ROOT)/case/f'{case}_seg.nii.gz'); reset_peak_memory(a.device)
    for _ in range(a.warmup): one_run(predictor,fusion,case,point,ref,a.device)
    rows=[one_run(predictor,fusion,case,point,ref,a.device) for _ in range(a.repetitions)]
    keys=[k for k in rows[0] if k not in ('failed','stability_failure_rate')]
    result={'artifact':'diagnostic_timing_only','case':case,'point_index':a.point_index,'point_ijk':list(point),'timing_contract':{'precision':'model runtime default (BF16 where SAM2 enables it)','cache_policy':'fresh CaseRunner each repetition','warmup_repetitions':a.warmup,'measured_repetitions':a.repetitions,'synchronization':'CUDA synchronized at learned-fusion forward','cuda':torch.version.cuda,'result_status':'diagnostic; never a final timing result'},'seconds_mean':{k:float(np.mean([r[k] for r in rows])) for k in keys},'seconds_per_repetition':rows,**memory_snapshot(a.device)}
    atomic_json(Path(a.output),result); write_runtime_record(str(Path(a.output).with_name(Path(a.output).stem+'_provenance.json')),ROOT,args=a,extra={'artifact':'diagnostic_timing_only','fusion_checkpoint_use_stability':bool(meta['use_stability'])}); print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
