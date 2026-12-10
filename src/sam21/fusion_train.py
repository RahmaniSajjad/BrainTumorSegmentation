"""Strict three-stage training for hierarchical learned fusion."""
from __future__ import annotations
import argparse,json,os,sys,time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import BRATS_ROOT,CANDIDATES,CHECKPOINTS,MANIFEST_DIR,MODALITIES,SEED
from sam21.core import postprocess,wt_and_component
from sam21.fusion import HierarchicalFusion,fusion_loss
from sam21.fusion_inputs import build_inputs,load_candidate_npz,load_stability,select_boundary_inner_indices,tensorize_inputs
from sam21.metrics import hd95
from sam21.provenance import write_runtime_record
ROOT=Path(__file__).resolve().parents[2]

def atomic_json(path,value):
    tmp=str(path)+'.tmp'
    with open(tmp,'w',encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def atomic_ckpt(path,value):
    tmp=str(path)+'.tmp';torch.save(value,tmp);os.replace(tmp,path)

def stage_for_epoch(epoch,epochs):
    if epochs<3 or not 1<=epoch<=epochs: raise ValueError('fusion needs >=3 epochs')
    return min(3,((epoch-1)*3)//epochs+1)

def configure_stage(model,stage,lr,optimizer):
    for p in model.stage1.parameters():p.requires_grad_(stage in (1,3))
    for p in model.stage2.parameters():p.requires_grad_(stage in (2,3))
    actual=lr if stage<3 else .3*lr
    for g in optimizer.param_groups:g['lr']=actual
    model.stage1.train(stage in (1,3));model.stage2.train(stage in (2,3))
    return actual

class FusionDataset:
    def __init__(self,candidate_root,stability_root,bank,use_stability,brats_root=BRATS_ROOT):
        self.candidate_root=candidate_root;self.stability_root=stability_root
        self.bank=bank;self.use_stability=use_stability;self.brats_root=brats_root;self.cache={}
    def point_indices(self,case):return select_boundary_inner_indices(self.bank[case])
    def load(self,case,pi):
        point=tuple(map(int,self.bank[case]['points'][pi]['ijk']))
        path=os.path.join(self.candidate_root,case,f'p{pi:02d}.npz')
        if not os.path.isfile(path):raise FileNotFoundError(path)
        cands,qualities,stored=load_candidate_npz(path, expected_bank_index=pi)
        if stored!=point:raise ValueError(f'candidate point mismatch: {case} p{pi:02d}')
        if case not in self.cache:
            nii=nib.load(os.path.join(self.brats_root,case,f'{case}_seg.nii.gz'))
            self.cache[case]=(nii,nii.get_fdata().astype(np.uint8))
        ref,seg=self.cache[case];target=wt_and_component(seg,point)
        if target is None:raise ValueError(f'point outside WT: {case} p{pi:02d}')
        stability=None
        if self.use_stability:
            if not self.stability_root:raise ValueError('full fusion requires stability')
            path=os.path.join(self.stability_root,case,f'p{pi:02d}.npz')
            if not os.path.isfile(path):raise FileNotFoundError(path)
            stability=load_stability(path, expected_bank_index=pi, expected_point=point)
            with np.load(path,allow_pickle=False) as z:
                if 'ijk' in z and tuple(map(int,z['ijk']))!=point:raise ValueError('stability point mismatch')
        s1,s2=build_inputs(cands,qualities,point,ref,stability)
        spacing=tuple(float(np.linalg.norm(ref.affine[:3,a])) for a in range(3))
        return s1,s2,target.astype(np.float32),point,spacing

def training_loss(model,s1,s2,target,point,stage,lam_prompt=.1,lam_smooth=1e-3):
    if stage==1:
        weights,q=model.fuse_views(s1);losses=[];parts={}
        for i,m in enumerate(MODALITIES):
            loss,part=fusion_loss(q[:,i:i+1],target,[point],[weights[m]],lam_prompt,lam_smooth)
            losses.append(loss);parts[m]=part
        return torch.stack(losses).mean(),{'per_modality':parts}
    if stage==2:
        with torch.no_grad():_,q=model.fuse_views(s1)
        weights,final=model.fuse_modalities(q.detach(),s2)
        return fusion_loss(final,target,[point],[weights],lam_prompt,lam_smooth)
    out=model(s1,s2);weights=list(out['w_view'].values())+[out['w_mod']]
    return fusion_loss(out['prob_final'],target,[point],weights,lam_prompt,lam_smooth)

@torch.inference_mode()
def validate(model,dataset,cases,device):
    model.eval();per_case={};n=0
    for case in cases:
        rows=[]
        for pi in dataset.point_indices(case):
            s1,s2,target,point,spacing=dataset.load(case,pi);s1t,s2t=tensorize_inputs(s1,s2,device)
            prob=model(s1t,s2t)['prob_final'][0,0].float().cpu().numpy();pred,failed=postprocess(prob,point)
            penalty=float(np.linalg.norm(np.asarray(target.shape)*spacing))
            if failed:dice,distance=0.,penalty
            else:
                dice=float(2*np.logical_and(pred,target).sum()/max(1,pred.sum()+target.sum()))
                h=hd95(pred,target,sampling=spacing);distance=penalty if h is None else float(h)
            rows.append({'point_index':int(pi),'dice':dice,'hd95_mm':distance,'failed':bool(failed)});n+=1
            del s1t,s2t
        per_case[case]={'dice':float(np.mean([r['dice'] for r in rows])),
            'hd95_mm':float(np.mean([r['hd95_mm'] for r in rows])),
            'n_failure':int(sum(r['failed'] for r in rows)),'prompts':rows}
    return {'n_cases':len(cases),'n_prompts':n,
        'patient_mean_dice':float(np.mean([r['dice'] for r in per_case.values()])),
        'patient_mean_hd95_mm':float(np.mean([r['hd95_mm'] for r in per_case.values()])),
        'n_failure':int(sum(r['n_failure'] for r in per_case.values())),'per_case':per_case}

def is_better(cur,best,tol=1e-12):
    if best is None:return True
    return cur['patient_mean_dice']>best['patient_mean_dice']+tol or (abs(cur['patient_mean_dice']-best['patient_mean_dice'])<=tol and cur['patient_mean_hd95_mm']<best['patient_mean_hd95_mm']-tol)

def iter_prefetched_samples(dataset, cases, epoch, workers, max_samples=None):
    """Yield deterministic training samples while loading future samples in parallel.

    Candidate packets are immutable.  Parallel workers only perform CPU-side
    NPZ decoding and feature construction; optimizer order remains exactly the
    seeded case/point order consumed by the original loop.
    """
    order = []
    for oi in np.random.default_rng(SEED + epoch).permutation(len(cases)):
        case = cases[int(oi)]
        for pi in dataset.point_indices(case):
            order.append((case, pi))
            if max_samples is not None and len(order) >= max_samples:
                break
        if max_samples is not None and len(order) >= max_samples:
            break
    if workers <= 1:
        for case, pi in order:
            yield dataset.load(case, pi)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fusion-prefetch") as pool:
        pending = deque()
        source = iter(order)
        def submit_one():
            try:
                case, pi = next(source)
            except StopIteration:
                return False
            pending.append(pool.submit(dataset.load, case, pi))
            return True
        for _ in range(min(workers, len(order))):
            submit_one()
        while pending:
            future = pending.popleft()
            submit_one()
            yield future.result()

def train(a):
    if a.epochs<3:raise ValueError('--epochs must be at least 3')
    prefetch_workers = int(getattr(a, 'prefetch_workers', 1))
    if prefetch_workers<1:raise ValueError('--prefetch-workers must be positive')
    torch.manual_seed(SEED);np.random.seed(SEED);full=a.version=='full'
    out=a.out_dir or os.path.join(CHECKPOINTS,f'fusion_{a.version}');os.makedirs(out,exist_ok=True)
    manifest=json.load(open(os.path.join(MANIFEST_DIR,'manifest_v1.json')))
    tb=json.load(open(os.path.join(MANIFEST_DIR,'points_train.json')));vb=json.load(open(os.path.join(MANIFEST_DIR,'points_val.json')))
    train_cases=list(manifest['split']['train']);val_cases=list(manifest['split']['val'])
    if a.limit is not None:train_cases=train_cases[:a.limit]
    if a.val_limit is not None:val_cases=val_cases[:a.val_limit]
    if not train_cases or not val_cases:raise ValueError('empty train/validation split')
    tc=a.train_candidates or os.path.join(CANDIDATES,f'{a.cand_tag}_train');vc=a.val_candidates or os.path.join(CANDIDATES,f'{a.cand_tag}_val')
    ts=a.train_stability or os.path.join(CANDIDATES,f'{a.cand_tag}_train_stab');vs=a.val_stability or os.path.join(CANDIDATES,f'{a.cand_tag}_val_stab')
    train_data=FusionDataset(tc,ts if full else None,tb,full,a.brats_root);val_data=FusionDataset(vc,vs if full else None,vb,full,a.brats_root)
    model=HierarchicalFusion(use_stability=full).to(a.device);opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    hist_path=os.path.join(out,'fusion_history.json');auto=os.path.join(out,'fusion_auto.pt');best_path=os.path.join(out,'fusion_best.pt');final=os.path.join(out,'fusion_final.pt')
    start,hist,best,best_epoch=1,[],None,None
    if a.resume and os.path.isfile(auto):
        ck=torch.load(auto,map_location=a.device,weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        start,hist=int(ck['epoch'])+1,ck['history'];best,best_epoch=ck.get('best_validation'),ck.get('best_epoch')
    write_runtime_record(os.path.join(out,'fusion_run_config.json'),ROOT,args=a,extra={'protocol_seed':SEED,'use_stability':full,'train_cases':len(train_cases),'val_cases':len(val_cases),'selection':'max patient-mean Dice; min patient-mean HD95 tie-break','point_policy':'first boundary + first inner; original bank indices','prefetch_workers':prefetch_workers,'fusion_source_drift_compatibility':os.environ.get('SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT') == '1'})
    for epoch in range(start,a.epochs+1):
        stage=stage_for_epoch(epoch,a.epochs);lr=configure_stage(model,stage,a.lr,opt);beg=time.time();losses=[];used=0
        for s1,s2,target,point,_ in iter_prefetched_samples(
                train_data, train_cases, epoch, prefetch_workers,
                max_samples=a.max_train_samples):
            s1t,s2t=tensorize_inputs(s1,s2,a.device);tt=torch.from_numpy(target)[None,None].to(a.device)
            opt.zero_grad(set_to_none=True);loss,_=training_loss(model,s1t,s2t,tt,point,stage,a.lam_prompt,a.lam_smooth)
            if not torch.isfinite(loss):raise RuntimeError(f'non-finite loss at point={point}')
            loss.backward();opt.step();losses.append(float(loss.detach()));used+=1;del s1t,s2t,tt,loss
        if not losses:raise RuntimeError('no training samples consumed')
        eligible=stage==3
        val=validate(model,val_data,val_cases,a.device) if eligible else None
        if eligible and is_better(val,best):
            best={k:v for k,v in val.items() if k!='per_case'};best_epoch=epoch
            atomic_ckpt(best_path,{'model':model.state_dict(),'use_stability':full,'version':a.version,'epoch':epoch,'validation':val})
        rec={'epoch':epoch,'stage':stage,'learning_rate':lr,'train_loss':float(np.mean(losses)),'n_train_samples':len(losses),'elapsed_seconds':time.time()-beg,'selection_eligible':eligible,'validation':val};hist.append(rec);atomic_json(hist_path,hist)
        atomic_ckpt(auto,{'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'history':hist,'best_validation':best,'best_epoch':best_epoch,'use_stability':full,'version':a.version})
        val_text=('pending-stage3' if val is None else f"dice={val['patient_mean_dice']:.5f} hd95={val['patient_mean_hd95_mm']:.3f}")
        print(f"[fusion] epoch={epoch} stage={stage} loss={rec['train_loss']:.5f} val={val_text}",flush=True)
    if not os.path.isfile(best_path):raise RuntimeError('no selection-eligible checkpoint')
    selected=torch.load(best_path,map_location='cpu',weights_only=False);selected['selection_rule']='maximum patient-mean Dice; patient-mean HD95 tie-break';atomic_ckpt(final,selected)
    atomic_json(os.path.join(out,'fusion_selection.json'),{'selected_epoch':int(selected['epoch']),'validation':selected['validation'],'selection_rule':selected['selection_rule'],'validation_is_full_split':a.val_limit is None})
    print(f"[fusion] DONE selected_epoch={selected['epoch']} -> {final}",flush=True)

def parser():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:1');p.add_argument('--version',choices=['basic','full'],default='basic');p.add_argument('--cand-tag',default='lora')
    for x in ('train-candidates','val-candidates','train-stability','val-stability','out-dir'):p.add_argument('--'+x)
    p.add_argument('--brats-root',default=BRATS_ROOT);p.add_argument('--prefetch-workers',type=int,default=4);p.add_argument('--epochs',type=int,default=12);p.add_argument('--lr',type=float,default=1e-3);p.add_argument('--weight-decay',type=float,default=1e-2);p.add_argument('--lam-prompt',type=float,default=.1);p.add_argument('--lam-smooth',type=float,default=1e-3);p.add_argument('--limit',type=int);p.add_argument('--val-limit',type=int);p.add_argument('--max-train-samples',type=int);p.add_argument('--resume',action='store_true');return p
if __name__=='__main__':train(parser().parse_args())
