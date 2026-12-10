#!/usr/bin/env python3
"""CPU-light contract and end-to-end tests for learned-fusion training."""
import argparse,json,os,sys,tempfile,hashlib
os.environ.setdefault("SAM_BTS_ALLOW_MISSING_SAM2", "1")
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import nibabel as nib
import numpy as np
import torch
from paths import MODALITIES,VIEWS
from sam21.fusion import HierarchicalFusion
from sam21.fusion_inputs import build_inputs,load_candidate_npz,load_stability,select_boundary_inner_indices,tensorize_inputs
import sam21.fusion_train as FT

SHAPE=(8,8,8);POINTS=[(2,4,4),(1,1,1),(4,4,4)]

def packet(root,case,pi,point,stability=False):
    d=Path(root)/case;d.mkdir(parents=True,exist_ok=True)
    ii,jj,kk=np.indices(SHAPE);tumor=(ii>=2)&(ii<=6)&(jj>=2)&(jj<=6)&(kk>=2)&(kk<=6)
    probs=np.empty((4,3,*SHAPE),np.float32)
    for mi in range(4):
        for vi in range(3):probs[mi,vi]=np.where(tumor,.86-.02*mi-.01*vi,.04+.005*mi)
    quality=np.linspace(.65,.94,12,dtype=np.float32).reshape(4,3)
    identity=json.dumps({'case_id':case,'split':'synthetic','bank_index':pi,'ijk':list(point),'checkpoint_sha256':'c'*64,'source_sha256':'s'*64},sort_keys=True)
    np.savez_compressed(
        d/f'p{pi:02d}.npz', candidate_schema_version=np.asarray(3), artifact_identity=np.asarray(identity),
        probs=probs, ijk=np.asarray(point), sam_quality=quality,
        bank_index=np.asarray(pi), views=np.asarray(VIEWS), mods=np.asarray(MODALITIES))
    if stability:
        out={'stability_schema_version':np.asarray(3),'artifact_identity':np.asarray(identity), 'candidate_sha256':np.asarray('a'*64), 'bank_index':np.asarray(pi),'ijk':np.asarray(point),'g_overall_fail_rate':np.float32(0.1)}
        for m in MODALITIES:
            for key in ('mean','var','abs_dev','entropy_center','mask_agreement'):
                out[f'{m}_{key}']=np.full(SHAPE,.2,np.float32)
            out[f'{m}_fail_rate']=np.float32(1/6)
            out[f'{m}_relative_volume_changes']=np.linspace(-.2,.2,6,dtype=np.float32)
        np.savez_compressed(d/f'p{pi:02d}.npz',**out)

def fixture(tmp):
    case='SYN001';brats=Path(tmp)/'brats';cand=Path(tmp)/'candidates';stab=Path(tmp)/'stability';man=Path(tmp)/'manifest'
    (brats/case).mkdir(parents=True);man.mkdir()
    seg=np.zeros(SHAPE,np.uint8);seg[2:7,2:7,2:7]=2
    nib.save(nib.Nifti1Image(seg,np.diag([1.,1.5,2.,1.])),brats/case/f'{case}_seg.nii.gz')
    bank={case:{'points':[{'ijk':list(POINTS[0]),'type':'boundary'},{'ijk':list(POINTS[1]),'type':'unused'},{'ijk':list(POINTS[2]),'type':'inner'}]}}
    json.dump({'split':{'train':[case],'val':[case]}},open(man/'manifest_v1.json','w'))
    json.dump(bank,open(man/'points_train.json','w'));json.dump(bank,open(man/'points_val.json','w'))
    for pi in (0,2):packet(cand,case,pi,POINTS[pi]);packet(stab,case,pi,POINTS[pi],True)
    return case,brats,cand,stab,man,bank

def test_contract(tmp):
    case,brats,cand,stab,man,bank=fixture(tmp)
    assert select_boundary_inner_indices(bank[case])==(0,2)
    c,q,p=load_candidate_npz(str(cand/case/'p00.npz'));assert p==POINTS[0]
    ref=nib.load(brats/case/f'{case}_seg.nii.gz')
    s1,s2=build_inputs(c,q,p,ref,None);assert s1['t1'].shape==(48,*SHAPE) and s2.shape==(65,*SHAPE)
    stable=load_stability(str(stab/case/'p00.npz'));s1f,s2f=build_inputs(c,q,p,ref,stable)
    assert s2f.shape==(65,*SHAPE)
    return (s1,s2,s1f,s2f)

def test_stage_gradients(inputs):
    s1,s2,_,_=inputs;model=HierarchicalFusion(False);opt=torch.optim.AdamW(model.parameters(),1e-3)
    s1t,s2t=tensorize_inputs(s1,s2,'cpu');target=torch.ones((1,1,*SHAPE))
    FT.configure_stage(model,1,1e-3,opt);loss,_=FT.training_loss(model,s1t,s2t,target,POINTS[0],1);loss.backward()
    assert any(p.grad is not None for p in model.stage1.parameters()) and all(p.grad is None for p in model.stage2.parameters())
    opt.zero_grad(set_to_none=True);FT.configure_stage(model,2,1e-3,opt);loss,_=FT.training_loss(model,s1t,s2t,target,POINTS[0],2);loss.backward()
    assert all(p.grad is None for p in model.stage1.parameters()) and any(p.grad is not None for p in model.stage2.parameters())
    assert [FT.stage_for_epoch(e,3) for e in (1,2,3)]==[1,2,3]

def run_variant(tmp,version):
    case,brats,cand,stab,man,bank=fixture(tmp);old=FT.MANIFEST_DIR;FT.MANIFEST_DIR=str(man)
    out=Path(tmp)/f'out_{version}'
    a=argparse.Namespace(device='cpu',version=version,cand_tag='ignored',train_candidates=str(cand),val_candidates=str(cand),train_stability=str(stab),val_stability=str(stab),brats_root=str(brats),epochs=3,lr=1e-3,weight_decay=1e-2,lam_prompt=.1,lam_smooth=1e-3,limit=1,val_limit=1,max_train_samples=1,out_dir=str(out),resume=False)
    try:FT.train(a)
    finally:FT.MANIFEST_DIR=old
    hist=json.load(open(out/'fusion_history.json'));assert [x['stage'] for x in hist]==[1,2,3]
    assert [x['selection_eligible'] for x in hist]==[False,False,True]
    assert hist[0]['validation'] is None and hist[1]['validation'] is None and hist[2]['validation']['n_prompts']==2
    selection=json.load(open(out/'fusion_selection.json'));assert selection['validation_is_full_split'] is False
    ck=torch.load(out/'fusion_final.pt',map_location='cpu',weights_only=False);assert ck['use_stability']==(version=='full')
    assert (out/'fusion_run_config.json').is_file()

def main():
    with tempfile.TemporaryDirectory(prefix='fusion_contract_') as tmp:
        inputs=test_contract(tmp);test_stage_gradients(inputs)
    for variant in ('basic','full'):
        with tempfile.TemporaryDirectory(prefix=f'fusion_{variant}_') as tmp:run_variant(tmp,variant)
    print('ALL FUSION TRAIN TESTS PASSED')
if __name__=='__main__':main()
