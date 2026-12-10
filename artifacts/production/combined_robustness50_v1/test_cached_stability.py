#!/usr/bin/env python3
"""No-GPU equivalence test for external deduplicated stability cache."""
import importlib.util,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT),str(ROOT/'runs/production/hotfix_center_failed_v1')]
from paths import MODALITIES
from sam21.evaluation import make_stability_many
spec=importlib.util.spec_from_file_location('combined',Path(__file__).with_name('run_combined.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class Runner:
 def __init__(self,shape):self.shape=shape;self.calls=[]
 def v(self,p,m):
  # deterministic finite probability, including valid point support
  a=np.zeros(self.shape,np.float32);x,y,z=(int(q) for q in p);a[max(0,x-1):x+2,max(0,y-1):y+2,max(0,z-1):z+2]=.8
  return a
 def run_prompts(self,points,modalities=None,views=None,return_quality=False):
  self.calls.append((tuple(points),tuple(modalities),tuple(views)))
  m=modalities[0];return [{m:{'axial':self.v(p,m)}} for p in points]
shape=(20,20,20);r1=Runner(shape);r2=Runner(shape);pts=[(8,8,8),(10,8,8)]
cands=[{m:{'axial':r1.v(p,m)} for m in MODALITIES} for p in pts]
ref,rd=make_stability_many(r1,cands,pts,np.eye(4));cached,cd=mod.make_stability_cached(r2,dict(zip(pts,cands)),pts,np.eye(4))
for i in range(len(pts)):
 for m in MODALITIES:
  for k in ('mean','var','abs_dev','entropy_center','mask_agreement','relative_volume_changes'):
   assert np.allclose(ref[i][m][k],cached[i][m][k],atol=0,rtol=0),(i,m,k)
  assert ref[i][m]['fail_rate']==cached[i][m]['fail_rate']
 assert rd[i]['overall_failure_rate']==cd[i]['overall_failure_rate']
assert sum(len(x[0]) for x in r2.calls) < sum(len(x[0]) for x in r1.calls)
print('CACHED STABILITY EQUIVALENCE PASS',sum(len(x[0]) for x in r1.calls),sum(len(x[0]) for x in r2.calls))
