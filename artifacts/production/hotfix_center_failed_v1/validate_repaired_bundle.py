#!/usr/bin/env python3
"""Read-only validator for the immutable center_failed_v1 derived bundle."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
MODS=("t1","t1ce","t2","flair")
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def main():
 lock=json.loads((HERE/'HOTFIX_LOCK.json').read_text()); audit=json.loads((HERE/'audit.json').read_text())
 assert sha(HERE/'audit.json')==lock['audit_sha256']
 source=json.loads((ROOT/'runs/production/source_lock.json').read_text())['source_sha256']
 assert source==lock['source_sha256']
 audit_by_before={x['sha256_before']:[] for x in audit}
 for x in audit: audit_by_before[x['sha256_before']].append(x)
 roots={'train':ROOT/'runs/candidates/prod_lora_train_stab','val':ROOT/'runs/candidates/prod_lora_val_stab'}
 packets=symlinks=repaired=failed=0
 for split,rawroot in roots.items():
  for raw in rawroot.glob('BraTS*/p*.npz'):
   packets+=1; dst=HERE/'bundle'/split/raw.relative_to(rawroot); before=sha(raw)
   assert dst.exists(),dst
   rows=audit_by_before.get(before,[])
   if not rows:
    assert dst.is_symlink() and dst.resolve()==raw.resolve(),dst
    symlinks+=1; continue
   assert not dst.is_symlink(),dst; repaired+=1
   with np.load(raw,allow_pickle=False) as a,np.load(dst,allow_pickle=False) as b:
    for k in ('candidate_sha256','bank_index','ijk','artifact_identity'):
     assert np.array_equal(a[k],b[k]),(dst,k)
    for m in MODS:
     cf=bool(a[m+'_center_failed']); failed+=cf
     old=np.asarray(a[m+'_relative_volume_changes'],np.float32); new=np.asarray(b[m+'_relative_volume_changes'],np.float32)
     if cf: assert np.array_equal(new,np.clip(old,0,1)) and np.isfinite(new).all() and ((new>=0)&(new<=1)).all(),(dst,m)
     else: assert np.array_equal(old,new),(dst,m)
    assert sha(dst) in {x['sha256_after'] for x in rows},dst
 assert packets==lock['packet_count']==2002
 assert repaired==lock['changed_packets']==35 and symlinks==lock['unchanged_symlinked_packets']==1967
 assert failed==lock['center_failed_modality_cases']==len(audit)==44
 print(f'HOTFIX BUNDLE PASS: packets={packets} repaired_packets={repaired} center_failed_modality_cases={failed}')
if __name__=='__main__': main()
