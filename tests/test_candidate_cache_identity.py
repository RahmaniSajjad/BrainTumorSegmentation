import json,tempfile,unittest
from pathlib import Path
import numpy as np
import importlib.util
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('gc',ROOT/'scripts/gen_candidates.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class T(unittest.TestCase):
 def test_checkpoint_replacement_invalidates_cache(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'p00.npz'; ident=json.dumps({'checkpoint_sha256':'a'*64,'source_sha256':'b'*64})
   np.savez(p,candidate_schema_version=np.asarray(3),artifact_identity=np.asarray(ident),probs=np.zeros((4,3,2,2,2),np.float32),sam_quality=np.zeros((4,3),np.float32),ijk=np.asarray([1,1,1]),bank_index=np.asarray(0),views=np.asarray(['axial','coronal','sagittal']),mods=np.asarray(['t1','t1ce','t2','flair']))
   self.assertTrue(m._valid_candidate(p,(1,1,1),0,'a'*64,'b'*64))
   self.assertFalse(m._valid_candidate(p,(1,1,1),0,'c'*64,'b'*64))
if __name__=='__main__':unittest.main()
