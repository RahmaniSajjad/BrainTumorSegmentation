import tempfile, unittest
from pathlib import Path
import numpy as np
from sam21.fusion_inputs import load_stability
from paths import MODALITIES
class TestSchema3Stability(unittest.TestCase):
 def test_schema3_identity_is_required(self):
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'x.npz';out={'stability_schema_version':np.asarray(3),'bank_index':np.asarray(0),'ijk':np.asarray([1,1,1])}
   for m in MODALITIES:
    for k in ('mean','var','abs_dev','entropy_center','mask_agreement'): out[f'{m}_{k}']=np.zeros((2,2,2),np.float32)
    out[f'{m}_fail_rate']=np.float32(0);out[f'{m}_relative_volume_changes']=np.zeros(6,np.float32)
   out['g_overall_fail_rate']=np.float32(0)
   np.savez(path,**out)
   with self.assertRaises(ValueError):load_stability(str(path))
   out['artifact_identity']=np.asarray('{}');out['candidate_sha256']=np.asarray('a'*64);np.savez(path,**out)
   self.assertIn('global',load_stability(str(path),0,(1,1,1)))
if __name__=='__main__':unittest.main()
