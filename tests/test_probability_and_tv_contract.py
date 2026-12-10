import unittest, numpy as np, torch
from sam21.core import postprocess, validate_probability_volume
from sam21.stability import operational_failure
from sam21.fusion import fusion_loss
class TestProbabilityAndTV(unittest.TestCase):
 def test_nonfinite_and_out_of_range_are_shared_failure(self):
  for vol in (np.full((2,2,2),np.nan),np.ones((2,2,2))*2):
   mask,failed=postprocess(vol,(0,0,0)); self.assertTrue(failed); self.assertIsNone(mask); self.assertTrue(operational_failure(vol,(0,0,0)))
  with self.assertRaises(ValueError): validate_probability_volume(np.ones((2,2,2))*2,(0,0,0))
 def test_tv_sums_weight_maps_not_channel_mean(self):
  pred=torch.full((1,1,2,2,2),.5); target=pred.clone(); base=torch.arange(8,dtype=torch.float32).reshape(1,1,2,2,2)
  triple=base.repeat(1,3,1,1,1)
  _,one=fusion_loss(pred,target,[(0,0,0)],[base],0,1); _,three=fusion_loss(pred,target,[(0,0,0)],[triple],0,1)
  self.assertAlmostEqual(three['smooth'],3*one['smooth'],places=5)
