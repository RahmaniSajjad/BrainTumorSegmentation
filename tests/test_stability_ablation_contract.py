import unittest, torch
from sam21.fusion import HierarchicalFusion, STAGE2_IN_PER_MOD_FULL, STAGE2_STABILITY_MAPS, STAGE2_REL_VOLUME
from sam21.fusion_inputs import build_inputs
from paths import MODALITIES, VIEWS
class Ref: affine=torch.eye(4).numpy()
class TestAblation(unittest.TestCase):
 def test_equal_architecture_and_zeroed_stability_channels(self):
  basic,full=HierarchicalFusion(False),HierarchicalFusion(True)
  self.assertEqual(sum(p.numel() for p in basic.stage2.parameters()),sum(p.numel() for p in full.stage2.parameters()))
  shape=(4,4,4); c={m:{v:torch.full(shape,.5).numpy() for v in VIEWS} for m in MODALITIES}; q={m:{v:.8 for v in VIEWS} for m in MODALITIES}
  _,s2=build_inputs(c,q,(1,1,1),Ref(),None)
  static_n=STAGE2_STABILITY_MAPS+1+STAGE2_REL_VOLUME
  for mi in range(len(MODALITIES)):
   start=mi*(STAGE2_IN_PER_MOD_FULL-1); self.assertTrue((s2[start:start+static_n] == 0).all())
  self.assertEqual(float(s2[-1].max()),0.0)
  self.assertEqual(s2.shape[0], full.stage2.stem[0].in_channels-6)
