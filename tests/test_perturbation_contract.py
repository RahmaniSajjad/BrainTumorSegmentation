import unittest
import numpy as np
from sam21.stability import realized_perturbation
class TestPerturbation(unittest.TestCase):
    def test_one_mm_geometry_realizes_two_mm(self):
        got=realized_perturbation((5,5,5),np.eye(4),np.array([2.,0.,0.]),(12,12,12))
        self.assertEqual(got['ijk'],(7,5,5)); self.assertTrue(np.allclose(got['realized_mm'],[2,0,0]))
    def test_clipping_is_reported(self):
        got=realized_perturbation((0,0,0),np.eye(4),np.array([-2.,0.,0.]),(12,12,12))
        self.assertTrue(got['clipped']); self.assertTrue(got['collapsed_to_center'])
if __name__=='__main__':unittest.main()
