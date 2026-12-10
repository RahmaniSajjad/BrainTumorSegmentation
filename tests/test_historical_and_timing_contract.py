import unittest
from pathlib import Path
class TestContracts(unittest.TestCase):
 def test_solver_flag_is_not_probability_flag(self):
  s=(Path(__file__).resolve().parents[1]/'private_preprocessing/bts/segment_rw.py').read_text()
  self.assertIn('"solver_converged": bool(cg_converged)',s)
 def test_timing_is_diagnostic(self):
  s=(Path(__file__).resolve().parents[1]/'scripts/probe_timing.py').read_text()
  self.assertIn('result_status',s); self.assertIn('measured_repetitions',s); self.assertIn('load_preprocess',s); self.assertIn('torch.version.cuda',s)
if __name__=='__main__':unittest.main()
