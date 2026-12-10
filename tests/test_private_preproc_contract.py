import unittest
from pathlib import Path
class TestPrivatePreprocContract(unittest.TestCase):
 def test_safety_contracts_present(self):
  s=(Path(__file__).resolve().parents[1]/'private_preprocessing/bts/preprocess.py').read_text()
  for fragment in ('GetSpacing()', 'GetOrigin()', 'GetDirection()', 'required modalities missing', 'brain-mask QC failed', 'required registration failed'):
   self.assertIn(fragment,s)
if __name__=='__main__':unittest.main()
