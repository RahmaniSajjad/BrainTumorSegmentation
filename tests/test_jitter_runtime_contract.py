import importlib.util
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('run_jitter',ROOT/'scripts/run_jitter.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class TestJitterRuntimeContract(unittest.TestCase):
 def test_realized_metadata_is_converted_to_tuple_before_inference(self):
  meta={'ijk':[7,8,9],'requested_mm':[2,0,0]}
  point=mod._perturbation_point(meta)
  self.assertEqual(point,(7,8,9));self.assertIsInstance(point,tuple)
  with self.assertRaises(ValueError): mod._perturbation_point({'ijk':[1,2]})
if __name__=='__main__': unittest.main()
