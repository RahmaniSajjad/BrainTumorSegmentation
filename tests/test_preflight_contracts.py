import importlib.util
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def load(name, relative):
    spec=importlib.util.spec_from_file_location(name,ROOT/relative); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
class TestPreflightContracts(unittest.TestCase):
 def test_benchmark_is_one_training_case_ten_points_without_gt(self):
    s=(ROOT/'scripts/benchmark_gate.py').read_text()
    self.assertIn('points_train.json',s); self.assertIn('manifest["split"]["train"]',s)
    self.assertIn('uses_ground_truth": False',s)
    self.assertNotIn('points_test.json',s); self.assertNotIn('points_val.json',s); self.assertNotIn('multiprompt_test',s)
 def test_hamilton_minimum_one_is_exact_and_deterministic(self):
    m=load('manifest_for_test','src/data/make_manifest.py')
    cells={'small':list(range(2)),'large':list(range(2,29)),'mid':list(range(29,36))}
    got=m._hamilton_allocate(cells,12)
    self.assertEqual(sum(got.values()),12); self.assertTrue(all(got[x]>=1 for x in cells)); self.assertEqual(got['large'],8)
    self.assertEqual(m._stratified_subset(cells,12,'audit'),m._stratified_subset(cells,12,'audit'))
 def test_region_rotation_is_case_specific(self):
    m=load('manifest_for_rotation','src/data/make_manifest.py'); regions={'ET':object(),'NCR':object(),'ED':object()}
    self.assertGreater(len({tuple(m._rotated_region_names(regions,f'case-{i}','boundary')) for i in range(24)}),1)
 def test_no_embedded_kaggle_secret(self):
    s=(ROOT/'scripts/dl_brats.py').read_text(); self.assertNotIn('KAGGLE_KEY"]=',s); self.assertIn('os.environ.get("KAGGLE_KEY")',s)
