import importlib.util
import time
from pathlib import Path

spec = importlib.util.spec_from_file_location('fusion_train', Path('src/sam21/fusion_train.py'))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

class Dataset:
    def point_indices(self, case): return (0, 1)
    def load(self, case, point):
        time.sleep(0.005)
        return case, point, None, (point, 0, 0), None

cases = ['a', 'b', 'c']
for workers in (1, 3):
    out = list(mod.iter_prefetched_samples(Dataset(), cases, epoch=2, workers=workers))
    assert len(out) == 6
    assert sorted((r[0], r[1]) for r in out) == sorted((c, p) for c in cases for p in (0, 1))
print('FUSION PREFETCH TEST: PASS')
