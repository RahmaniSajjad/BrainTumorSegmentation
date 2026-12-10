from __future__ import annotations

import copy
import numpy as np

from runtime_adapter import apply_center_failed_v1


def packet(v):
    return {"mean": np.zeros((2, 2, 2), np.float32),
            "var": np.ones((2, 2, 2), np.float32),
            "abs_dev": np.ones((2, 2, 2), np.float32) * 2,
            "entropy_center": np.ones((2, 2, 2), np.float32) * 3,
            "mask_agreement": np.ones((2, 2, 2), np.float32) * 4,
            "fail_rate": np.ones((2, 2, 2), np.float32) * 5,
            "relative_volume_changes": np.asarray(v, dtype=np.float32)}


bundles = [{"t1": packet([4, -1, 0, 2, -3, 1]),
            "flair": packet([.2, .3, .4, .5, .6, .7]),
            "global": {"overall_fail_rate": .5}}]
diags = [{"modalities": {"t1": {"center_failed": True},
                         "flair": {"center_failed": False}}}]
before = copy.deepcopy(bundles)
repaired, diagnostics, n = apply_center_failed_v1(bundles, diags)
assert n == 1
np.testing.assert_array_equal(repaired[0]["t1"]["relative_volume_changes"],
                              np.asarray([1, 0, 0, 1, 0, 1], np.float32))
np.testing.assert_array_equal(repaired[0]["flair"]["relative_volume_changes"],
                              before[0]["flair"]["relative_volume_changes"])
for key in ("mean", "var", "abs_dev", "entropy_center", "mask_agreement", "fail_rate"):
    np.testing.assert_array_equal(repaired[0]["t1"][key], before[0]["t1"][key])
assert diagnostics[0]["modalities"]["t1"]["center_failed_hotfix_applied"]
assert not diagnostics[0]["modalities"]["flair"]["center_failed_hotfix_applied"]
print("RUNTIME HOTFIX ADAPTER TEST: PASS")
