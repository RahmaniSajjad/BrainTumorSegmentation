#!/usr/bin/env python3
"""Engineering Stage-00 benchmark: one locked training case, ten prompts, no GT."""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from paths import BRATS_ROOT, MANIFEST_DIR, METRICS
from sam21.core import load_video_predictor, postprocess
from sam21.runner import CaseRunner, simple_fusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--case", default=None, help="one locked training case")
    a = ap.parse_args()
    manifest = json.load(open(os.path.join(MANIFEST_DIR, "manifest_v1.json")))
    train = list(manifest["split"]["train"])
    case = a.case or train[0]
    if case not in set(train):
        raise SystemExit("benchmark case must belong to the locked training split")
    bank = json.load(open(os.path.join(MANIFEST_DIR, "points_train.json")))
    points = bank[case]["points"][:5] + bank[case]["points"][10:15]
    if len(points) != 10:
        raise SystemExit("training benchmark must contain exactly ten locked points")
    start = time.time()
    predictor = load_video_predictor(a.device)
    failures = []
    runner = CaseRunner(predictor, os.path.join(BRATS_ROOT, case), case)
    try:
        runner.load()
        candidates = runner.run_prompts([tuple(p["ijk"]) for p in points])
        for point, cands in zip(points, candidates):
            _, failed = postprocess(simple_fusion(cands), tuple(point["ijk"]))
            failures.append(bool(failed))
    finally:
        runner.release()
    total = time.time() - start
    out = {"split": "train", "case": case, "n_prompts": len(points),
           "uses_ground_truth": False, "total_seconds": total,
           "per_prompt_seconds": total / len(points),
           "failure_count": int(sum(failures)),
           "gate": "PASS" if total <= 720 else "FAIL",
           "gate_limit_seconds": 720}
    path = os.path.join(METRICS, "benchmark_gate.json")
    with open(path, "w") as handle:
        json.dump(out, handle, indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
