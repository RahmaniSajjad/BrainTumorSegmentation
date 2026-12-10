#!/usr/bin/env python3
"""Repeated end-to-end timing for the locked, selected State-5 path.

This external analysis driver never changes source, checkpoints, candidates, or
manifest files.  It measures the same online State-5 computation used in the
locked evaluation: adapted SAM candidates, six axial perturbations per
modality, the locked center_failed_v1 repair, learned fusion, and postprocess.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HOTFIX = ROOT / "runs" / "production" / "hotfix_center_failed_v1"
sys.path[:0] = [str(HOTFIX), str(ROOT / "src"), str(ROOT)]

from paths import BRATS_ROOT, MANIFEST_DIR  # noqa: E402
from sam21.core import load_video_predictor, postprocess  # noqa: E402
from sam21.evaluation import learned_fusion, load_fusion_checkpoint  # noqa: E402
from sam21.runner import CaseRunner  # noqa: E402
from runtime_adapter import HOTFIX_ID, REPAIR_RULE, apply_center_failed_v1  # noqa: E402
from shared_lora_evaluation import central_candidates_and_stability  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def synchronize(device: str) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)


def elapsed(device: str, function):
    synchronize(device)
    begin = time.perf_counter()
    result = function()
    synchronize(device)
    return time.perf_counter() - begin, result


def once(predictor, fusion, case: str, point: tuple[int, int, int], ref, device: str):
    runner = CaseRunner(predictor, str(Path(BRATS_ROOT) / case), case)
    try:
        seconds_load, _ = elapsed(device, runner.load)
        seconds_sam, output = elapsed(
            device,
            lambda: central_candidates_and_stability(runner, point, ref.affine),
        )
        candidates, qualities, raw_stability, diagnostics = output
        seconds_hotfix, output = elapsed(
            device, lambda: apply_center_failed_v1([raw_stability], [diagnostics])
        )
        repaired_stability, repaired_diagnostics, repaired_modalities = output
        seconds_fusion, output = elapsed(
            device,
            lambda: learned_fusion(
                fusion, candidates, qualities, point, ref, device=device,
                stability=repaired_stability[0],
            ),
        )
        probability, _ = output
        seconds_post, output = elapsed(device, lambda: postprocess(probability, point))
        _mask, failed = output
        total = seconds_load + seconds_sam + seconds_hotfix + seconds_fusion + seconds_post
        return {
            "load_and_normalize_four_modalities": seconds_load,
            "sam_candidates_and_24_perturbations": seconds_sam,
            "center_failed_hotfix": seconds_hotfix,
            "fusion_input_and_inference": seconds_fusion,
            "postprocess": seconds_post,
            "total_end_to_end": total,
            "operational_failure": bool(failed),
            "online_center_failed_modalities_repaired": int(repaired_modalities),
            "online_overall_perturbation_failure_rate": float(
                repaired_diagnostics[0]["overall_failure_rate"]
            ),
        }
    finally:
        runner.release()
        synchronize(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--case")
    parser.add_argument("--point-index", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=HERE / "timing_state5.json")
    args = parser.parse_args()
    if args.warmup < 0 or args.repetitions < 1:
        raise SystemExit("warmup must be non-negative and repetitions must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    selection_path = ROOT / "runs" / "metrics" / "prod_val_selection_lock.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("selected_state") != "state5":
        raise SystemExit("timing is defined only for locked selected State 5")
    if selection.get("test_results_seen") is not False:
        raise SystemExit("selection lock does not certify pre-test selection")

    manifest = json.loads((Path(MANIFEST_DIR) / "manifest_v1.json").read_text())
    case = args.case or manifest["split"]["val"][0]
    if case not in set(manifest["split"]["val"]):
        raise SystemExit("timing case must belong to locked validation")
    bank = json.loads((Path(MANIFEST_DIR) / "points_val.json").read_text())
    point = tuple(int(v) for v in bank[case]["points"][args.point_index]["ijk"])

    lora = ROOT / "runs" / "checkpoints" / "lora_main" / "lora_best.pt"
    full = ROOT / "runs" / "checkpoints" / "fusion_full_main" / "fusion_final.pt"
    hotfix_lock = HOTFIX / "HOTFIX_LOCK.json"
    for required in (lora, full, hotfix_lock):
        if not required.is_file():
            raise SystemExit(f"missing required artifact: {required}")

    predictor_load_start = time.perf_counter()
    predictor = load_video_predictor(args.device, weights_path=str(lora))
    synchronize(args.device)
    predictor_load_seconds = time.perf_counter() - predictor_load_start
    fusion_load_start = time.perf_counter()
    fusion, fusion_meta = load_fusion_checkpoint(str(full), args.device)
    synchronize(args.device)
    fusion_load_seconds = time.perf_counter() - fusion_load_start
    if not bool(fusion_meta.get("use_stability")):
        raise SystemExit("full checkpoint is not a State-5 fusion checkpoint")
    ref = nib.load(str(Path(BRATS_ROOT) / case / f"{case}_seg.nii.gz"))

    for _ in range(args.warmup):
        once(predictor, fusion, case, point, ref, args.device)
    rows = [once(predictor, fusion, case, point, ref, args.device)
            for _ in range(args.repetitions)]
    timing_keys = [key for key in rows[0] if key not in {
        "operational_failure", "online_center_failed_modalities_repaired",
        "online_overall_perturbation_failure_rate",
    }]
    result = {
        "artifact": "locked_state5_timing_v1",
        "scope": "one locked validation case, one positive point; repeated online State-5 inference",
        "case_id": case,
        "point_bank_index": args.point_index,
        "point_ijk": list(point),
        "selected_state": "state5",
        "execution_contract": {
            "candidate_execution": "shared axial embedding for each central prompt and its six perturbations; independent prompt outputs reset between calls",
            "stability_contract": "online center_failed_v1 repair before learned fusion",
            "repair_rule": REPAIR_RULE,
            "hotfix_id": HOTFIX_ID,
            "precision": "runtime default; SAM2 uses its configured inference precision",
            "cache_policy": "fresh CaseRunner per repetition; predictor and fusion checkpoint remain resident",
            "warmup_repetitions": args.warmup,
            "measured_repetitions": args.repetitions,
            "synchronization": "CUDA synchronized at every measurement boundary",
            "cold_warm_definition": "each measured repetition reloads and normalizes the four image volumes; model weights are loaded once before warmup",
        },
        "environment": {
            "cuda": torch.version.cuda,
        },
        "artifact_identity": {
            "lora_checkpoint": str(lora),
            "lora_sha256": sha256(lora),
            "full_fusion_checkpoint": str(full),
            "full_fusion_sha256": sha256(full),
            "selection_lock": str(selection_path),
            "selection_lock_sha256": sha256(selection_path),
            "hotfix_lock": str(hotfix_lock),
            "hotfix_lock_sha256": sha256(hotfix_lock),
        },
        "one_off_model_load_seconds": {
            "adapted_sam2": predictor_load_seconds,
            "full_fusion": fusion_load_seconds,
        },
        "seconds_mean": {key: float(np.mean([row[key] for row in rows])) for key in timing_keys},
        "seconds_std": {key: float(np.std([row[key] for row in rows], ddof=0)) for key in timing_keys},
        "per_repetition": rows,
    }
    atomic_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
