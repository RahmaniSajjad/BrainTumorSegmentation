"""Shared, read-only inference helpers for the locked evaluation drivers.

The helpers in this module deliberately keep evaluation policy out of the
training code.  In particular, a ``fusion`` run always uses the adapted SAM
checkpoint and the learned fusion checkpoint; a full fusion checkpoint also
creates the six axial perturbations per modality required by the protocol.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

import nibabel as nib
import numpy as np
import torch

from paths import MODALITIES, VIEWS
from sam21.fusion import HierarchicalFusion
from sam21.stability import (ModalityStabilityAccumulator,
                             operational_failure, perturbation_offsets_mm,
                             shifted_ijk)


EVALUATION_SCHEMA_VERSION = 4


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_fusion_checkpoint(path: str, device: str):
    """Load a learned-fusion checkpoint and return a locked eval model."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"fusion checkpoint not found: {path}")
    ck = torch.load(path, map_location=device, weights_only=False)
    if "model" not in ck or "use_stability" not in ck:
        raise ValueError("fusion checkpoint lacks model/use_stability metadata")
    net = HierarchicalFusion(use_stability=bool(ck["use_stability"]))
    net.load_state_dict(ck["model"], strict=True)
    net.to(device).eval()
    return net, ck


def _build_inputs(cands: dict, qualities: dict, point_ijk: tuple, ref_nii,
                  stability: dict | None):
    """Use the exact candidate/stability feature contract used by training."""
    from sam21.fusion_inputs import build_inputs
    return build_inputs(cands, qualities, point_ijk, ref_nii, stability)


def _to_device(s1: dict, s2: np.ndarray, device: str):
    s1_t = {m: torch.from_numpy(np.asarray(x, dtype=np.float32))[None].to(device)
            for m, x in s1.items()}
    s2_t = torch.from_numpy(np.asarray(s2, dtype=np.float32))[None].to(device)
    return s1_t, s2_t


def make_stability_many(runner, central_cands_list: list[dict],
                        points_ijk: list[tuple], affine: np.ndarray):
    """Build stability packets for many prompts with one embedding pass/view.

    For each modality, all ``6 * N`` axial shifted prompts are grouped in one
    ``CaseRunner.run_prompts`` call.  Prompts remain independent because the
    runner resets tracking state between them.
    """
    if len(central_cands_list) != len(points_ijk) or not points_ijk:
        raise ValueError("central candidates and non-empty point list must align")
    shape = tuple(next(iter(central_cands_list[0].values()))["axial"].shape)
    shifted_by_prompt = [
        [shifted_ijk(point, affine, delta, shape)
         for delta in perturbation_offsets_mm()]
        for point in points_ijk]
    accumulators = []
    diagnostics = []
    for cands, point, shifted in zip(central_cands_list, points_ijk,
                                     shifted_by_prompt):
        by_modality = {}
        diag = {"shifted_ijk": [list(p) for p in shifted], "modalities": {}}
        for modality in MODALITIES:
            center = np.asarray(cands[modality]["axial"], dtype=np.float32)
            acc = ModalityStabilityAccumulator(shape)
            acc.add_center(center, bool(operational_failure(center, point)))
            by_modality[modality] = acc
        accumulators.append(by_modality)
        diagnostics.append(diag)

    for modality in MODALITIES:
        flat_points = [point for shifted in shifted_by_prompt for point in shifted]
        outputs = runner.run_prompts(flat_points, modalities=[modality],
                                     views=["axial"], return_quality=False)
        offset = 0
        for prompt_index, shifted in enumerate(shifted_by_prompt):
            acc = accumulators[prompt_index][modality]
            failures = []
            for point in shifted:
                cand = outputs[offset][modality]["axial"]
                offset += 1
                failed = bool(operational_failure(cand, point))
                failures.append(failed)
                acc.add_perturbation(cand, failed)
            diagnostics[prompt_index]["modalities"][modality] = {
                "n_failure": acc.n_fail,
                "failure_rate": float(acc.n_fail / 6.0),
                "center_failed": bool(acc.center_failed),
                "failures": failures,
                "relative_volume_changes": acc.features()[
                    "relative_volume_changes"].tolist(),
            }
        del outputs

    bundles = []
    for prompt_index, by_modality in enumerate(accumulators):
        bundle = {}
        total_fail = 0
        for modality, acc in by_modality.items():
            features = acc.features()
            bundle[modality] = {k: features[k] for k in
                                ("mean", "var", "abs_dev", "entropy_center",
                                 "mask_agreement", "fail_rate",
                                 "relative_volume_changes")}
            total_fail += acc.n_fail
        overall = float(total_fail / 24.0)
        bundle["global"] = {"overall_fail_rate": overall}
        diagnostics[prompt_index]["overall_failure_rate"] = overall
        bundles.append(bundle)
    return bundles, diagnostics


def make_stability(runner, central_cands: dict, point_ijk: tuple,
                   affine: np.ndarray) -> tuple[dict, dict]:
    """Single-prompt wrapper around the grouped stability implementation."""
    bundles, diagnostics = make_stability_many(
        runner, [central_cands], [point_ijk], affine)
    return bundles[0], diagnostics[0]

def learned_fusion(net, cands: dict, qualities: dict, point_ijk: tuple, ref_nii,
                   runner=None, device: str = "cuda:0",
                   stability: dict | None = None):
    """Run learned fusion with online or precomputed stability.

    Public/private deployment supplies ``runner`` and computes perturbations
    online.  Validation/training audits may supply the locked precomputed
    stability packet, avoiding any SAM rerun.
    """
    diagnostics = None
    if bool(net.use_stability):
        if stability is None:
            if runner is None:
                raise ValueError(
                    "full fusion requires a CaseRunner or precomputed stability")
            stability, diagnostics = make_stability(
                runner, cands, point_ijk, ref_nii.affine)
    elif stability is not None:
        raise ValueError("basic fusion must not receive stability features")
    s1_np, s2_np = _build_inputs(
        cands, qualities, point_ijk, ref_nii, stability)
    s1_t, s2_t = _to_device(s1_np, s2_np, device)
    with torch.inference_mode():
        out = net(s1_t, s2_t)
        prob = out["prob_final"][0, 0].float().cpu().numpy()
    return prob, diagnostics



def validate_selection_lock(lock_path: str, requested_state: str,
                            lora_ckpt: str | None = None,
                            fusion_ckpt: str | None = None,
                            use_stability: bool | None = None,
                            allow_nonselected: bool = False) -> tuple[dict, str]:
    """Verify that test/private inference uses the pre-test validation lock."""
    if not lock_path or not os.path.isfile(lock_path):
        raise FileNotFoundError(f"selection lock not found: {lock_path}")
    with open(lock_path, encoding="utf-8") as handle:
        lock = __import__("json").load(handle)
    if lock.get("test_results_seen") is not False:
        raise ValueError("selection lock does not certify pre-test creation")
    if requested_state == "frozen":
        method_state = "state2"
    elif requested_state == "lora":
        method_state = "state3"
    elif requested_state == "fusion":
        method_state = "state5" if bool(use_stability) else "state4"
    else:
        raise ValueError(f"unknown requested state: {requested_state}")
    selected = lock.get("selected_state")
    if method_state != selected and not allow_nonselected:
        raise ValueError(
            f"requested {method_state}, but validation lock selected {selected}")

    hashes = lock.get("all_checkpoint_hashes", {})
    if requested_state in ("lora", "fusion"):
        if not lora_ckpt or sha256(lora_ckpt) != hashes.get("lora"):
            raise ValueError("LoRA checkpoint does not match selection lock")
    if requested_state == "fusion":
        key = "fusion_full" if bool(use_stability) else "fusion_basic"
        if not fusion_ckpt or sha256(fusion_ckpt) != hashes.get(key):
            raise ValueError(f"{key} checkpoint does not match selection lock")
    return lock, method_state


def validate_locked_test_inputs(lock: dict, manifest_path: str,
                                points_path: str) -> tuple[str, str]:
    """Bind post-validation evaluation to the pre-test manifest artifacts."""
    manifest_hash = sha256(manifest_path)
    points_hash = sha256(points_path)
    if lock.get("manifest_sha256") != manifest_hash:
        raise ValueError("current manifest does not match selection lock")
    if lock.get("test_points_sha256") != points_hash:
        raise ValueError("current test point bank does not match selection lock")
    return manifest_hash, points_hash


def evaluation_run_signature(lock_path: str, method_state: str,
                             manifest_sha256: str, points_sha256: str,
                             lora_sha256: str | None = None,
                             fusion_sha256: str | None = None) -> str:
    """Return a canonical identity for a resumable evaluation shard."""
    payload = {
        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
        "selection_lock_sha256": sha256(lock_path),
        "method_state": method_state,
        "manifest_sha256": manifest_sha256,
        "points_sha256": points_sha256,
        "lora_sha256": lora_sha256,
        "fusion_sha256": fusion_sha256,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def state_run_signature(lock_path: str, lock: dict, manifest_sha256: str,
                        points_sha256: str, state: str) -> str:
    """Compute the locked identity of one pre-specified ladder state.

    The validation lock binds hashes for every state that may be reported on
    test. This permits post-lock paired ablations without allowing any
    checkpoint or test-input substitution. It does not select a state.
    """
    hashes = lock.get("all_checkpoint_hashes", {})
    if state == "state2":
        return evaluation_run_signature(
            lock_path, state, manifest_sha256, points_sha256)
    if state == "state3":
        return evaluation_run_signature(
            lock_path, state, manifest_sha256, points_sha256,
            lora_sha256=hashes.get("lora"))
    if state == "state4":
        return evaluation_run_signature(
            lock_path, state, manifest_sha256, points_sha256,
            lora_sha256=hashes.get("lora"),
            fusion_sha256=hashes.get("fusion_basic"))
    if state == "state5":
        return evaluation_run_signature(
            lock_path, state, manifest_sha256, points_sha256,
            lora_sha256=hashes.get("lora"),
            fusion_sha256=hashes.get("fusion_full"))
    raise ValueError(f"unsupported ladder state: {state}")


def selected_run_signature(lock_path: str, lock: dict, manifest_sha256: str,
                           points_sha256: str) -> str:
    """Compute the primary test signature certified by ``lock``."""
    return state_run_signature(lock_path, lock, manifest_sha256, points_sha256,
                               str(lock.get("selected_state")))


def reset_peak_memory(device: str):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def memory_snapshot(device: str) -> dict:
    if not (str(device).startswith("cuda") and torch.cuda.is_available()):
        return {"gpu_peak_allocated_bytes": None, "gpu_peak_reserved_bytes": None}
    torch.cuda.synchronize(device)
    return {
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
