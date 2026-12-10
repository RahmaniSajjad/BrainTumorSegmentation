#!/usr/bin/env python3
"""Generate online axial perturbation statistics for learned fusion."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from paths import ROOT, BRATS_ROOT, MANIFEST_DIR, CANDIDATES, MODALITIES
from sam21.core import load_video_predictor
from sam21.runner import CaseRunner
from sam21.fusion_inputs import (load_candidate_npz, load_stability,
                                 select_boundary_inner_indices)
from sam21.stability import (N_PERTURB, perturbation_offsets_mm, shifted_ijk,
                             realized_perturbation, operational_failure, ModalityStabilityAccumulator)
from sam21.provenance import write_runtime_record, file_sha256, source_sha256


def _valid_packet(path, expected_point, expected_bank_index, *, candidate_sha,
                  checkpoint_sha, source_hash, case, split):
    """Cache validity requires exact point, candidate, checkpoint and source identity."""
    try:
        packet = load_stability(path, expected_bank_index=expected_bank_index,
                                expected_point=expected_point)
        with np.load(path, allow_pickle=False) as raw:
            if int(raw["stability_schema_version"]) != 3:
                return False
            identity = json.loads(str(raw["artifact_identity"].item()))
            return (str(raw["candidate_sha256"].item()) == candidate_sha and
                    identity == {"case_id": case, "split": split,
                                 "bank_index": int(expected_bank_index),
                                 "ijk": [int(x) for x in expected_point],
                                 "checkpoint_sha256": checkpoint_sha,
                                 "source_sha256": source_hash,
                                 "candidate_sha256": candidate_sha} and
                    len({packet[m]["mean"].shape for m in MODALITIES}) == 1)
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True)
    ap.add_argument("--lora-ckpt", required=True)
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--cases", default=None)
    ap.add_argument("--cand-tag", default="lora")
    ap.add_argument("--n-points", type=int, default=2)
    args = ap.parse_args()

    checkpoint_sha = file_sha256(args.lora_ckpt)
    if checkpoint_sha is None:
        raise SystemExit(f"cannot hash checkpoint: {args.lora_ckpt}")
    source_hash = source_sha256(ROOT)
    predictor = load_video_predictor(args.device, weights_path=args.lora_ckpt)
    manifest = json.load(open(os.path.join(MANIFEST_DIR, "manifest_v1.json")))
    cases = json.load(open(args.cases)) if args.cases else manifest["split"][args.split]
    bank = json.load(open(os.path.join(MANIFEST_DIR, f"points_{args.split}.json")))
    cand_root = os.path.join(CANDIDATES, f"{args.cand_tag}_{args.split}")
    stab_root = os.path.join(CANDIDATES, f"{args.cand_tag}_{args.split}_stab")
    os.makedirs(stab_root, exist_ok=True)
    provenance_name = os.path.splitext(os.path.basename(args.cases))[0] if args.cases else "all"
    provenance_name += "_" + args.device.replace(":", "-")
    write_runtime_record(
        os.path.join(stab_root, "provenance", provenance_name + ".json"),
        ROOT, args=args,
        extra={"artifact": "stability_packets", "stability_schema_version": 3,
               "perturbations_per_modality": N_PERTURB})

    for ci, case in enumerate(cases):
        case_dir = os.path.join(stab_root, case)
        os.makedirs(case_dir, exist_ok=True)
        idx_path = os.path.join(case_dir, "done.json")
        try:
            done = set(json.load(open(idx_path)))
        except Exception:
            done = set()
        if args.split in ("train", "val") and args.n_points == 2:
            point_indices = list(select_boundary_inner_indices(bank[case]))
        else:
            point_indices = list(range(min(args.n_points, len(bank[case]["points"]))))
        valid_done = set()
        for pi in done:
            if pi not in point_indices:
                continue
            candidate_path = os.path.join(cand_root, case, f"p{pi:02d}.npz")
            candidate_sha = file_sha256(candidate_path)
            if candidate_sha and _valid_packet(
                    os.path.join(case_dir, f"p{pi:02d}.npz"),
                    tuple(int(x) for x in bank[case]["points"][pi]["ijk"]), pi,
                    candidate_sha=candidate_sha, checkpoint_sha=checkpoint_sha,
                    source_hash=source_hash, case=case, split=args.split):
                valid_done.add(pi)
        done = valid_done
        todo = [pi for pi in point_indices if pi not in done]
        if not todo:
            continue

        ref = nib.load(os.path.join(BRATS_ROOT, case,
                                    f"{case}_{MODALITIES[0]}.nii.gz"))
        affine, shape = ref.affine, ref.shape
        point_map = {pi: tuple(int(x) for x in bank[case]["points"][pi]["ijk"])
                     for pi in todo}
        perturbation_meta = {pi: [realized_perturbation(point_map[pi], affine, delta, shape)
                                  for delta in perturbation_offsets_mm()]
                             for pi in todo}
        shifted_map = {pi: [item["ijk"] for item in perturbation_meta[pi]] for pi in todo}
        duplicate_map = {pi: [shifted_map[pi].count(point) > 1 for point in shifted_map[pi]]
                         for pi in todo}
        flat_shifted = [point for pi in todo for point in shifted_map[pi]]
        # One axial embedding per modality and case, reused across every
        # selected central point's six perturbations.
        runner = CaseRunner(predictor, os.path.join(BRATS_ROOT, case), case,
                            modalities=MODALITIES, views=["axial"])
        runner.load()
        shifted_candidates = runner.run_prompts(flat_shifted,
                                                 modalities=MODALITIES,
                                                 views=["axial"])
        runner.release()

        for point_number, pi in enumerate(todo):
            point = point_map[pi]
            started = time.time()
            candidate_path = os.path.join(cand_root, case, f"p{pi:02d}.npz")
            cands, _qualities, stored_point = load_candidate_npz(candidate_path, expected_bank_index=pi)
            if stored_point != point:
                raise ValueError(f"candidate point mismatch: {case} p{pi}")
            with np.load(candidate_path, allow_pickle=False) as candidate_packet:
                if int(candidate_packet["candidate_schema_version"]) != 3:
                    raise ValueError(f"candidate is not schema-3: {candidate_path}")
                candidate_identity = str(candidate_packet["artifact_identity"].item())
                candidate_sha = file_sha256(candidate_path)

            accumulators = {}
            offset = point_number * N_PERTURB
            for modality in MODALITIES:
                center = cands[modality]["axial"]
                acc = ModalityStabilityAccumulator(shape)
                acc.add_center(center, operational_failure(center, point))
                for local_index, shifted in enumerate(shifted_map[pi]):
                    volume = shifted_candidates[offset + local_index][modality]["axial"]
                    acc.add_perturbation(volume,
                                         operational_failure(volume, shifted))
                accumulators[modality] = acc

            output = {"stability_schema_version": np.asarray(3, np.int16),
                      "bank_index": np.asarray(pi, np.int16),
                      "ijk": np.asarray(point, np.int16),
                      "candidate_sha256": np.asarray(candidate_sha),
                      "candidate_identity": np.asarray(candidate_identity),
                      "requested_offsets_mm": np.asarray(perturbation_offsets_mm(), np.float32),
                      "realized_offsets_mm": np.asarray([x["realized_mm"] for x in perturbation_meta[pi]], np.float32),
                      "shifted_ijk": np.asarray([x["ijk"] for x in perturbation_meta[pi]], np.int16),
                      "perturbation_clipped": np.asarray([x["clipped"] for x in perturbation_meta[pi]], np.bool_),
                      "perturbation_collapsed_to_center": np.asarray([x["collapsed_to_center"] for x in perturbation_meta[pi]], np.bool_),
                      "perturbation_duplicate_shifted_ijk": np.asarray(duplicate_map[pi], np.bool_),
                      "artifact_identity": np.asarray(json.dumps({
                          "case_id": case, "split": args.split, "bank_index": int(pi),
                          "ijk": [int(x) for x in point], "checkpoint_sha256": checkpoint_sha,
                          "source_sha256": source_hash, "candidate_sha256": candidate_sha,
                      }, sort_keys=True))}
            total_fail = 0
            for modality, acc in accumulators.items():
                features = acc.features()
                for key in ("mean", "var", "abs_dev", "entropy_center",
                            "mask_agreement"):
                    output[f"{modality}_{key}"] = features[key].astype(np.float32)
                output[f"{modality}_fail_rate"] = np.asarray(features["fail_rate"], np.float32)
                output[f"{modality}_relative_volume_changes"] = features[
                    "relative_volume_changes"].astype(np.float32)
                output[f"{modality}_center_failed"] = np.asarray(
                    features["center_failed"], np.bool_)
                total_fail += acc.n_fail
            overall = total_fail / (N_PERTURB * len(MODALITIES))
            output["g_overall_fail_rate"] = np.asarray(overall, np.float32)

            destination = os.path.join(case_dir, f"p{pi:02d}.npz")
            np.savez_compressed(destination + ".tmp.npz", **output)
            os.replace(destination + ".tmp.npz", destination)
            done.add(pi)
            with open(idx_path, "w") as handle:
                json.dump(sorted(done), handle)
                handle.flush()
                os.fsync(handle.fileno())
            print(f"[stab] {ci + 1}/{len(cases)} {case} p{pi}: "
                  f"overall_fail={overall:.3f} ({time.time() - started:.0f}s)",
                  flush=True)
    print("[stab] DONE", flush=True)


if __name__ == "__main__":
    main()
