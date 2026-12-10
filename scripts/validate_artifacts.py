#!/usr/bin/env python3
"""Fail-closed validation of every artifact in the locked production chain.

This script never repairs or deletes an artifact.  A stage wrapper calls it
before consuming the previous stage and after producing its own outputs.  Use
``--deep`` for candidate/stability packets to scan every voxel for NaN/Inf.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paths import MANIFEST_DIR, MODALITIES, VIEWS  # noqa: E402
from sam21.fusion_inputs import (  # noqa: E402
    QUALITY_KEY, select_boundary_inner_indices)
from sam21.provenance import source_sha256  # noqa: E402
from sam21.evaluation import (EVALUATION_SCHEMA_VERSION, state_run_signature,  # noqa: E402
                              validate_locked_test_inputs)
from sam21.jitter import JITTER_LABELS, JITTER_SCHEMA_VERSION, named_offsets_mm
from sam21.stability import perturbation_offsets_mm  # noqa: E402
import stage_source_lock as SOURCE_LOCK  # noqa: E402

RUNS = ROOT / "runs"
PROD = RUNS / "production"
LORA = RUNS / "checkpoints" / "lora_main"
BASIC = RUNS / "checkpoints" / "fusion_basic_main"
FULL = RUNS / "checkpoints" / "fusion_full_main"
METRICS = RUNS / "metrics"
CAND = RUNS / "candidates"


def die(message: str) -> None:
    raise SystemExit("ARTIFACT VALIDATION FAILED: " + message)


def load_json(path: Path):
    if not path.is_file():
        die(f"missing {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        die(f"invalid JSON {path}: {exc}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_source_lock() -> dict:
    lock_path = PROD / "source_lock.json"
    saved = load_json(lock_path)
    # Compatibility is intentionally restricted to external Fusion launchers.
    # Producer stages still execute with the strict default branch below.
    if os.environ.get("SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT") == "1":
        return saved
    current = SOURCE_LOCK.identity()
    comparable = {key: saved.get(key) for key in
                  ("source_sha256", "sam21_local_source", "inputs",
                   "brats_nifti_inventory")}
    if comparable != current:
        die("source/data identity differs from production source lock")
    return saved


def _allow_fusion_source_drift() -> bool:
    return os.environ.get("SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT") == "1"


def check_runtime(path: Path) -> dict:
    locked_source = check_source_lock()["source_sha256"]
    record = load_json(path)
    if not record.get("source_sha256"):
        die(f"runtime provenance lacks source identity: {path}")
    if (not _allow_fusion_source_drift() and
            record.get("source_sha256") != locked_source):
        die(f"runtime provenance used another source tree: {path}")
    return record


def check_provenance_dir(path: Path, expected_count: int = 4) -> list[dict]:
    files = sorted(path.glob("*.json")) if path.is_dir() else []
    if len(files) != expected_count:
        die(f"{path}: expected {expected_count} provenance records, got {len(files)}")
    return [check_runtime(file) for file in files]


def locked():
    manifest = load_json(Path(MANIFEST_DIR) / "manifest_v1.json")
    banks = {split: load_json(Path(MANIFEST_DIR) / f"points_{split}.json")
             for split in ("train", "val", "test")}
    return manifest, banks


def check_manifest() -> None:
    manifest, banks = locked()
    expected = {"train": 876, "val": 125, "test": 250}
    sets = {}
    for split, count in expected.items():
        cases = manifest["split"][split]
        if len(cases) != count or len(set(cases)) != count:
            die(f"{split} is not a unique {count}-case split")
        if set(cases) != set(banks[split]):
            die(f"{split} point-bank coverage mismatch")
        sets[split] = set(cases)
        n_points = {"train": 20, "val": 2, "test": 10}[split]
        for case in cases:
            row = banks[split][case]
            points = row.get("points", [])
            if len(points) != n_points:
                die(f"{case}: expected {n_points} points")
            if any(p.get("type") not in ("boundary", "inner")
                   or p.get("subregion") not in ("ET", "NCR", "ED")
                   or len(p.get("ijk", [])) != 3 for p in points):
                die(f"{case}: malformed point metadata")
            if split == "test" and not 0 <= int(row.get("main_point_idx", -1)) < 10:
                die(f"{case}: invalid main_point_idx")
    if any(sets[a] & sets[b] for a, b in
           (("train", "val"), ("train", "test"), ("val", "test"))):
        die("split overlap")
    if len(manifest.get("earlystop_val", [])) != 40 or \
            not set(manifest["earlystop_val"]) <= sets["val"]:
        die("invalid 40-case early-stop subset")
    if len(manifest.get("multiprompt_test", [])) != 50 or \
            not set(manifest["multiprompt_test"]) <= sets["test"]:
        die("invalid 50-case multiprompt subset")


def check_lora() -> None:
    check_manifest()
    config = check_runtime(LORA / "lora_run_config.json")
    args = config.get("args", {})
    if int(config.get("world_size", -1)) != 4:
        die("LoRA was not run with four ranks")
    if args.get("train_limit") is not None or args.get("eval_cases") is not None:
        die("LoRA production run used a smoke limit")
    if int(args.get("epochs", -1)) != 12 or int(args.get("patience", -1)) != 2:
        die("LoRA epochs/patience differ from locked protocol")
    history = load_json(LORA / "lora_history.json")
    if not history or len(history) > 12:
        die("empty or overlong LoRA history")
    for row in history:
        if not np.isfinite([row["loss"], row["dice40"]]).all():
            die("non-finite LoRA history")
    best = LORA / "lora_best.pt"
    if not best.is_file():
        die("missing LoRA best checkpoint")
    ck = torch.load(best, map_location="cpu", weights_only=False)
    if ck.get("checkpoint_type") != "sam21_lora_adapted" or \
            int(ck.get("format_version", -1)) != 1 or "model" not in ck:
        die("invalid adapted LoRA checkpoint format")
    lora_meta = ck.get("lora", {})
    if lora_meta.get("scope") != "image_encoder_attention":
        die("LoRA checkpoint does not certify encoder-only attention scope")
    lora_keys = [key for key in ck["model"] if "lora_" in key]
    if not lora_keys:
        die("LoRA checkpoint has no low-rank parameters")
    if any(not key.startswith("image_encoder.") for key in lora_keys):
        die("LoRA checkpoint has low-rank parameters outside image_encoder")
    if not any(key.startswith("sam_mask_decoder") for key in ck["model"]):
        die("LoRA checkpoint has no decoder parameters")


def expected_indices(bank_row):
    return tuple(int(x) for x in select_boundary_inner_indices(bank_row))


def check_candidates(split: str, deep: bool) -> None:
    check_lora()
    manifest, banks = locked()
    root = CAND / f"prod_lora_{split}"
    cases = manifest["split"][split]
    if not root.is_dir():
        die(f"missing candidate root {root}")
    provenance = check_provenance_dir(root / "provenance")
    for record in provenance:
        weights = record.get("args", {}).get("weights")
        if not weights or Path(weights).resolve() != (LORA / "lora_best.pt").resolve():
            die(f"{root}: candidate provenance does not name production LoRA")
    expected_checkpoint_sha = sha256(LORA / "lora_best.pt")
    seen = 0
    for case in cases:
        expected = expected_indices(banks[split][case])
        case_dir = root / case
        actual = sorted(int(p.stem[1:]) for p in case_dir.glob("p*.npz")) \
            if case_dir.is_dir() else []
        if actual != sorted(expected):
            die(f"{case}: candidate indices {actual}, expected {expected}")
        for point_index in expected:
            path = case_dir / f"p{point_index:02d}.npz"
            try:
                with np.load(path, allow_pickle=False) as packet:
                    probs = packet["probs"]
                    quality = packet[QUALITY_KEY]
                    if int(packet["candidate_schema_version"]) != 3 or "artifact_identity" not in packet:
                        die(f"{path}: wrong candidate schema/identity")
                    try:
                        identity = json.loads(str(packet["artifact_identity"].item()))
                    except Exception as exc:
                        die(f"{path}: invalid candidate identity: {exc}")
                    expected_point = banks[split][case]["points"][point_index]
                    if (identity.get("case_id") != case or identity.get("split") != split or
                            int(identity.get("bank_index", -1)) != point_index or
                            tuple(identity.get("ijk", ())) != tuple(expected_point["ijk"]) or
                            identity.get("checkpoint_sha256") != expected_checkpoint_sha or
                            (not _allow_fusion_source_drift() and
                             identity.get("source_sha256") != check_source_lock()["source_sha256"])):
                        die(f"{path}: candidate identity mismatch")
                    if probs.shape[:2] != (4, 3) or quality.shape != (4, 3):
                        die(f"{path}: wrong tensor shape")
                    if tuple(map(int, packet["ijk"])) != tuple(
                            banks[split][case]["points"][point_index]["ijk"]):
                        die(f"{path}: point mismatch")
                    if int(packet["bank_index"]) != point_index:
                        die(f"{path}: bank index mismatch")
                    if list(packet["mods"]) != MODALITIES or \
                            list(packet["views"]) != VIEWS:
                        die(f"{path}: modality/view order mismatch")
                    if not np.isfinite(quality).all() or \
                            (deep and not np.isfinite(probs).all()):
                        die(f"{path}: NaN/Inf")
            except SystemExit:
                raise
            except Exception as exc:
                die(f"unreadable {path}: {exc}")
            seen += 1
    if seen != 2 * len(cases):
        die(f"candidate count {seen}, expected {2 * len(cases)}")


def check_stability(split: str, deep: bool) -> None:
    check_candidates(split, deep=False)
    manifest, banks = locked()
    root = CAND / f"prod_lora_{split}_stab"
    cases = manifest["split"][split]
    provenance = check_provenance_dir(root / "provenance")
    for record in provenance:
        checkpoint = record.get("args", {}).get("lora_ckpt")
        if not checkpoint or Path(checkpoint).resolve() != (LORA / "lora_best.pt").resolve():
            die(f"{root}: stability provenance does not name production LoRA")
    expected_checkpoint_sha = sha256(LORA / "lora_best.pt")
    seen = 0
    voxel_keys = ("mean", "var", "abs_dev", "entropy_center", "mask_agreement")
    for case in cases:
        expected = expected_indices(banks[split][case])
        case_dir = root / case
        actual = sorted(int(p.stem[1:]) for p in case_dir.glob("p*.npz")) \
            if case_dir.is_dir() else []
        if actual != sorted(expected):
            die(f"{case}: stability indices {actual}, expected {expected}")
        for point_index in expected:
            path = case_dir / f"p{point_index:02d}.npz"
            try:
                with np.load(path, allow_pickle=False) as packet:
                    if int(packet["stability_schema_version"]) != 3 or \
                            int(packet["bank_index"]) != point_index:
                        die(f"{path}: schema/index mismatch")
                    point = tuple(banks[split][case]["points"][point_index]["ijk"])
                    if tuple(map(int, packet["ijk"])) != point:
                        die(f"{path}: point mismatch")
                    if "artifact_identity" not in packet or "candidate_sha256" not in packet:
                        die(f"{path}: missing stability identity")
                    try:
                        identity = json.loads(str(packet["artifact_identity"].item()))
                    except Exception as exc:
                        die(f"{path}: malformed stability identity: {exc}")
                    candidate_path = CAND / f"prod_lora_{split}" / case / f"p{point_index:02d}.npz"
                    candidate_hash = sha256(candidate_path)
                    if (identity.get("case_id") != case or identity.get("split") != split or
                            int(identity.get("bank_index", -1)) != point_index or
                            tuple(identity.get("ijk", ())) != point or
                            (not _allow_fusion_source_drift() and
                             identity.get("source_sha256") != check_source_lock()["source_sha256"]) or
                            identity.get("checkpoint_sha256") != expected_checkpoint_sha or
                            identity.get("candidate_sha256") != candidate_hash or
                            str(packet["candidate_sha256"].item()) != candidate_hash):
                        die(f"{path}: stability identity mismatch")
                    for key, dtype in (("requested_offsets_mm", float), ("realized_offsets_mm", float),
                                       ("shifted_ijk", int), ("perturbation_clipped", bool),
                                       ("perturbation_collapsed_to_center", bool),
                                       ("perturbation_duplicate_shifted_ijk", bool)):
                        if key not in packet or np.asarray(packet[key]).shape[0] != 6:
                            die(f"{path}: missing six-way perturbation metadata {key}")
                    requested = np.asarray(packet["requested_offsets_mm"], float)
                    realized = np.asarray(packet["realized_offsets_mm"], float)
                    shifted = np.asarray(packet["shifted_ijk"], int)
                    collapsed = np.asarray(packet["perturbation_collapsed_to_center"], bool)
                    duplicate = np.asarray(packet["perturbation_duplicate_shifted_ijk"], bool)
                    if (requested.shape != (6, 3) or realized.shape != (6, 3) or shifted.shape != (6, 3) or
                            not np.isfinite(realized).all() or
                            not np.allclose(requested, perturbation_offsets_mm(), atol=1e-6)):
                        die(f"{path}: malformed perturbation geometry")
                    if not np.array_equal(collapsed, np.all(shifted == np.asarray(point), axis=1)):
                        die(f"{path}: collapsed perturbation metadata mismatch")
                    expected_duplicate = np.asarray([np.sum(np.all(shifted == v, axis=1)) > 1 for v in shifted])
                    if not np.array_equal(duplicate, expected_duplicate):
                        die(f"{path}: duplicate perturbation metadata mismatch")
                    overall = float(packet["g_overall_fail_rate"])
                    if not np.isfinite(overall) or not 0 <= overall <= 1:
                        die(f"{path}: invalid overall failure rate")
                    for modality in MODALITIES:
                        rate = float(packet[f"{modality}_fail_rate"])
                        rel = packet[f"{modality}_relative_volume_changes"]
                        if not 0 <= rate <= 1 or rel.shape != (6,) or \
                                not np.isfinite(rel).all():
                            die(f"{path}: invalid {modality} scalar features")
                        shapes = [packet[f"{modality}_{key}"].shape
                                  for key in voxel_keys]
                        if len(set(shapes)) != 1:
                            die(f"{path}: inconsistent voxel feature shapes")
                        if deep and any(not np.isfinite(
                                packet[f"{modality}_{key}"]).all()
                                        for key in voxel_keys):
                            die(f"{path}: NaN/Inf in voxel features")
            except SystemExit:
                raise
            except Exception as exc:
                die(f"unreadable {path}: {exc}")
            seen += 1
    if seen != 2 * len(cases):
        die(f"stability count {seen}, expected {2 * len(cases)}")


def check_fusion_dir(path: Path, version: str) -> None:
    final = path / "fusion_final.pt"
    selection = load_json(path / "fusion_selection.json")
    history = load_json(path / "fusion_history.json")
    config = check_runtime(path / "fusion_run_config.json")
    if len(history) != 12 or [row.get("stage") for row in history] != \
            [1] * 4 + [2] * 4 + [3] * 4:
        die(f"{version}: wrong three-stage history")
    if any(row.get("validation") is not None for row in history[:8]) or \
            any(row.get("validation") is None for row in history[8:]):
        die(f"{version}: validation did not occur only in stage 3")
    if selection.get("validation_is_full_split") is not True:
        die(f"{version}: checkpoint was not selected on full validation")
    if config.get("train_cases") != 876 or config.get("val_cases") != 125:
        die(f"{version}: limited fusion run")
    if not final.is_file():
        die(f"{version}: missing final checkpoint")
    ck = torch.load(final, map_location="cpu", weights_only=False)
    expected_stability = version == "full"
    if ck.get("version") != version or \
            bool(ck.get("use_stability")) != expected_stability or \
            "model" not in ck:
        die(f"{version}: checkpoint metadata mismatch")


def check_fusion(deep: bool) -> None:
    for split in ("train", "val"):
        check_stability(split, deep=deep)
    check_fusion_dir(BASIC, "basic")
    check_fusion_dir(FULL, "full")


def check_validation() -> None:
    check_fusion(deep=False)
    manifest, banks = locked()
    records = load_json(METRICS / "prod_val_all_records.json")
    summary = load_json(METRICS / "prod_val_summary.json")
    lock = load_json(METRICS / "prod_val_selection_lock.json")
    for index in range(4):
        check_runtime(METRICS / f"prod_val_part{index}_provenance.json")
    check_runtime(METRICS / "prod_val_finalize_provenance.json")
    expected_cases = manifest["split"]["val"]
    if set(records) != set(expected_cases) or summary.get("n_locked_cases") != 125:
        die("validation does not cover exactly 125 locked cases")
    for case in expected_cases:
        indices = list(expected_indices(banks["val"][case]))
        rows = records[case]
        if len(rows) != 2 or [r.get("point_bank_index") for r in rows] != indices:
            die(f"{case}: wrong validation prompt coverage")
        if any(set(("state3", "state4", "state5")) - set(r) for r in rows):
            die(f"{case}: missing validation state")
    if lock.get("selected_state") not in ("state3", "state4", "state5") or \
            lock.get("test_results_seen") is not False:
        die("invalid pre-test selection lock")
    if lock.get("records_sha256") != sha256(METRICS / "prod_val_all_records.json") or \
            lock.get("summary_sha256") != sha256(METRICS / "prod_val_summary.json"):
        die("selection lock hashes do not match validation artifacts")


def _check_one_test_state(state: str, tag: str, manifest: dict, banks: dict,
                          lock: dict, lock_path: Path) -> tuple[dict, dict]:
    """Validate one exact-coverage primary/reference test arm."""
    for index in range(4):
        check_runtime(METRICS / f"{tag}_part{index}_provenance.json")
    check_runtime(METRICS / f"{tag}_finalize_provenance.json")
    records = load_json(METRICS / f"{tag}_all_records.json")
    summary = load_json(METRICS / f"{tag}_summary.json")
    expected = manifest["split"]["test"]
    if set(records) != set(expected):
        die(f"{tag}: exact case coverage mismatch")
    manifest_path = Path(MANIFEST_DIR) / "manifest_v1.json"
    points_path = Path(MANIFEST_DIR) / "points_test.json"
    manifest_hash, points_hash = validate_locked_test_inputs(
        lock, str(manifest_path), str(points_path))
    signature = state_run_signature(str(lock_path), lock, manifest_hash,
                                    points_hash, state)
    for case in expected:
        row = records[case]
        if int(row.get("point_bank_index", -1)) != int(
                banks["test"][case]["main_point_idx"]):
            die(f"{tag}: {case} has wrong main test point")
        if int(row.get("evaluation_schema_version", -1)) != \
                EVALUATION_SCHEMA_VERSION or not np.isfinite(
                    float(row.get("dice", np.nan))):
            die(f"{tag}: {case} has invalid evaluation record")
        if row.get("run_signature") != signature:
            die(f"{tag}: {case} has the wrong locked-state signature")
    if summary.get("kind") != "test" or summary.get("method_state") != state or \
            summary.get("run_signature") != signature:
        die(f"{tag}: final summary mismatch")
    return records, summary


def check_test_family() -> None:
    """Require selected test and all pre-registered paired reference arms."""
    check_validation()
    manifest, banks = locked()
    lock_path = METRICS / "prod_val_selection_lock.json"
    lock = load_json(lock_path)
    selected = lock["selected_state"]
    state_tags = {
        "state2": "prod_test_state2",
        "state3": "prod_test" if selected == "state3" else "prod_test_state3",
        "state4": "prod_test" if selected == "state4" else "prod_test_state4",
    }
    if selected == "state5":
        state_tags["state5"] = "prod_test"
    summaries = {}
    for state, tag in state_tags.items():
        _, summaries[state] = _check_one_test_state(
            state, tag, manifest, banks, lock, lock_path)
    selected_summary = summaries[selected]
    paired = selected_summary.get("paired_patient_wilcoxon")
    expected_keys = {
        "selected_vs_frozen_simple": "state2",
        "selected_vs_adapted_simple": "state3",
        "selected_vs_adapted_learned_basic": "state4",
    }
    if not isinstance(paired, dict) or set(paired) != set(expected_keys):
        die("selected test lacks the three pre-specified paired comparisons")
    for key, reference_state in expected_keys.items():
        row = paired[key]
        if row.get("selected_method_state") != selected or \
                row.get("reference_method_state") != reference_state:
            die(f"paired comparison identity mismatch: {key}")
        if reference_state == selected:
            if row.get("status") != "not_applicable_self_comparison":
                die(f"self comparison must be marked N/A: {key}")
        else:
            if row.get("status") != "computed" or \
                    row.get("alternative") != "two-sided" or \
                    int(row.get("n", -1)) != len(manifest["split"]["test"]):
                die(f"invalid paired comparison: {key}")


def check_finalized(kind: str) -> None:
    if kind == "test":
        check_test_family()
        return
    check_validation()
    manifest, banks = locked()
    tag = "prod_sensitivity"
    part_stem = "prod_sensitivity_part"
    for index in range(4):
        check_runtime(METRICS / f"{part_stem}{index}_provenance.json")
    check_runtime(METRICS / f"{tag}_finalize_provenance.json")
    records = load_json(METRICS / f"{tag}_all_records.json")
    summary = load_json(METRICS / f"{tag}_summary.json")
    expected = manifest["multiprompt_test"]
    if set(records) != set(expected):
        die(f"{kind}: exact case coverage mismatch")
    signatures = set()
    for case in expected:
        rows = records[case]
        if len(rows) != 10 or [r.get("point_index") for r in rows] != list(range(10)):
            die(f"{case}: wrong sensitivity point coverage")
        for row in rows:
            if int(row.get("evaluation_schema_version", -1)) != EVALUATION_SCHEMA_VERSION or \
                    not np.isfinite(float(row.get("dice", np.nan))):
                die(f"{case}: invalid evaluation record")
            signatures.add(row.get("run_signature"))
    if None in signatures or len(signatures) != 1:
        die(f"{kind}: shard signatures differ")
    if summary.get("kind") != kind or summary.get("run_signature") != next(iter(signatures)):
        die(f"{kind}: final summary mismatch")


def check_jitter() -> None:
    """Validate the independent full-method ±2 mm analysis, not fusion internals."""
    check_finalized("test")
    manifest, banks = locked()
    for index in range(4):
        check_runtime(METRICS / f"prod_jitter_part{index}_provenance.json")
    check_runtime(METRICS / "prod_jitter_finalize_provenance.json")
    records = load_json(METRICS / "prod_jitter_all_records.json")
    summary = load_json(METRICS / "prod_jitter_summary.json")
    expected = manifest["split"]["test"]
    if set(records) != set(expected) or summary.get("n_complete_cases") != len(expected):
        die("jitter: exact test-case coverage mismatch")
    offsets = dict(named_offsets_mm())
    signatures = set()
    for case in expected:
        rec = records[case]
        mi = int(banks["test"][case]["main_point_idx"])
        point = banks["test"][case]["points"][mi]["ijk"]
        if rec.get("jitter_schema_version") != JITTER_SCHEMA_VERSION or \
                int(rec.get("point_bank_index", -1)) != mi or \
                rec.get("central_point_ijk") != point:
            die(f"{case}: invalid jitter central identity")
        rows = rec.get("shifts")
        if not isinstance(rows, list) or [x.get("label") for x in rows] != list(JITTER_LABELS):
            die(f"{case}: expected six ordered jitter directions")
        for row in rows:
            if row.get("world_offset_mm") != list(offsets[row["label"]]):
                die(f"{case}: invalid requested physical jitter offset")
            realized = row.get("realized_offset_mm")
            shifted = row.get("point_ijk")
            if (not isinstance(realized, list) or len(realized) != 3 or
                    not np.isfinite(np.asarray(realized, float)).all() or
                    not isinstance(shifted, list) or len(shifted) != 3 or
                    not isinstance(row.get("perturbation_clipped"), bool)):
                die(f"{case}: missing realized jitter displacement/clipping metadata")
            if not isinstance(row.get("shifted_point_outside_original_target"), bool):
                die(f"{case}: missing post-hoc GT exit diagnostic")
            for key in ("dice", "mask_dice_vs_central", "volume_delta_ml_vs_central"):
                if not np.isfinite(float(row.get(key, np.nan))):
                    die(f"{case}: nonfinite jitter {key}")
        signatures.add(rec.get("run_signature"))
    if None in signatures or len(signatures) != 1 or \
            summary.get("run_signature") != next(iter(signatures)) or \
            summary.get("kind") != "jitter":
        die("jitter: final signature/summary mismatch")


def check_private() -> None:
    check_validation()
    root = RUNS / "predictions" / "sub01_locked"
    check_runtime(root / "runtime_provenance.json")
    report = load_json(root / "sub01_report.json")
    selected = load_json(METRICS / "prod_val_selection_lock.json")["selected_state"]
    if report.get("selected_state") != selected:
        die("private report used a different selected state")
    if set(report.get("records", {})) != {"frozen_simple", "final_selected"}:
        die("private report lacks both blinded arms")
    if len(report["records"]["frozen_simple"]) != 1 or \
            len(report["records"]["final_selected"]) != 13:
        die("private report has wrong position count")
    mapping = load_json(root / "blind_mapping_seed42.json")
    if set(mapping.get("files", {})) != {"A", "B"}:
        die("private blind package is incomplete")
    for item in mapping["files"].values():
        path = Path(item["path"])
        if not path.is_file() or sha256(path) != item["sha256"]:
            die("private blind output hash mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=(
        "manifest", "lora", "candidates-train", "candidates-val",
        "stability-train", "stability-val", "fusion", "validation",
        "test", "jitter", "sensitivity", "private", "all"))
    parser.add_argument("--deep", action="store_true",
                        help="scan every saved voxel for NaN/Inf")
    args = parser.parse_args()
    dispatch = {
        "manifest": check_manifest,
        "lora": check_lora,
        "candidates-train": lambda: check_candidates("train", args.deep),
        "candidates-val": lambda: check_candidates("val", args.deep),
        "stability-train": lambda: check_stability("train", args.deep),
        "stability-val": lambda: check_stability("val", args.deep),
        "fusion": lambda: check_fusion(args.deep),
        "validation": check_validation,
        "test": lambda: check_finalized("test"),
        "jitter": check_jitter,
        "sensitivity": lambda: check_finalized("sensitivity"),
        "private": check_private,
    }
    if args.stage == "all":
        for stage in ("manifest", "lora", "candidates-train",
                      "candidates-val", "stability-train", "stability-val",
                      "fusion", "validation", "test", "jitter", "sensitivity",
                      "private"):
            dispatch[stage]()
    else:
        dispatch[args.stage]()
    print(f"ARTIFACT VALIDATION PASS: {args.stage}")


if __name__ == "__main__":
    main()
