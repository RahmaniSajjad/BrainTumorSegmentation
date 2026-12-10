#!/usr/bin/env python3
"""Verify every headline number against the frozen artifacts.

This is the repository's equivalent of a results lock. It reads only
``artifacts/`` and checks:

* the split, the point banks and their SHA-256 against ``source_lock.json``;
* the validation, test, fallback, robustness, timing, candidate and fusion-weight
  values reported in the manuscript;
* the presence of the release files.

Exit code 0 means every check passed. A failure names the item, the expected
value and the value found. No GPU, no data set, no network.

    python3 scripts/verify_results.py
    python3 scripts/verify_results.py -v
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ART = REPO / "artifacts"

FAILURES: list[str] = []
CHECKS = 0
VERBOSE = False


def load(rel: str):
    with open(ART / rel, encoding="utf-8") as handle:
        return json.load(handle)


def close(actual: float, expected: float, tol: float) -> bool:
    return abs(float(actual) - float(expected)) <= tol


def check(name: str, actual, expected, tol: float = 5e-4) -> None:
    global CHECKS
    CHECKS += 1
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        ok = close(actual, expected, tol)
    else:
        ok = actual == expected
    if not ok:
        FAILURES.append(f"{name}: expected {expected!r}, found {actual!r}")
        print(f"FAIL  {name}: expected {expected!r}, found {actual!r}")
    elif VERBOSE:
        print(f"ok    {name}: {actual!r}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# 1. split, point banks and provenance
# --------------------------------------------------------------------------- #
def verify_manifest() -> None:
    manifest = load("manifest/manifest_v1.json")
    check("manifest version", manifest["version"], 1)
    check("manifest seed", manifest["seed"], 42)
    check("manifest n_cases", manifest["n_cases"], 1251)

    split = manifest["split"]
    sizes = {key: len(value) for key, value in split.items()}
    check("split train", sizes["train"], 876)
    check("split val", sizes["val"], 125)
    check("split test", sizes["test"], 250)

    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
    check("no train/val overlap", bool(train & val), False)
    check("no train/test overlap", bool(train & test), False)
    check("no val/test overlap", bool(val & test), False)
    check("split is a partition of 1251", len(train | val | test), 1251)

    check("early-stopping subset", len(manifest["earlystop_val"]), 40)
    check("multi-prompt subset", len(manifest["multiprompt_test"]), 50)
    check("multi-prompt subset is test", set(manifest["multiprompt_test"]) <= test, True)

    banks = {
        "train": (load("manifest/points_train.json"), 20),
        "val": (load("manifest/points_val.json"), 2),
        "test": (load("manifest/points_test.json"), 10),
    }
    for key, (bank, expected_per_case) in banks.items():
        check(f"point bank {key} cases", len(bank), sizes[key])
        wrong = [case for case, entry in bank.items() if len(entry["points"]) != expected_per_case]
        check(f"point bank {key} points per case", wrong, [])
        check(f"point bank {key} covers the split", set(bank) == set(split[key]), True)

    lock = load("production/source_lock.json")
    for key, rel in [
        ("manifest", "manifest/manifest_v1.json"),
        ("points_train", "manifest/points_train.json"),
        ("points_val", "manifest/points_val.json"),
        ("points_test", "manifest/points_test.json"),
    ]:
        check(f"sha256 {key}", sha256(ART / rel), lock["inputs"][key]["sha256"])
    check("source_lock source hash", len(lock["source_sha256"]), 64)
    check("sam2 commit", lock["sam21_local_source"]["git_commit"],
          "2b90b9f5ceec907a1c18123530e92e794ad901a4")


# --------------------------------------------------------------------------- #
# 2. validation
# --------------------------------------------------------------------------- #
def verify_validation() -> None:
    states = load("metrics/prod_val_summary.json")["states"]
    expected = {
        "state2": (0.188, None, 0.000),
        "state3": (0.879, 6.32, 0.000),
        "state4": (0.875, 5.16, 0.012),
        "state5": (0.880, 5.31, 0.008),
    }
    for key, (dice, hd95, failure) in expected.items():
        state = states[key]
        check(f"val {key} dice", state["patient_mean_dice"], dice, 1e-3)
        if hd95 is not None:
            check(f"val {key} hd95", state["patient_mean_hd95_successful"], hd95, 1e-2)
        check(f"val {key} failure rate", state["prompt_failure_rate"], failure, 1e-3)


# --------------------------------------------------------------------------- #
# 3. test and fallback chain
# --------------------------------------------------------------------------- #
def verify_test() -> None:
    summaries = {
        2: load("metrics/prod_test_state2_summary.json"),
        3: load("metrics/prod_test_state3_summary.json"),
        4: load("metrics/prod_test_state4_summary.json"),
        5: load("metrics/prod_test_summary.json"),
    }
    expected = {
        2: (0.219, 0.147, 0.910, 0.221, 828.88, 68.78, 0.121, 0.000),
        3: (0.881, 0.804, 0.876, 0.911, 29.76, 5.97, 0.859, 0.004),
        4: (0.863, 0.792, 0.866, 0.909, 26.92, 5.46, 0.880, 0.028),
        5: (0.863, 0.793, 0.854, 0.924, 26.81, 5.79, 0.873, 0.024),
    }
    for state, values in expected.items():
        summary = summaries[state]
        allm = summary["all_cases_including_failures"]
        defm = summary["defined_cases_only"]
        for name, actual, expected_value, tol in [
            ("dice", allm["dice"]["mean"], values[0], 1e-3),
            ("iou", allm["iou"]["mean"], values[1], 1e-3),
            ("sensitivity", allm["sensitivity"]["mean"], values[2], 1e-3),
            ("precision", allm["precision"]["mean"], values[3], 1e-3),
            ("rve", allm["volume_rel_err"]["mean"], values[4], 1e-2),
            ("hd95", defm["hd95"]["mean"], values[5], 1e-2),
            ("nsd", defm["nsd"]["mean"], values[6], 1e-3),
            ("failure rate", summary["failure_rate"], values[7], 1e-3),
        ]:
            check(f"test state{state} {name}", actual, expected_value, tol)

    chain = load("metrics/prod_test_fallback_5_4_3_summary.json")
    allm = chain["all_cases_including_failures"]
    defm = chain["defined_cases_only"]
    check("chain dice", allm["dice"]["mean"], 0.882, 1e-3)
    check("chain iou", allm["iou"]["mean"], 0.810, 1e-3)
    check("chain sensitivity", allm["sensitivity"]["mean"], 0.872, 1e-3)
    check("chain precision", allm["precision"]["mean"], 0.924, 1e-3)
    check("chain rve", allm["volume_rel_err"]["mean"], 26.79, 1e-2)
    check("chain hd95", defm["hd95"]["mean"], 5.72, 1e-2)
    check("chain nsd", defm["nsd"]["mean"], 0.875, 1e-3)
    check("chain failure rate", chain["failure_rate"], 0.004, 1e-3)
    check("chain n failures", chain["n_failure"], 1)


# --------------------------------------------------------------------------- #
# 4. prompt-location and prompt-shift analyses
# --------------------------------------------------------------------------- #
def verify_robustness() -> None:
    expected_ten = {3: (0.871, 5.51, 0.249), 4: (0.870, 4.47, 0.510), 5: (0.867, 4.61, 0.553)}
    expected_shift = {3: (0.856, 5.68), 4: (0.846, 4.95), 5: (0.854, 5.13)}
    for state in (3, 4, 5):
        data = load(f"metrics/robust50_state{state}_summary.json")
        ten = data["sensitivity"]["all_metrics"]
        shift = data["jitter"]["shifted_metrics"]
        check(f"robust {state} ten-point dice", ten["dice"]["mean"], expected_ten[state][0], 1e-3)
        check(f"robust {state} ten-point hd95", ten["hd95"]["mean"], expected_ten[state][1], 1e-2)
        check(f"robust {state} within-case variance share",
              data["sensitivity"]["sensitivity_analysis"]["var_within_share"],
              expected_ten[state][2], 1e-3)
        check(f"robust {state} shift dice", shift["dice"]["mean"], expected_shift[state][0], 1e-3)
        check(f"robust {state} shift hd95", shift["hd95"]["mean"], expected_shift[state][1], 1e-2)


# --------------------------------------------------------------------------- #
# 5. timing, candidates, weights
# --------------------------------------------------------------------------- #
def verify_timing() -> None:
    timing = load("analysis/final_state5_timing_v1/timing_state5.json")
    mean = timing["seconds_mean"]
    check("timing total", mean["total_end_to_end"], 176.9, 0.1)
    check("timing candidates", mean["sam_candidates_and_24_perturbations"], 164.8, 0.1)
    check("timing fusion", mean["fusion_input_and_inference"], 11.4, 0.1)
    check("timing load", mean["load_and_normalize_four_modalities"], 0.70, 0.01)
    check("timing postprocess", mean["postprocess"], 0.07, 0.01)


def verify_candidates_and_weights() -> None:
    cand = load("production/candidate_diagnostics_val_v1/candidate_diagnostics_val_summary.json")
    check("candidate order length", len(cand["candidate_order"]), 12)
    check("candidate flair/axial dice",
          cand["standalone_candidates"]["flair/axial"]["patient_mean"]["dice"]["mean"], 0.857, 1e-3)
    check("candidate t1/coronal dice",
          cand["standalone_candidates"]["t1/coronal"]["patient_mean"]["dice"]["mean"], 0.708, 1e-3)
    check("oracle best-of-12 dice",
          cand["oracle_best_of_12"]["patient_mean"]["dice"]["mean"], 0.900, 1e-3)
    check("oracle best-of-12 hd95",
          cand["oracle_best_of_12"]["patient_mean"]["hd95"]["mean"], 3.95, 1e-2)
    check("oracle winner flair/coronal",
          cand["oracle_winner_frequency"]["flair/coronal"], 106)
    check("state5 candidate accuracy",
          cand["fusion_selection_accuracy_and_regret"]["state5"]["argmax_candidate_accuracy"],
          0.184, 1e-3)

    weights = load("production/fusion_weight_audit_val_v1/fusion_weight_audit_val_summary.json")
    index = weights["candidate_order"].index("flair/axial")
    check("state4 flair/axial weight",
          weights["states"]["state4"]["target"]["effective12_mean"][index], 0.9463, 5e-4)
    check("state5 flair/axial weight",
          weights["states"]["state5"]["target"]["effective12_mean"][index], 0.9105, 5e-4)
    trajectory = load("production/fusion_uniform_train10_v1/weight_trajectory.json")
    check("uniform FLAIR epoch0",
          trajectory["history"][0]["weight_probe"]["modality4_prompt_mean"][3], 0.25, 1e-6)
    check("uniform FLAIR epoch4",
          trajectory["history"][4]["weight_probe"]["modality4_prompt_mean"][3], 0.9888, 5e-4)
    check("uniform FLAIR epoch9",
          trajectory["history"][9]["weight_probe"]["modality4_prompt_mean"][3], 0.9917, 5e-4)


# --------------------------------------------------------------------------- #
# 6. documents
# --------------------------------------------------------------------------- #
def verify_documents() -> None:
    required = [
        REPO / "LICENSE",
        REPO / "CITATION.cff",
        REPO / "artifacts/manifest/manifest_v1.json",
        REPO / "docs/ARCHITECTURE.md",
    ]
    for path in required:
        check(f"exists {path.relative_to(REPO)}", path.exists(), True)



def main() -> int:
    global VERBOSE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    VERBOSE = args.verbose

    for fn in (
        verify_manifest,
        verify_validation,
        verify_test,
        verify_robustness,
        verify_timing,
        verify_candidates_and_weights,
        verify_documents,
    ):
        print(f"== {fn.__name__} ==")
        fn()

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    if FAILURES:
        print(f"{len(FAILURES)} FAILED")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
