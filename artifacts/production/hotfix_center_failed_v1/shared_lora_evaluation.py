"""External shared-candidate helpers for locked Stage-06 evaluation.

This module is intentionally outside the source-hashed tree.  It preserves
the reference implementation and supplies an opt-in execution optimization:

* the twelve adapted central candidates are computed once and can be consumed
  by State 3, State 4, and State 5; and
* while an axial embedding is resident, the central prompt and its six
  perturbations are evaluated on that same state.

Each prompt remains independent because ``CaseRunner._run_on_state`` resets
the tracking outputs before every call.  The helper mirrors
``sam21.evaluation.make_stability`` exactly; its numerical equivalence is
tested before production use.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from paths import MODALITIES, VIEWS
from sam21.stability import (ModalityStabilityAccumulator, operational_failure,
                             perturbation_offsets_mm, shifted_ijk)


def central_candidates_and_stability(runner, point_ijk: tuple[int, int, int],
                                     affine: np.ndarray) -> tuple[dict, dict, dict, dict]:
    """Return central candidates, decoder qualities, stability packet and diagnostics.

    The implementation intentionally uses the same CaseRunner private
    primitives as ``run_prompts``.  This is the only way to keep one embedded
    axial state alive through its seven independent prompts while the runner's
    one-active-state memory policy remains in force.
    """
    if not runner._loaded:
        runner.load()
    point = tuple(int(x) for x in point_ijk)
    if runner.shape3d is None:
        raise RuntimeError("CaseRunner has no loaded geometry")
    shifts = [shifted_ijk(point, affine, offset, runner.shape3d)
              for offset in perturbation_offsets_mm()]
    candidates: dict[str, dict[str, np.ndarray]] = {m: {} for m in MODALITIES}
    qualities: dict[str, dict[str, float]] = {m: {} for m in MODALITIES}
    accumulators: dict[str, ModalityStabilityAccumulator] = {}
    diagnostics: dict[str, Any] = {
        "shifted_ijk": [list(p) for p in shifts], "modalities": {}}

    # Modality/view ordering agrees with CaseRunner.run_prompt.  For axial,
    # retain the embedding for the six shifted prompts before moving on.
    for modality in MODALITIES:
        axial_state = runner._get_state(modality, "axial")
        center, quality = runner._run_on_state(
            axial_state, point, "axial", return_quality=True)
        candidates[modality]["axial"] = center
        qualities[modality]["axial"] = float(quality)
        accumulator = ModalityStabilityAccumulator(center.shape)
        accumulator.add_center(center, bool(operational_failure(center, point)))
        failures = []
        for shifted in shifts:
            volume, _ = runner._run_on_state(
                axial_state, shifted, "axial", return_quality=False)
            failed = bool(operational_failure(volume, shifted))
            failures.append(failed)
            accumulator.add_perturbation(volume, failed)
        # Retain only six boolean diagnostics; shifted volumes are released.
        accumulator._shared_eval_failures = failures
        accumulators[modality] = accumulator

        for view in VIEWS:
            if view == "axial":
                continue
            state = runner._get_state(modality, view)
            volume, view_quality = runner._run_on_state(
                state, point, view, return_quality=True)
            candidates[modality][view] = volume
            qualities[modality][view] = float(view_quality)

    stability: dict[str, Any] = {}
    total_failures = 0
    for modality in MODALITIES:
        acc = accumulators[modality]
        features = acc.features()
        stability[modality] = {key: features[key] for key in (
            "mean", "var", "abs_dev", "entropy_center", "mask_agreement",
            "fail_rate", "relative_volume_changes")}
        total_failures += acc.n_fail
        diagnostics["modalities"][modality] = {
            "n_failure": acc.n_fail,
            "failure_rate": float(acc.n_fail / 6.0),
            "center_failed": bool(acc.center_failed),
            "failures": list(acc._shared_eval_failures),
            "relative_volume_changes": features["relative_volume_changes"].tolist(),
        }
    stability["global"] = {"overall_fail_rate": float(total_failures / 24.0)}
    diagnostics["overall_failure_rate"] = float(total_failures / 24.0)
    return candidates, qualities, stability, diagnostics
