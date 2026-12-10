"""Independent post-selection ±2 mm prompt-jitter evaluation utilities.

These functions intentionally do not consume segmentation ground truth.  The
GT-membership diagnostic is computed only by the evaluation driver *after*
inference has completed, and is never returned to SAM or the fusion module.
"""
from __future__ import annotations

import numpy as np

from sam21.stability import perturbation_offsets_mm

JITTER_SCHEMA_VERSION = 1
JITTER_LABELS = ("+x", "-x", "+y", "-y", "+z", "-z")


def named_offsets_mm():
    """Six protocol offsets, in immutable reporting order."""
    offsets = perturbation_offsets_mm()
    if offsets.shape != (6, 3):
        raise RuntimeError("the ±2 mm protocol must contain exactly six offsets")
    return tuple((label, tuple(float(v) for v in offset))
                 for label, offset in zip(JITTER_LABELS, offsets))


def mask_dice(reference, candidate, reference_failed=False,
              candidate_failed=False) -> float:
    """Dice agreement between two predicted masks; a failure contributes zero."""
    if reference_failed or candidate_failed or reference is None or candidate is None:
        return 0.0
    a = np.asarray(reference, dtype=bool)
    b = np.asarray(candidate, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("mask agreement requires identical shapes")
    denom = int(a.sum()) + int(b.sum())
    # Both masks cannot normally be empty after postprocess, but retain a
    # deterministic convention for standalone unit tests.
    return 1.0 if denom == 0 else float(2 * np.logical_and(a, b).sum() / denom)


def point_in_original_target(target, point_ijk) -> bool:
    """Diagnostic only: is a shifted voxel in the central GT component?"""
    target = np.asarray(target, dtype=bool)
    point = tuple(int(x) for x in point_ijk)
    if target.ndim != 3 or len(point) != 3:
        raise ValueError("3-D target and point are required")
    if any(x < 0 or x >= target.shape[i] for i, x in enumerate(point)):
        return False
    return bool(target[point])
