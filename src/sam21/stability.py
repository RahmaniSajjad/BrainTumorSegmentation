"""Operational stability features for one positive 3-D point.

Statistics are accumulated online over one central axial output and six
physical perturbations.  Failed perturbations enter as zero volumes.  A failed
central run is represented in the maps but is deliberately excluded from the
six-perturbation failure rate.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import MODALITIES

PERTURB_MM = 2.0
N_PERTURB = 6


def perturbation_offsets_mm() -> np.ndarray:
    return np.array([[PERTURB_MM, 0, 0], [-PERTURB_MM, 0, 0],
                     [0, PERTURB_MM, 0], [0, -PERTURB_MM, 0],
                     [0, 0, PERTURB_MM], [0, 0, -PERTURB_MM]], dtype=np.float64)


def world_to_ijk_offset(affine: np.ndarray, world_delta_mm: np.ndarray) -> np.ndarray:
    return np.linalg.solve(np.asarray(affine, dtype=np.float64)[:3, :3],
                           np.asarray(world_delta_mm, dtype=np.float64))


def shifted_ijk(point_ijk: tuple, affine: np.ndarray,
                world_delta_mm: np.ndarray, shape) -> tuple:
    off = world_to_ijk_offset(affine, world_delta_mm)
    ijk = np.rint(np.asarray(point_ijk, dtype=np.float64) + off).astype(int)
    ijk = np.clip(ijk, np.zeros(3, dtype=int), np.asarray(shape) - 1)
    return tuple(int(x) for x in ijk)


def realized_perturbation(point_ijk: tuple, affine: np.ndarray,
                          world_delta_mm: np.ndarray, shape) -> dict:
    """Return requested and realized physical shift, including clipping/duplication diagnostics."""
    point = np.asarray(point_ijk, dtype=int)
    shifted = np.asarray(shifted_ijk(tuple(point), affine, world_delta_mm, shape), dtype=int)
    realized = np.asarray(affine, dtype=np.float64)[:3, :3] @ (shifted - point)
    return {"requested_mm": np.asarray(world_delta_mm, dtype=np.float64),
            "ijk": tuple(int(x) for x in shifted),
            "realized_mm": realized.astype(np.float64),
            "clipped": bool(np.any(shifted != np.rint(point + world_to_ijk_offset(affine, world_delta_mm)).astype(int))),
            "collapsed_to_center": bool(np.array_equal(shifted, point))}


def operational_failure(prob_vol: np.ndarray, point_ijk: tuple,
                        thr: float = 0.5) -> bool:
    """Canonical operational failure contract shared with postprocessing."""
    from sam21.core import connected_component_with_point, validate_probability_volume
    try:
        prob_vol = validate_probability_volume(prob_vol, point_ijk)
    except (TypeError, ValueError):
        return True
    binary = prob_vol >= thr
    return not binary.any() or connected_component_with_point(binary, point_ijk) is None


def entropy_map(prob: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=np.float32), eps, 1 - eps)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


class ModalityStabilityAccumulator:
    """Online statistics for central + six perturbation probability volumes."""

    def __init__(self, shape, threshold: float = 0.5):
        self.shape = tuple(shape)
        self.threshold = float(threshold)
        self.reset()

    def _checked_volume(self, prob_vol, failed):
        if failed or prob_vol is None:
            return np.zeros(self.shape, dtype=np.float32)
        arr = np.asarray(prob_vol, dtype=np.float32)
        if arr.shape != self.shape or not np.isfinite(arr).all():
            raise ValueError(f"invalid probability volume: {arr.shape}, expected {self.shape}")
        return arr

    def add_center(self, prob_vol: np.ndarray, failed: bool = False):
        if self._center is not None:
            raise RuntimeError("central volume was already added")
        arr = self._checked_volume(prob_vol, failed)
        self._center = arr
        self.center_failed = bool(failed or prob_vol is None)
        self._center_mask = arr >= self.threshold
        self._sum = arr.astype(np.float64)
        self._sum_sq = np.square(arr, dtype=np.float64)
        self._agreement_count = np.ones(self.shape, dtype=np.uint8)
        self._center_volume = int(self._center_mask.sum())

    def add_perturbation(self, prob_vol: np.ndarray, failed: bool = False):
        if self._center is None:
            raise RuntimeError("add_center must be called first")
        if self.n_perturb >= N_PERTURB:
            raise RuntimeError("exactly six perturbations are allowed")
        arr = self._checked_volume(prob_vol, failed)
        failed = bool(failed or prob_vol is None)
        self.n_fail += int(failed)
        self.n_perturb += 1
        self._sum += arr
        self._sum_sq += np.square(arr, dtype=np.float64)
        mask = arr >= self.threshold
        self._agreement_count += (mask == self._center_mask).astype(np.uint8)
        vol = int(mask.sum())
        denominator = max(self._center_volume, 1)
        self.relative_volume_changes.append((vol - self._center_volume) / denominator)

    def add(self, prob_vol: np.ndarray, failed: bool):
        """Backward-compatible explicit-order API: first central, then perturbations."""
        if self._center is None:
            self.add_center(prob_vol, failed)
        else:
            self.add_perturbation(prob_vol, failed)

    @property
    def ready(self) -> bool:
        return self._center is not None and self.n_perturb == N_PERTURB

    def features(self) -> dict:
        if not self.ready:
            raise RuntimeError("one central and six perturbation volumes are required")
        n = N_PERTURB + 1
        mean = (self._sum / n).astype(np.float32)
        var = np.maximum(self._sum_sq / n - np.square(mean, dtype=np.float64), 0)
        var = var.astype(np.float32)
        return {
            "mean": mean,
            "var": var,
            "abs_dev": np.abs(self._center - mean).astype(np.float32),
            "entropy_center": entropy_map(self._center),
            "mask_agreement": (self._agreement_count.astype(np.float32) / n),
            "fail_rate": float(self.n_fail / N_PERTURB),
            "relative_volume_changes": np.asarray(
                self.relative_volume_changes, dtype=np.float32),
            "center_failed": bool(self.center_failed),
        }

    def reset(self):
        self._center = None
        self._center_mask = None
        self._center_volume = 0
        self._sum = None
        self._sum_sq = None
        self._agreement_count = None
        self.center_failed = False
        self.n_perturb = 0
        self.n_fail = 0
        self.relative_volume_changes = []


def global_stability_features(fused_probs: dict, fail_counts: dict) -> dict:
    """Cross-modality features computed from Q_m after view fusion.

    This NumPy form mirrors ``HierarchicalFusion.cross_modality_features`` and
    is useful for auditing/export.  Training/inference computes the maps inside
    the network, so axial central outputs cannot accidentally replace Q_m.
    """
    stack = np.stack([np.asarray(fused_probs[m], dtype=np.float32)
                      for m in MODALITIES], axis=0)
    frac_pos = (stack >= 0.5).mean(axis=0)
    agreement = np.maximum(frac_pos, 1.0 - frac_pos).astype(np.float32)
    dispersion = stack.std(axis=0).astype(np.float32)
    total_fail = sum(int(fail_counts[m]) for m in MODALITIES)
    return {"cross_mod_agreement": agreement,
            "cross_mod_dispersion": dispersion,
            "overall_fail_rate": float(total_fail / (N_PERTURB * len(MODALITIES)))}
