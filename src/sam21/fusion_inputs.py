"""Single source of truth for learned-fusion data and inference inputs."""
from __future__ import annotations

import os
from typing import Mapping

import numpy as np
import torch

from paths import MODALITIES, VIEWS
from sam21.fusion import (HierarchicalFusion, N_MOD, N_VIEW,
                          STAGE1_IN_PER_CAND, STAGE2_IN_PER_MOD_BASIC,
                          STAGE2_IN_PER_MOD_FULL, STAGE2_REL_VOLUME, STAGE2_STABILITY_MAPS,
                          STAGE2_STATIC_GLOBAL_FULL, STAGE2_STATIC_GLOBAL_BASIC)
from sam21.stability import entropy_map


QUALITY_KEY = "sam_quality"


def select_boundary_inner_indices(case_entry: Mapping) -> tuple[int, int]:
    """Return deterministic original bank indices: first boundary, first inner."""
    points = case_entry["points"]
    boundary = next((i for i, p in enumerate(points) if p.get("type") == "boundary"), None)
    inner = next((i for i, p in enumerate(points) if p.get("type") == "inner"), None)
    if boundary is None or inner is None:
        raise ValueError("point bank must contain at least one boundary and one inner point")
    if boundary == inner:
        raise AssertionError("boundary and inner point indices must differ")
    return int(boundary), int(inner)


def load_candidate_npz(path: str, expected_bank_index: int | None = None):
    """Load and fully validate a schema-v2 candidate packet."""
    with np.load(path, allow_pickle=False) as packet:
        required = {"candidate_schema_version", "probs", "ijk", QUALITY_KEY,
                    "bank_index", "views", "mods"}
        missing = required - set(packet.files)
        if missing:
            raise ValueError(f"malformed candidate packet {path}; missing {sorted(missing)}")
        schema = int(packet["candidate_schema_version"])
        if schema not in (2, 3):
            raise ValueError(f"unsupported candidate schema: {path}")
        if schema == 3 and "artifact_identity" not in packet:
            raise ValueError(f"schema-3 candidate lacks artifact identity: {path}")
        probs = packet["probs"].astype(np.float32)
        quality = packet[QUALITY_KEY].astype(np.float32)
        ijk = tuple(int(x) for x in packet["ijk"])
        bank_index = int(packet["bank_index"])
        views = tuple(str(x) for x in packet["views"].tolist())
        modalities = tuple(str(x) for x in packet["mods"].tolist())
    expected = (len(MODALITIES), len(VIEWS))
    if probs.ndim != 5 or probs.shape[:2] != expected:
        raise ValueError(
            f"candidate probabilities have shape {probs.shape}, expected (4,3,X,Y,Z)")
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError(f"candidate probabilities are non-finite/out of range: {path}")
    if quality.shape != expected or not np.isfinite(quality).all():
        raise ValueError(f"SAM quality has shape/value error: {quality.shape}")
    if views != tuple(VIEWS) or modalities != tuple(MODALITIES):
        raise ValueError(f"candidate modality/view order mismatch: {path}")
    if expected_bank_index is not None and bank_index != int(expected_bank_index):
        raise ValueError(
            f"candidate bank index {bank_index} != {expected_bank_index}: {path}")
    cands = {m: {v: probs[mi, vi] for vi, v in enumerate(VIEWS)}
             for mi, m in enumerate(MODALITIES)}
    qualities = {m: {v: float(quality[mi, vi]) for vi, v in enumerate(VIEWS)}
                 for mi, m in enumerate(MODALITIES)}
    return cands, qualities, ijk


def _affine(reference) -> np.ndarray:
    affine = reference.affine if hasattr(reference, "affine") else reference
    affine = np.asarray(affine, dtype=np.float64)
    if affine.shape != (4, 4) or abs(np.linalg.det(affine[:3, :3])) < 1e-12:
        raise ValueError("reference affine must be a nonsingular 4x4 matrix")
    return affine


def _physical_coordinate_features(shape, point_ijk, affine, view):
    """Absolute world-coordinate components and physical slice distance."""
    x, y, z = shape
    di = (np.arange(x, dtype=np.float32) - point_ijk[0])[:, None, None]
    dj = (np.arange(y, dtype=np.float32) - point_ijk[1])[None, :, None]
    dk = (np.arange(z, dtype=np.float32) - point_ijk[2])[None, None, :]
    A = affine[:3, :3].astype(np.float32)
    world = [np.abs(A[row, 0] * di + A[row, 1] * dj + A[row, 2] * dk)
             for row in range(3)]
    axis = {"axial": 2, "coronal": 1, "sagittal": 0}[view]
    delta = (di, dj, dk)[axis]
    slice_mm = np.abs(delta) * float(np.linalg.norm(A[:, axis]))
    return [np.broadcast_to(v, shape) for v in world], np.broadcast_to(slice_mm, shape)


def _candidate_agreements(stack: np.ndarray, threshold: float = 0.5):
    labels = stack >= threshold
    # Agreement of each candidate label with all three candidate labels.  This
    # equals one for unanimous labels and 2/3 for the minority/majority split.
    return [(labels == labels[vi:vi + 1]).mean(axis=0).astype(np.float32)
            for vi in range(labels.shape[0])]


def _view_channels(prob, point_ijk, affine, view, agreement, quality,
                   mod_idx, view_idx):
    shape = prob.shape
    prob = np.asarray(prob, dtype=np.float32)
    clipped = np.clip(prob, 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped)).astype(np.float32)
    world_dist, slice_dist = _physical_coordinate_features(shape, point_ijk,
                                                            affine, view)
    one_mod = [np.full(shape, float(k == mod_idx), dtype=np.float32)
               for k in range(N_MOD)]
    one_view = [np.full(shape, float(k == view_idx), dtype=np.float32)
                for k in range(N_VIEW)]
    channels = [prob, logit, entropy_map(prob), *world_dist, slice_dist,
                agreement, np.full(shape, quality, dtype=np.float32),
                *one_mod, *one_view]
    out = np.stack(channels, axis=0).astype(np.float32)
    if out.shape[0] != STAGE1_IN_PER_CAND:
        raise AssertionError(out.shape)
    return out


def build_inputs(cands: dict, qualities: dict, point_ijk, reference,
                 stability: dict | None):
    """Build shared training/inference input contract from 12 candidates."""
    affine = _affine(reference)
    shape = np.asarray(cands[MODALITIES[0]][VIEWS[0]]).shape
    s1 = {}
    for mi, modality in enumerate(MODALITIES):
        stack = np.stack([cands[modality][v] for v in VIEWS], axis=0)
        agreements = _candidate_agreements(stack)
        channels = []
        for vi, view in enumerate(VIEWS):
            if modality not in qualities or view not in qualities[modality]:
                raise ValueError(f"missing genuine SAM quality for {modality}/{view}")
            q = float(qualities[modality][view])
            if not np.isfinite(q):
                raise ValueError(f"non-finite SAM quality for {modality}/{view}")
            channels.append(_view_channels(stack[vi], point_ijk, affine, view,
                                           agreements[vi], q, mi, vi))
        s1[modality] = np.concatenate(channels, axis=0)

    blocks = []
    for mi, modality in enumerate(MODALITIES):
        features = []
        if stability is not None:
            st = stability[modality]
            features.extend(np.asarray(st[k], dtype=np.float32) for k in
                            ("mean", "var", "abs_dev", "entropy_center",
                             "mask_agreement"))
            features.append(np.full(shape, float(st["fail_rate"]), np.float32))
            rel = np.asarray(st["relative_volume_changes"], dtype=np.float32)
            if rel.shape != (STAGE2_REL_VOLUME,) or not np.isfinite(rel).all():
                raise ValueError(f"invalid relative-volume features for {modality}: {rel}")
            features.extend(np.full(shape, float(value), np.float32) for value in rel)
        else:
            # Preserve the same input schema/parameter count for the Basic ablation.
            features.extend(np.zeros(shape, dtype=np.float32)
                            for _ in range(STAGE2_STABILITY_MAPS + 1 + STAGE2_REL_VOLUME))
        features.extend(np.full(shape, float(k == mi), np.float32)
                        for k in range(N_MOD))
        block = np.stack(features, axis=0)
        expected = STAGE2_IN_PER_MOD_FULL - 1
        if block.shape[0] != expected:
            raise AssertionError((block.shape, expected))
        blocks.append(block)

    overall = 0.0 if stability is None else float(stability["global"]["overall_fail_rate"])
    if not np.isfinite(overall) or not 0 <= overall <= 1:
        raise ValueError(f"invalid overall failure rate: {overall}")
    blocks.append(np.full((STAGE2_STATIC_GLOBAL_FULL, *shape), overall,
                          dtype=np.float32))
    return s1, np.concatenate(blocks, axis=0)


def load_stability(path: str, expected_bank_index: int | None = None,
                   expected_point: tuple[int, int, int] | None = None) -> dict:
    """Load and fully validate a schema-2 legacy or schema-3 identity packet."""
    with np.load(path, allow_pickle=False) as packet:
        schema = int(packet["stability_schema_version"]) if "stability_schema_version" in packet else -1
        if schema not in (2, 3):
            raise ValueError(f"unsupported stability schema: {path}")
        if schema == 3 and ("artifact_identity" not in packet or "candidate_sha256" not in packet):
            raise ValueError(f"schema-3 stability lacks artifact identity: {path}")
        if "bank_index" not in packet or "ijk" not in packet:
            raise ValueError(f"stability packet lacks identity fields: {path}")
        bank_index = int(packet["bank_index"])
        point = tuple(int(x) for x in packet["ijk"])
        if expected_bank_index is not None and bank_index != int(expected_bank_index):
            raise ValueError(
                f"stability bank index {bank_index} != {expected_bank_index}: {path}")
        if expected_point is not None and point != tuple(expected_point):
            raise ValueError(f"stability point mismatch: {path}")
        result = {}
        for modality in MODALITIES:
            keys = ("mean", "var", "abs_dev", "entropy_center",
                    "mask_agreement")
            try:
                result[modality] = {
                    k: packet[f"{modality}_{k}"].astype(np.float32) for k in keys}
                result[modality]["fail_rate"] = float(
                    packet[f"{modality}_fail_rate"])
                result[modality]["relative_volume_changes"] = packet[
                    f"{modality}_relative_volume_changes"].astype(np.float32)
            except KeyError as exc:
                raise ValueError(f"malformed stability packet {path}: {exc}") from exc
            shapes = {result[modality][k].shape for k in keys}
            if len(shapes) != 1 or not all(
                    np.isfinite(result[modality][k]).all() for k in keys):
                raise ValueError(f"invalid stability volumes for {modality}: {path}")
            rate = result[modality]["fail_rate"]
            rel = result[modality]["relative_volume_changes"]
            if not np.isfinite(rate) or not 0 <= rate <= 1:
                raise ValueError(f"invalid stability failure rate: {path}")
            if rel.shape != (STAGE2_REL_VOLUME,) or not np.isfinite(rel).all():
                raise ValueError(f"invalid stability relative volumes: {path}")
        if "g_overall_fail_rate" not in packet:
            raise ValueError(f"stability packet lacks overall failure rate: {path}")
        overall = float(packet["g_overall_fail_rate"])
        if not np.isfinite(overall) or not 0 <= overall <= 1:
            raise ValueError(f"invalid overall stability failure rate: {path}")
        result["global"] = {"overall_fail_rate": overall}
    return result


def tensorize_inputs(s1, s2, device):
    return ({m: torch.from_numpy(s1[m])[None].to(device=device, dtype=torch.float32)
             for m in MODALITIES},
            torch.from_numpy(s2)[None].to(device=device, dtype=torch.float32))


def load_fusion_model(checkpoint_path: str, device="cpu") -> HierarchicalFusion:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    use_stability = bool(ckpt["use_stability"])
    model = HierarchicalFusion(use_stability=use_stability).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model


@torch.inference_mode()
def predict_fused_probability(model, cands, qualities, point_ijk, reference,
                              stability=None, device=None):
    if bool(stability is not None) != bool(model.use_stability):
        raise ValueError("stability packet and model variant do not match")
    if device is None:
        device = next(model.parameters()).device
    s1, s2 = build_inputs(cands, qualities, point_ijk, reference, stability)
    s1_t, s2_t = tensorize_inputs(s1, s2, device)
    out = model(s1_t, s2_t)
    return out["prob_final"][0, 0].float().cpu().numpy(), out
