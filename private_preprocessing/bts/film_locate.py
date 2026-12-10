"""Estimate film-panel -> volume-slice mapping so hand-drawn markers can be
converted into voxel coordinates.

The biopsy targets exist only as pen marks on a photographed print of the T1ce
film. Each panel prints its DICOM InstanceNumber, which fixes the slice
(k = IMA - 1, verified). What remains is the in-plane transform from photo
pixels to image pixels.

Approach: the head is a large bright blob on a black background in both the
film panel and the rendered slice. Segment it in each, then fit an
anisotropic scale + translation aligning the two bounding boxes. Rotation is
assumed negligible (the panels are near axis-aligned in the photo); the
residual is reported so that assumption stays checkable.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def head_mask(img2d: np.ndarray, ignore_border_frac: float = 0.06) -> np.ndarray:
    """Largest bright connected component = the head."""
    im = img2d.astype(float)
    im = (im - im.min()) / max(float(np.ptp(im)), 1e-6)

    # Printed annotation text sits at the panel edges; ignore a border band so it
    # cannot merge with the head or drag the bounding box outwards.
    h, w = im.shape
    bh, bw = int(h * ignore_border_frac), int(w * ignore_border_frac)
    core = np.zeros_like(im, dtype=bool)
    core[bh:h - bh, bw:w - bw] = True

    thr = np.percentile(im[core], 55)
    m = (im > thr) & core
    m = ndimage.binary_closing(m, np.ones((5, 5)))
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def bbox(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.where(mask)
    return xs.min(), xs.max(), ys.min(), ys.max()


def fit_transform(film_panel: np.ndarray, rendered_slice: np.ndarray) -> dict:
    """Fit (sx, sy, tx, ty) mapping film pixel -> rendered-slice pixel."""
    mf = head_mask(film_panel)
    mr = head_mask(rendered_slice)
    fx0, fx1, fy0, fy1 = bbox(mf)
    rx0, rx1, ry0, ry1 = bbox(mr)

    sx = (rx1 - rx0) / max(fx1 - fx0, 1e-6)
    sy = (ry1 - ry0) / max(fy1 - fy0, 1e-6)
    tx = rx0 - fx0 * sx
    ty = ry0 - fy0 * sy

    # Residual: how well the transformed film mask overlaps the rendered mask.
    yy, xx = np.mgrid[0:rendered_slice.shape[0], 0:rendered_slice.shape[1]]
    src_x = np.clip(((xx - tx) / sx).round().astype(int), 0, film_panel.shape[1] - 1)
    src_y = np.clip(((yy - ty) / sy).round().astype(int), 0, film_panel.shape[0] - 1)
    warped = mf[src_y, src_x]
    inter = float((warped & mr).sum())
    dice = 2 * inter / max(float(warped.sum() + mr.sum()), 1e-6)

    return {"sx": float(sx), "sy": float(sy), "tx": float(tx), "ty": float(ty),
            "dice": dice,
            "film_bbox": [float(fx0), float(fx1), float(fy0), float(fy1)],
            "slice_bbox": [float(rx0), float(rx1), float(ry0), float(ry1)]}


def apply_transform(pt_xy, T: dict) -> tuple[float, float]:
    x, y = pt_xy
    return x * T["sx"] + T["tx"], y * T["sy"] + T["ty"]
