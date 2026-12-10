"""Register a photographed film panel to its rendered volume slice.

Why not the bounding-box fit in film_locate.py alone: the photo has perspective
distortion, so a per-panel scale estimated from the head outline varied ~12%
across panels. It is a good *initialiser* but not a good final answer.

Why mutual information: the film is a photograph of a print, so its intensity
relationship to the NIfTI is monotonic but distinctly non-linear (film response
+ camera gamma + uneven ambient light). MI assumes only statistical dependence.

Two failure modes are guarded against explicitly:
  * Degenerate shrink. Maximising raw MI lets the optimiser collapse the film to
    a sliver, where only a handful of pixels overlap and MI is spuriously high.
    The cost is therefore weighted by overlap fraction and floored below a
    minimum overlap.
  * Local optima. The search is initialised from the bounding-box fit and
    bounded to a plausible neighbourhood around it, rather than started blind.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, optimize

from bts.film_locate import fit_transform

MIN_OVERLAP = 0.45


def _norm(img: np.ndarray) -> np.ndarray:
    img = img.astype(float)
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def mutual_information(a: np.ndarray, b: np.ndarray, bins: int = 48) -> float:
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 100:
        return 0.0
    h, _, _ = np.histogram2d(a[valid].ravel(), b[valid].ravel(), bins=bins,
                             range=[[0, 1], [0, 1]])
    pxy = h / max(h.sum(), 1e-9)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    return float((pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])).sum())


def _sample(film: np.ndarray, shape, q) -> tuple[np.ndarray, float]:
    """Resample film onto `shape` using the inverse affine q (rendered -> film).

    q = (a, b, c, d, e, f):  x_film = a*X + b*Y + c ;  y_film = d*X + e*Y + f
    """
    a, b, c, d, e, f = q
    H, W = shape
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    fx = a * X + b * Y + c
    fy = d * X + e * Y + f
    out = ndimage.map_coordinates(film, [fy, fx], order=1, mode="constant", cval=np.nan)
    inside = (fx >= 0) & (fx < film.shape[1]) & (fy >= 0) & (fy < film.shape[0])
    return np.where(inside, out, np.nan), float(inside.mean())


def register(film: np.ndarray, rendered: np.ndarray, downsample: int = 3) -> dict:
    """Fit the rendered->film inverse affine. Returns params, MI and overlap."""
    f = _norm(film)
    r = _norm(rendered)
    fs = f[::downsample, ::downsample]
    rs = r[::downsample, ::downsample]

    # Coarse initialisation from the head bounding boxes.
    T0 = fit_transform(film, rendered)
    sx, sy = T0["sx"], T0["sy"]
    tx, ty = T0["tx"], T0["ty"]
    # forward (film->rendered): X = sx*x + tx  =>  inverse: x = (X - tx)/sx
    q0 = np.array([1.0 / sx, 0.0, -tx / sx / downsample,
                   0.0, 1.0 / sy, -ty / sy / downsample])
    # account for the downsampled grid on the film side too
    q0[0] *= 1.0
    q0[4] *= 1.0

    def cost(q):
        w, ov = _sample(fs, rs.shape, q)
        if ov < MIN_OVERLAP:
            return 10.0 + (MIN_OVERLAP - ov)      # steer back toward overlap
        return -mutual_information(w, rs) * ov

    span = 0.18
    bounds = [
        (q0[0] * (1 - span), q0[0] * (1 + span)),
        (-0.25, 0.25),
        (q0[2] - 25, q0[2] + 25),
        (-0.25, 0.25),
        (q0[4] * (1 - span), q0[4] * (1 + span)),
        (q0[5] - 25, q0[5] + 25),
    ]
    best = None
    for jitter in ([0, 0], [-8, 0], [8, 0], [0, -8], [0, 8]):
        p = q0.copy()
        p[2] += jitter[0]
        p[5] += jitter[1]
        p = np.clip(p, [b[0] for b in bounds], [b[1] for b in bounds])
        res = optimize.minimize(cost, p, method="Powell", bounds=bounds,
                                options={"maxiter": 4000, "xtol": 1e-3, "ftol": 1e-4})
        if best is None or res.fun < best.fun:
            best = res

    w, ov = _sample(fs, rs.shape, best.x)
    return {
        "q": [float(v) for v in best.x],
        "downsample": downsample,
        "mi": float(mutual_information(w, rs)),
        "overlap": float(ov),
        "init_bbox_dice": float(T0["dice"]),
        "film_shape": [int(v) for v in film.shape],
        "rendered_shape": [int(v) for v in rendered.shape],
    }


def film_point_to_slice(pt_xy, T: dict) -> tuple[float, float]:
    """Map a point in FULL-resolution film-panel pixels to rendered-slice pixels."""
    a, b, c, d, e, f = T["q"]
    ds = T["downsample"]
    # inverse affine maps rendered(downsampled) -> film(downsampled)
    M = np.array([[a, b], [d, e]], float)
    t = np.array([c, f], float)
    film_ds = np.array([pt_xy[0] / ds, pt_xy[1] / ds], float)
    rendered_ds = np.linalg.solve(M, film_ds - t)
    return float(rendered_ds[0] * ds), float(rendered_ds[1] * ds)


def slice_point_to_film(pt_xy, T: dict) -> tuple[float, float]:
    a, b, c, d, e, f = T["q"]
    ds = T["downsample"]
    X, Y = pt_xy[0] / ds, pt_xy[1] / ds
    return (a * X + b * Y + c) * ds, (d * X + e * Y + f) * ds
