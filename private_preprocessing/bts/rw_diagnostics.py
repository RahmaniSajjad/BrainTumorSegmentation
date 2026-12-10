"""Is a random walker result a segmentation, or a failed solve?

Written for sub-01 (docs/PIPELINE.md section 6c.4) and generalised here because
Stage 3 needs it again: the validity ceiling on beta is **not** transferable
between datasets. skimage scales the weight exponent by

    scale = -beta / (10 * data.std() * sqrt(n_channels))

so a dataset with different intensity statistics or a different channel count
has a different effective beta for the same nominal value. The ceiling must be
re-derived per dataset, never inherited.

Two measurements, both against skimage's own internals so they describe the
system actually being solved:

  value_range   After the solve, do the recovered values still lie in [0,1]?
                This -- not CG convergence -- is the criterion. On sub-01 CG
                failed to reach rtol=1e-6 at *every* beta including ones whose
                output was perfectly usable, so info>0 alone condemns good runs.

  fragmentation skimage floors every weight at eps=1e-10 (`weights += eps`), so
                the graph never disconnects exactly; it degenerates into a
                near-uniform 1e-10 lattice carrying no image structure. What
                matters is how much tissue ends up in components holding no
                seed, because those voxels are assigned arbitrarily.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.sparse.csgraph import connected_components

import skimage.segmentation.random_walker_segmentation as rws


def _prep(data, seeds, brain):
    labels = seeds.copy().astype(np.int32)
    labels[~brain] = -1
    lab_p, nlabels, mask, _, _ = rws._preprocess(labels.copy())
    return lab_p, nlabels, mask


def value_range(data, seeds, brain, beta, maxiter=400, rtol=1e-6):
    """Solve skimage's exact system and report what came back.

    Returns dict with iterations, scipy info, relative residual and the min/max
    of the recovered values. `valid` is the usable-or-not verdict.
    """
    lab_p, nlabels, mask = _prep(data, seeds, brain)
    lap, B = rws._build_linear_system(data, np.ones(3), lab_p, nlabels, mask,
                                      beta, True)
    n = lap.shape[0]
    M = sparse.dia_array((1.0 / lap.diagonal(), 0), shape=(n, n))
    xs, infos, iters, resids = [], [], [], []
    for i in range(B.shape[1]):
        rhs = B[:, [i]].toarray().ravel()
        cnt = [0]
        x, info = cg(lap, rhs, rtol=rtol, atol=0, M=M, maxiter=maxiter,
                     callback=lambda xk: cnt.__setitem__(0, cnt[0] + 1))
        xs.append(x); infos.append(info); iters.append(cnt[0])
        resids.append(np.linalg.norm(lap @ x - rhs) / max(np.linalg.norm(rhs), 1e-30))
    X = np.asarray(xs)
    return {"beta": beta, "unknowns": int(n), "iters": int(max(iters)),
            "cg_info": int(max(infos)), "rel_resid": float(max(resids)),
            "xmin": float(X.min()), "xmax": float(X.max()),
            "valid": bool(X.min() >= -1e-3 and X.max() <= 1 + 1e-3)}


def fragmentation(data, seeds, brain, beta, thresholds=(1e-9, 1e-6, 1e-3),
                  vox_ml=1e-3):
    """How much tissue sits in graph components containing no seed."""
    lab_p, nlabels, mask = _prep(data, seeds, brain)
    lap = rws._build_laplacian(data, np.ones(3), mask=mask, beta=beta,
                               multichannel=True)
    W = -lap.tocoo()
    n = int(mask.sum())
    k = (W.row != W.col) & (W.row < n) & (W.col < n)
    r, c, w = W.row[k], W.col[k], W.data[k]
    seed_flat = lab_p[mask] > 0
    out = {"beta": beta,
           "pct_edges_at_eps_floor": round(float((w <= 2e-10).mean()) * 100, 2),
           "weight_median": float(np.median(w)), "by_threshold": {}}
    for thr in thresholds:
        m = w > thr
        g = sparse.coo_array((w[m], (r[m], c[m])), shape=(n, n)).tocsr()
        ncomp, comp = connected_components(g, directed=False)
        has_seed = np.zeros(ncomp, bool)
        has_seed[np.unique(comp[seed_flat])] = True
        free = ~has_seed[comp]
        out["by_threshold"][f"{thr:g}"] = {
            "components": int(ncomp), "seed_free": int((~has_seed).sum()),
            "seed_free_mL": round(float(free.sum()) * vox_ml, 1),
            "seed_free_pct_brain": round(float(free.sum()) / n * 100, 1)}
    return out


def ceiling(data, seeds, brain, betas, vox_ml=1e-3, verbose=True):
    """Highest beta in `betas` whose solve still returns probabilities."""
    rows = []
    if verbose:
        print(f"  {'beta':>8} {'iters':>6} {'info':>6} {'rel.resid':>11} "
              f"{'value range':>24} {'%edges@eps':>11} {'seedfree mL':>12} {'':>6}")
    for b in betas:
        v = value_range(data, seeds, brain, b)
        f = fragmentation(data, seeds, brain, b, vox_ml=vox_ml)
        row = {**v, **{"pct_edges_at_eps_floor": f["pct_edges_at_eps_floor"],
                       "seed_free_mL": f["by_threshold"]["1e-09"]["seed_free_mL"],
                       "seed_free_components": f["by_threshold"]["1e-09"]["seed_free"]}}
        rows.append(row)
        if verbose:
            print(f"  {b:>8g} {v['iters']:>6} {v['cg_info']:>6} "
                  f"{v['rel_resid']:>11.2e} "
                  f"[{v['xmin']:>9.2e},{v['xmax']:>9.2e}] "
                  f"{f['pct_edges_at_eps_floor']:>10.1f}% "
                  f"{row['seed_free_mL']:>12.1f} {'OK' if v['valid'] else 'INVALID':>6}")
    valid = [r["beta"] for r in rows if r["valid"]]
    return (max(valid) if valid else None), rows
