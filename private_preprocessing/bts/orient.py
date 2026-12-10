"""Display orientation between a printed film panel and a NIfTI slice.

A film print uses whichever of the radiological/neurological display
conventions the scanner console was set to; a NIfTI slice rendered naively uses
whatever falls out of the array layout. The two differ by some element of the
dihedral group, and an axial brain slice is close enough to bilaterally
symmetric that the difference is easy to miss by eye -- so it is detected by
image content rather than assumed.

Each entry gives the forward transform (volume slice -> displayed array) and the
inverse index map (clicked display pixel -> volume index), which must stay
consistent or clicks land in the wrong hemisphere.

For a slice A = vol[:, :, k] of shape (nx, ny), a click at display column X and
display row Y maps back to volume indices (i, j).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

# name -> (forward, i_source, i_flip, j_source, j_flip)
#   i = i_flip ? (nx-1 - src) : src,  where src is X or Y per i_source
TRANSFORMS = {
    "identity":      (lambda a: a,                        "Y", False, "X", False),
    "rot90":         (lambda a: np.rot90(a),              "X", False, "Y", True),
    "rot180":        (lambda a: np.rot90(a, 2),           "Y", True,  "X", True),
    "rot270":        (lambda a: np.rot90(a, 3),           "X", True,  "Y", False),
    "fliplr":        (lambda a: np.fliplr(a),             "Y", False, "X", True),
    "flipud":        (lambda a: np.flipud(a),             "Y", True,  "X", False),
    "rot90+fliplr":  (lambda a: np.fliplr(np.rot90(a)),   "X", True,  "Y", True),
    "rot270+fliplr": (lambda a: np.fliplr(np.rot90(a, 3)), "X", False, "Y", False),
}


def forward(name: str):
    return TRANSFORMS[name][0]


def inverse_spec(name: str) -> dict:
    _, isrc, iflip, jsrc, jflip = TRANSFORMS[name]
    return {"i_source": isrc, "i_flip": iflip, "j_source": jsrc, "j_flip": jflip}


def display_to_voxel(name: str, X: float, Y: float, nx: int, ny: int) -> tuple[int, int]:
    s = inverse_spec(name)
    i = X if s["i_source"] == "X" else Y
    j = X if s["j_source"] == "X" else Y
    i = (nx - 1 - i) if s["i_flip"] else i
    j = (ny - 1 - j) if s["j_flip"] else j
    return int(round(i)), int(round(j))


def _head_crop(img: np.ndarray, size: int = 140) -> np.ndarray:
    from bts.film_locate import bbox, head_mask
    from bts.film_register import _norm
    m = head_mask(img)
    x0, x1, y0, y1 = bbox(m)
    c = img[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
    pil = Image.fromarray((_norm(c) * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return np.asarray(pil, float) / 255.0


def detect(panels: list[np.ndarray], slices: list[np.ndarray]) -> tuple[str, dict]:
    """Pick the transform maximising summed MI over paired (film panel, volume slice).

    Scale and translation are removed first by cropping both to the head bounding
    box and resampling to a common size, so the comparison isolates orientation.
    Pass several panels: one slice can be ambiguous, agreement across slices is
    what makes the answer trustworthy.
    """
    from bts.film_register import mutual_information
    scores = {k: 0.0 for k in TRANSFORMS}
    per_panel = []
    for panel, sl in zip(panels, slices):
        fh = _head_crop(panel)
        s = {}
        for k, (fn, *_rest) in TRANSFORMS.items():
            s[k] = mutual_information(fh, _head_crop(fn(sl)), bins=40)
            scores[k] += s[k]
        per_panel.append(max(s, key=s.get))
    best = max(scores, key=scores.get)
    ranked = sorted(scores.items(), key=lambda t: -t[1])
    margin = (ranked[0][1] - ranked[1][1]) / max(ranked[0][1], 1e-9)
    return best, {
        "scores": {k: round(v, 4) for k, v in scores.items()},
        "per_panel_best": per_panel,
        "unanimous": len(set(per_panel)) == 1,
        "margin_over_runner_up": round(float(margin), 4),
        "runner_up": ranked[1][0],
    }
