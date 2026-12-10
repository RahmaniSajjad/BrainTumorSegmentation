# Using the processed data

Everything below describes the output of Stages 0–2 for one subject (`sub-01`).
The pipeline is config-driven, so additional cases follow the same layout.

---

## 1. Layout

```
BTS/
├── data/<STUDY>/                       raw Siemens DICOM  (contains PHI)
├── Biopsy/*.jpg                        film photos        (contains PHI)
├── config/<sub>_biopsy.json            per-case film panel grid + marker list
└── derivatives/
    ├── nifti/<sub>/                    converted, native geometry, unregistered
    ├── preproc/<sub>/                  ** USE THIS ** registered + normalised
    ├── bet/<sub>/                      brain mask from HD-BET
    ├── markers/<sub>/                  biopsy labels (from the film)
    ├── anchors/<sub>/                  MR-spectroscopy labels
    ├── click/<sub>_click.html          marker localisation tool (contains PHI)
    └── qc/                             figures for visual verification
```

**Use `derivatives/preproc/` for any modelling.** `derivatives/nifti/` is the raw
conversion in each series' own geometry — useful for provenance, wrong for
anything multi-modal.

---

## 2. Conventions you must get right

### Grid

All of `preproc/` lives on the **native T1ce grid**: shape `(208, 256, 192)`,
1×1×1 mm, and one shared affine. Voxel `(i, j, k)` means the same anatomical
point in every file, including the label volumes. No resampling needed.

The target is native T1ce, deliberately **not** an atlas: the biopsy markers were
clicked on this grid, and pushing them through an atlas transform would blur
3 mm spheres whose position is already the least certain part of the pipeline.

### Display orientation

To render a slice the way the biopsy film shows it (radiological convention):

```python
from bts.orient import forward
disp = forward("rot90+fliplr")(vol[:, :, k])
```

**This is not cosmetic.** A naive `np.rot90` produces a left–right mirror. On a
unilateral tumour that silently places every label in the wrong hemisphere, and
an axial brain slice is symmetric enough that you will not notice by eye. The
orientation is detected per case by mutual information across panels
(`bts.orient.detect`) — do not hardcode it for a new case, films vary.

To go from a clicked display pixel back to a voxel index, use
`bts.orient.display_to_voxel`, never an ad-hoc formula.

### Slice numbering

The film prints DICOM `InstanceNumber` as `IMA n`. For this study, **NIfTI
`k = IMA − 1`**, verified by `ImagePositionPatient` matching and by anatomical
comparison of all six panels. Re-verify per case rather than assuming.

### Intensities

`preproc/` volumes are **z-scored inside the brain mask**: mean 0, SD 1 over
brain voxels, exactly 0 outside. So values are in standard deviations and are
comparable across modalities, but **not** in physical units — an ADC value there
is not mm²/s. Use `derivatives/nifti/` if you need physical units.

---

## 3. Files

### `preproc/<sub>/`

| File | What |
|---|---|
| `<sub>_t1ce.nii.gz` | T1 post-contrast — the reference; everything is aligned to it |
| `<sub>_t1.nii.gz` | T1 pre-contrast |
| `<sub>_t2.nii.gz` | T2 (3D SPC) |
| `<sub>_flair.nii.gz` | FLAIR (2D, 5 mm — see limitations) |
| `<sub>_adc.nii.gz` | Apparent diffusion coefficient (from DTI) |
| `<sub>_dwi.nii.gz` | Trace-weighted diffusion |
| `<sub>_fa.nii.gz` | Fractional anisotropy |
| `<sub>_rcbv/_rcbf/_mtt/_ttp.nii.gz` | DSC perfusion maps |
| `<sub>_brainmask.nii.gz` | HD-BET brain mask |
| `<sub>_<mod>_to_ref.tfm` | The rigid transform used, for provenance/reuse |
| `<sub>_preproc.json` | Per-modality metric, rotation, translation, timing |

The four BraTS-standard channels are `t1`, `t1ce`, `t2`, `flair`. Everything
else is extra that BraTS does not have — the basis for the multi-parametric
contribution.

### `markers/<sub>/` — biopsy labels

From the pathologist's marked film. Six histologically confirmed points.

| Marker | Label | Code | IMA | k |
|---|---|---|---|---|
| 4 | `tumor_core` | 1 | 102 | 101 |
| 1 | `necrosis` | 2 | 132 | 131 |
| 5′ | `infiltrative_edema` | 3 | 107 | 106 |
| 5 | `infiltrative_edema` | 3 | 115 | 114 |
| 2 | `reactive_edema` | 4 | 135 | 134 |
| 3 | `normal` | 5 | 130 | 129 |

- `<sub>_biopsy-labels.nii.gz` — combined volume, codes above, 0 = unlabelled
- `<sub>_biopsy-<id>-<label>.nii.gz` — one binary mask per marker
- `<sub>_biopsy-labels.json` — voxel and world coordinates, per-modality values

Each marker is a **3 mm sphere, not a single voxel** (119 voxels). The position
comes from a pen mark on a photographed print; a hard voxel would claim
precision that does not exist. Treat them as soft prompts.

Mapping to BraTS sub-regions:

| BraTS region | From these markers |
|---|---|
| ET (enhancing) | `tumor_core` |
| NCR (necrotic) | `necrosis` |
| ED (edema) | `infiltrative_edema` + `reactive_edema` |
| background | `normal` |

The infiltrative/reactive split is **finer than BraTS**, which has one edema
class. No public dataset carries this distinction.

### `anchors/<sub>/` — spectroscopy labels

Extracted automatically from Siemens CSA headers (`VoiPosition` etc.). Each is a
15×15×15 mm box in the same frame of reference as the structural scans, so it
lands in T1ce space with **no registration and no interpolation error**.

- `<sub>_mrs-anchors.nii.gz` — 1 tumor, 2 edema, 3 necrosis, 4 normal, 5 water ref, 6 CSI slab
- `<sub>_mrs-<tissue>-<series>.nii.gz` — individual boxes

The **contralateral normal box (series 0106)** is the most valuable single item
here: a guaranteed background region. Random walker, graph cuts and
point-supervised losses all need negative seeds and normally have to guess them.

---

## 4. Loading

```python
import nibabel as nib, numpy as np

SUB, P = "sub-01", "derivatives/preproc/sub-01"

# Multi-parametric stack — all share one grid, so this just works
mods = ["t1", "t1ce", "t2", "flair", "adc", "rcbv", "fa"]
X = np.stack([nib.load(f"{P}/{SUB}_{m}.nii.gz").get_fdata() for m in mods], -1)
brain = nib.load(f"{P}/{SUB}_brainmask.nii.gz").get_fdata() > 0
print(X.shape, brain.sum())          # (208, 256, 192, 7)

# Sparse labels
y = nib.load(f"derivatives/markers/{SUB}/{SUB}_biopsy-labels.nii.gz").get_fdata()
mrs = nib.load(f"derivatives/anchors/{SUB}/{SUB}_mrs-anchors.nii.gz").get_fdata()

# Voxel-classifier training set from the labelled voxels only
labelled = (y > 0) & brain
X_train, y_train = X[labelled], y[labelled]
print(X_train.shape)                 # (~714, 7)
```

Seeds for a seeded segmentation method:

```python
fg = (y == 1) | (y == 2)             # tumour core + necrosis
bg = (y == 5) | (mrs == 4)           # biopsy normal + MRS normal boxes
```

Marker world coordinates, if you need physical space:

```python
import json
meta = json.load(open(f"derivatives/markers/{SUB}/{SUB}_biopsy-labels.json"))
for m in meta["markers"]:
    print(m["id"], m["label"], m["voxel"], m["world_ras"])
```

---

## 5. Reproducing

```bash
# Stage 0 — DICOM -> NIfTI
PYTHONPATH=src python -m bts.convert data/<STUDY> derivatives/nifti --subject sub-01

# Stage 2a — spectroscopy anchors
PYTHONPATH=src python -m bts.mrs_anchors data/<STUDY> \
    derivatives/nifti/sub-01/sub-01_t1ce.nii.gz derivatives/anchors/sub-01 --subject sub-01

# Stage 2b — biopsy marker tool, then click 6 markers in a browser
PYTHONPATH=src python -m bts.make_click_tool config/sub-01_biopsy.json derivatives/click

# Stage 2c — clicks -> label volumes
PYTHONPATH=src python -m bts.ingest_markers <downloaded>.json \
    derivatives/nifti/sub-01 derivatives/markers/sub-01 --subject sub-01

# Stage 1 — brain extraction + registration + normalisation
bash scripts/run_stage1.sh sub-01

# QC
PYTHONPATH=src python -m bts.qc_preproc derivatives/preproc/sub-01 \
    derivatives/qc/preproc --subject sub-01
```

For a new case you need one thing by hand: a `config/<sub>_biopsy.json` with the
film panel grid and the marker/IMA/label list read off that case's legend.
