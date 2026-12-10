# Registration method — Case 1 (sub-01)

Prepared in response to a clinical reviewer's request (2026-08-09, point 6).
Describes what is implemented, not what a comparable published pipeline does.

Source: `src/bts/preprocess.py`. Software: **SimpleITK 2.5.6** (ITK), Python 3.12.

---

## 1. Reference space

**Post-contrast T1 (T1CE) — `T1_FL3D_TRA_ISO_0089`, native acquisition grid.**
208 × 256 × 192, 1.0 × 1.0 × 1.0 mm, axcodes (R, A, S).

Confirmed as requested: T1CE is the master anatomical/reference space, and no
other modality is used to choose or adjust a biopsy location.

Deliberately **not** an atlas or template space. The biopsy coordinates are
established on the T1CE grid, and pushing them through an additional atlas
transform would add interpolation error to the least certain part of the
pipeline for no analytical benefit.

---

## 2. Per-modality registration table

Every modality is registered **directly to T1CE**. No modality is registered
through an intermediate image, so no error is compounded.

| Modality | Source series | Reference | Registration | Metric | Optimiser | Interpolation | Final space |
|---|---|---|---|---|---|---|---|
| T1 | `T1_FL3D_TRA_ISO_0005` | T1CE | Rigid (6 DOF) | Mattes MI, 50 bins | RSGD, multi-res | Linear | T1CE |
| T2 | `T2_SPC_TRA_P2_ISO_0012` | T1CE | Rigid (6 DOF) | Mattes MI, 50 bins | RSGD, multi-res | Linear | T1CE |
| FLAIR | `T2_TIRM_TRA_DARK-FLUID_5MM_0003` | T1CE | Rigid (6 DOF) | Mattes MI, 50 bins | RSGD, multi-res | Linear | T1CE |
| ADC | `EP2D_DTI…_ADC_0014` | T1CE | Rigid (6 DOF) | Mattes MI, 50 bins | RSGD, multi-res | Linear | T1CE |
| DWI | `EP2D_DTI…_TRACEW_0015` | T1CE | Rigid (6 DOF) | Mattes MI, 50 bins | RSGD, multi-res | Linear | T1CE |
| FA | `EP2D_DTI…_FA_0016` | T1CE | Rigid (6 DOF) | Mattes MI, 50 bins | RSGD, multi-res | Linear | T1CE |
| rCBV | `EP2D_PERF…_RELCBV_0090` | T1CE | Rigid (6 DOF) | Mattes MI, 50 bins | RSGD, multi-res | Linear | T1CE |
| rCBF | `EP2D_PERF…_RELCBF_0091` | T1CE | Rigid (6 DOF) | Mattes MI, 50 bins | RSGD, multi-res | Linear | T1CE |
| TTP | `EP2D_PERF…_TTP_0093` | T1CE | Rigid (6 DOF) | Mattes MI, 50 bins | RSGD, multi-res | Linear | T1CE |
| MTT | `EP2D_PERF…_RELMTT_0092` | T1CE | Rigid (6 DOF) | Mattes MI, 50 bins | RSGD, multi-res | Linear | T1CE |

**No affine or deformable stage is applied.** This is a deliberate choice and a
stated limitation — see §5.

### Parameters

| | |
|---|---|
| Transform | `Euler3DTransform` (6 DOF: 3 rotation, 3 translation) |
| Initialisation | `CenteredTransformInitializer`, GEOMETRY mode |
| Metric | Mattes mutual information, 50 histogram bins |
| Sampling | RANDOM, 15% of voxels, fixed seed 42 |
| Optimiser | Regular-step gradient descent; learning rate 1.0, min step 1e-4, ≤250 iterations |
| Scaling | `SetOptimizerScalesFromPhysicalShift` |
| Multi-resolution | shrink factors [4, 2, 1]; smoothing sigmas [2, 1, 0] mm |
| Resampling interpolation | Linear (all modalities) |
| Bias correction | N4 applied to T1, T2, FLAIR and the T1CE reference before registration; not applied to derived parametric maps (ADC, FA, perfusion), where it is not meaningful |

Mutual information is used rather than a correlation metric because intensity
relationships between MRI contrasts are non-linear; MI assumes only statistical
dependence.

---

## 3. Transformations are saved

Every fitted transform is written to disk as an ITK transform file, one per
modality per subject:

```
derivatives/preproc/<subject>/<subject>_<modality>_to_ref.tfm
```

These are the transforms actually used, not a re-derivation, and are sufficient
to reproduce every resampled volume exactly. A per-subject
`<subject>_preproc.json` records, for each modality, the final metric value,
iteration count, fitted rotation in degrees, fitted translation in mm, and
runtime.

---

## 4. How the biopsy coordinates are handled

Confirming the reviewer's point 5.

1. The biopsy location is established **once, on T1CE**, from the physician's
   marking on the printed film. No other modality participates in choosing it.
2. The coordinate is stored as a **T1CE voxel index and a physical coordinate in
   mm** (both RAS and LPS — see `derivatives/report/<subject>/`).
3. Every other modality is resampled **into the T1CE grid** using the transform
   above. After this, T1CE voxel *(i, j, k)* denotes the same physical point in
   every modality by construction.

This is equivalent to transforming the coordinate into each modality's native
space and sampling there; it differs only in where the single interpolation
occurs — in ours it is applied to the image once, at preprocessing, rather than
at every query. It is chosen so that all modalities share one grid, which
downstream quantitative and machine-learning analysis requires.

**The biopsy location is never re-chosen, nudged or adjusted on FLAIR, T2, ADC,
rCBV or FA.** It is inherited mathematically.

**Voxel indices are not portable across native grids.** T1CE is 1.0 mm
isotropic; ADC/FA are 2 mm isotropic on a 128 × 128 × 68 matrix; the perfusion
maps are 1.56 × 1.56 × 6.0 mm on 128 × 128 × 24. The physical coordinate is the
portable form and is why it is now carried in every table.

---

## 5. Limitations — stated, not corrected

### 5.1 No distortion correction was performed for diffusion or perfusion

ADC, DWI, FA and all perfusion maps are **echo-planar** acquisitions and are
expected to carry geometric distortion near air–tissue interfaces, largest
frontally. The strongest, acquisition-informed corrections require a
reverse-phase-encode acquisition or a field map, and **neither was acquired in
this study**.

> **⚠ Revised 2026-08-09.** An earlier version stated that retrospective
> correction is therefore *impossible*. That was too absolute. Fieldmap-free
> methods exist — notably simulated fieldmaps derived from tissue/air
> segmentation of the structural image, and nonlinear registration constrained to
> the phase-encode direction.
>
> Two questions must be settled before any is proposed here: **how such methods
> are validated when no undistorted reference exists**, and **whether they apply
> to derived parametric maps** — ADC, FA and the perfusion maps were computed by
> the scanner, and the source EPI volumes were not retained. That second point
> may be decisive, since the published methods operate on EPI volumes rather than
> on quantities derived from them.

No correction is applied in the current pipeline, and this is documented as a
limitation rather than approximated.

### 5.2 EPI-derived maps carry additional spatial uncertainty

Fitted displacement separates completely by sequence type, with no relationship
to elapsed acquisition time:

| Series | Δ from T1CE | Sequence | Rotation | Translation |
|---|---|---|---|---|
| T2 | −27.1 min | TSE | 0.30° | 0.44 mm |
| T1 | −36.4 min | FL3D | 0.48° | 1.08 mm |
| FLAIR | −39.3 min | TIRM | 0.57° | **1.39 mm** |
| FA | −22.4 min | **EPI** | 0.99° | **1.87 mm** |
| DWI | −22.4 min | **EPI** | 0.76° | 2.00 mm |
| ADC | −22.4 min | **EPI** | 1.99° | 3.01 mm |
| TTP | −1.4 min | **EPI** | 1.43° | 3.91 mm |
| MTT | −1.4 min | **EPI** | 2.57° | 5.03 mm |
| rCBV | −1.4 min | **EPI** | 1.99° | 5.54 mm |
| rCBF | −1.4 min | **EPI** | 3.44° | 6.73 mm |

Every non-EPI series is ≤ 1.39 mm; every EPI series is ≥ 1.87 mm, with no
overlap, and the ordering has no relationship to elapsed time — the perfusion
series are acquired 1.4 minutes from the T1CE yet show the largest displacement,
while FLAIR is 39 minutes away and shows the smallest.

> **⚠ Revised 2026-08-09.** An earlier version of this document attributed that
> separation to **EPI geometric distortion absorbed into a rigid fit**. That
> reading was subsequently tested and **does not hold**, and it should not be
> cited. The separation rests on a gap of **0.48 mm**, whereas the spread *within
> a single acquisition* — where geometry and head position are identical — is
> **1.14 mm (DTI) and 2.82 mm (DSC)**. A registration-noise null test on
> same-acquisition pairs returns only **0.36 mm**, so the registration itself is
> sound; the comparison simply cannot resolve an effect that small. EPI field-of-
> view centres are also offset **23–27 mm** from T1CE against 0–0.4 mm for T1/T2,
> which is an uncontrolled variable in the comparison.
>
> **Distortion is expected on physical grounds for EPI at 3 T, but no measurement
> in this dataset demonstrates it.**

**What is established, and it is the quantity that matters for analysis:**
EPI → T1CE registration carries **1.1–2.8 mm of map-dependent uncertainty**,
measured directly from the spread across maps derived from a single acquisition.
Whatever its cause, that uncertainty is real and is *not* captured by the fitted
rotation and translation above. **Quantitative values sampled from ADC, DWI, FA
and the perfusion maps therefore carry more spatial uncertainty than those from
T1, T1CE, T2 and FLAIR**, and any analysis leaning on them should say so.

A deformable stage restricted to the phase-encode direction is the candidate
remedy, and retrospective fieldmap-free approaches exist in the literature. None
is applied here: an unconstrained intensity-driven fit can silently warp lesion
tissue to match the reference, and two open questions remain — how such methods
are validated without undistorted ground truth, and whether they apply to
**derived** parametric maps when the source EPI volumes were not retained.

### 5.3 FLAIR is 2D and gapped

20 slices, 5 mm thick at 6.25 mm spacing — 20% of tissue was never imaged.
Upsampling to the 1 mm grid does not recover it.

---

## 6. Verification performed

| Check | Result |
|---|---|
| Registration reproducibility | Rebuilt from a clean clone on a different machine; all ten transforms reproduced to the reported decimal |
| Brain mask | HD-BET; 1711 mL, plausible; tumour fully enclosed, verified visually |
| Slice mapping (IMA → NIfTI k) | Established by **physical geometry**, not index arithmetic — see §7 |
| Registration QC | Whole-brain checkerboard and edge overlays, several axial levels per modality, levels chosen by brain coverage rather than lesion position |

---

## 7. Slice correspondence was verified geometrically

Addressing the reviewer's point 5. The relationship was **not** inferred from
the numbers being close.

`src/bts/verify_slice_mapping.py` computes, for every DICOM instance, the
physical centre of that slice from `ImagePositionPatient` and
`ImageOrientationPatient`:

```
centre_LPS = IPP + (Columns-1)/2 · PixelSpacing[1] · row_dir
                 + (Rows-1)/2    · PixelSpacing[0] · col_dir
```

converts it to RAS, and finds the NIfTI slice whose physical centre (from the
NIfTI affine) is nearest. Result on series 89:

| | |
|---|---|
| DICOM instances / NIfTI slices | 192 / 192 |
| Maximum centre-to-centre residual | **0.0004 mm** |
| Median residual | 0.0002 mm |
| One-to-one (no NIfTI slice claimed twice) | **yes** |
| Distinct values of (InstanceNumber − k) | **{1}** — a single constant |
| Ordering | both ascending, −43.1 → 147.5 mm RAS |

The offset is constant at exactly 1 across all 192 slices, the mapping is
bijective, and slice ordering is preserved with no reorientation flip. All six
biopsy markers were re-checked against this geometric mapping and agree.

An independent confirmation exists: all six marked film panels were rendered
from the reconstructed volume and compared against the photographs
anatomically, and the display orientation was itself established by measurement
rather than assumption (mutual information across all eight dihedral transforms;
the correct one wins unanimously on all six panels). An earlier version of this
pipeline had the display mirrored left–right, which was detected and corrected
this way — which is precisely why orientation is now measured per case rather
than assumed.
