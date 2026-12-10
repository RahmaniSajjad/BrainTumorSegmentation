# Data

## 1. Public data: BraTS 2021

The quantitative results use the **labelled training portion** of the
RSNA-ASNR-MICCAI Brain Tumor Segmentation Challenge 2021:

- 1,251 pre-operative adult glioma patients from multiple centres and scanners.
- Four co-registered sequences: T1, T1ce, T2, FLAIR.
- Expert reference labels: 1 = necrotic/non-enhancing core (NCR/NET),
  2 = peritumoural oedema (ED), 4 = enhancing tumour (ET), 0 = background.
- Skull-stripped, co-registered to a common anatomical template, resampled to
  `240 x 240 x 155` with 1 mm isotropic voxels, LPS orientation.

The data are **not** redistributed in this repository. Download them from the
challenge after accepting its terms:

- Synapse: <https://www.synapse.org/Synapse:syn25829067>
- Kaggle mirror used in this project: `dschettler8845/brats-2021-task1`
  (the script checks `KAGGLE_USERNAME` and `KAGGLE_KEY`).

```bash
export KAGGLE_USERNAME=...
export KAGGLE_KEY=...
python3 scripts/dl_brats.py
```

Please also cite Menze et al. (2015), Bakas et al. (2017) and Baid et al. (2021);
see `docs/CITATION.bib`.

## 2. Expected layout

The code expects one directory per patient under `data/brats2021/`:

```
data/brats2021/
├── BraTS2021_00000/
│   ├── BraTS2021_00000_t1.nii.gz
│   ├── BraTS2021_00000_t1ce.nii.gz
│   ├── BraTS2021_00000_t2.nii.gz
│   ├── BraTS2021_00000_flair.nii.gz
│   └── BraTS2021_00000_seg.nii.gz
├── BraTS2021_00002/
...
```

Override the location without editing code:

```bash
export BTS_BRATS_ROOT=/path/to/brats2021
```

`src/paths.py` reads `BTS_ROOT`, `BTS_BRATS_ROOT`, `SAM21_CKPT` and `SAM21_CFG`
from the environment; the defaults are repository-relative.

## 3. What was audited

`artifacts/production/brats_nifti_inventory_v1.json` records, for all **6,255**
NIfTI files used (four sequences + label for 1,251 patients): resolved path,
size, mtime, inode, shape, affine and a SHA-256. The inventory hash is bound
into `artifacts/production/source_lock.json`; every stage verifies coverage and
identity in a fail-closed way.

The audit confirmed:

- identical shape and affine across the four sequences of each patient;
- 1 mm isotropic voxels and LPS orientation;
- consistent non-zero support across sequences;
- the label values 0/1/2/4 expected by the protocol.

For a full byte-level re-verification:

```bash
python3 scripts/stage_source_lock.py --verify-data-content
```

## 4. Split and point banks

The split is fixed at patient level with seed 42:

| Partition | Patients | Purpose |
|---|---:|---|
| Training | 876 | LoRA adaptation and fusion training |
| Validation | 125 | early stopping, state selection |
| Test | 250 | one locked evaluation |

Splitting is stratified by whole-tumour volume quartile and by the presence of
ET and NCR/NET. The per-partition summary is in
`artifacts/manifest/split_stats.json` and is reproduced as a table by
`make verify` / `tools/tables/build_tables.py`.

Point banks (built from the reference mask, never given to the model):

| Bank | Cases | Points per case | Construction |
|---|---:|---:|---|
| `points_train.json` | 876 | 20 | 10 near-boundary (≤3 mm), 10 inner, region-balanced |
| `points_val.json` | 125 | 2 | one near-boundary, one inner (fixed) |
| `points_test.json` | 250 | 10 | 5 near-boundary, 5 inner; main point chosen deterministically |

The main test point is selected inside each stratification cell by a
deterministic function of the patient identifier and seed 42, before any model
output is seen. The 40-patient early-stopping subset and the 50-patient
sensitivity subset are locked in `manifest_v1.json`.

## 5. Private clinical data

Three private cases were processed for this research. They are **not** in this
repository and must not be added to it:

- raw DICOM (4,276 files for patient 1), film photographs, marker overlays;
- NIfTI volumes and preprocessed derivatives;
- segmentation masks and any rendering that contains the private MRI.

Patient 1 is identifiable: the patient name is printed on the film panels and
the 1 mm T1 volume reconstructs a recognisable face. Only aggregated, non-image
no private-case image, coordinate or result file is included in the repository.

See `docs/ETHICS_AND_PRIVACY.md` for the policy and for how to run the private
pipeline in an authorised environment.

## 6. Data and code availability

The BraTS 2021 data are publicly available from the RSNA-ASNR-MICCAI BraTS 2021
challenge. The private clinical data are not publicly available because of
patient privacy; the preprocessing code can be run only in an authorised
environment with the original data. The code, split manifest, point banks and
all reported result artifacts are available at
`https://github.com/RahmaniSajjad/BrainTumorSegmentation`.
