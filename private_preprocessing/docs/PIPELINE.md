# Private-case preprocessing pipeline

This package converts the raw DICOM of an authorised private case into
co-registered, normalised NIfTI volumes and the associated quality-control
figures. It is the code used for the private clinical case in the reported study.
The raw data, intermediate volumes and markers are **not** part of the
repository.

## Environment

```bash
python3 -m venv .venv-preproc
. .venv-preproc/bin/activate
pip install -r requirements/preprocessing.txt
```

or `bash private_preprocessing/scripts/setup_env.sh` from the repository root.
All commands below assume:

```bash
export ROOT=/path/to/single-point-bts
export PYTHONPATH=$ROOT/private_preprocessing
export BTS_PRIVATE_ROOT=/authorised/path/to/private-case
```

## Stage order

### 1. Survey and series selection

Inspect the study and rank the series by anatomical coverage, orientation,
resolution and contrast:

```bash
python -m bts.series_select "$BTS_PRIVATE_ROOT/study"
python private_preprocessing/scripts/survey_dicom.py "$BTS_PRIVATE_ROOT/study"
```

Select four structural series: T1, T1ce, T2 and FLAIR. T1ce is the reference
space for every later step; no atlas transform is used
(`docs/REGISTRATION_METHOD.md`).

### 2. DICOM → NIfTI

```bash
python -m bts.convert "$BTS_PRIVATE_ROOT/study" "$BTS_PRIVATE_ROOT/nifti" \
    --subject sub-01
```

`bts.convert` writes one NIfTI per selected series and keeps the acquisition
geometry. Identifying information is removed from the shareable side files.

### 3. Brain mask

```bash
python -m bts.brain_extract "$BTS_PRIVATE_ROOT/nifti/sub-01/t1ce.nii.gz" \
    "$BTS_PRIVATE_ROOT/nifti/sub-01/brainmask.nii.gz" --tta
```

HD-BET is used through the `HD-BET` package. Check the mask volume and the
brain boundary before continuing.

### 4. Bias correction, registration and normalisation

```bash
python -m bts.preprocess "$BTS_PRIVATE_ROOT/nifti/sub-01" \
    "$BTS_PRIVATE_ROOT/preproc/sub-01" \
    --subject sub-01 \
    --brain-mask "$BTS_PRIVATE_ROOT/nifti/sub-01/brainmask.nii.gz"
```

The output contains `t1`, `t1ce`, `t2` and `flair` in the native T1ce grid,
the brain mask, the rigid transforms and a QC report. The exact registration
parameters are recorded in `docs/REGISTRATION_METHOD.md`.

### 5. Marker and spectroscopy labels

When the biopsy films have been reconstructed and the MRS boxes are available:

```bash
python -m bts.ingest_markers "$BTS_PRIVATE_ROOT/markers/sub-01_biopsy-labels.json" \
    "$BTS_PRIVATE_ROOT/nifti/sub-01" "$BTS_PRIVATE_ROOT/markers/sub-01" \
    --subject sub-01

python -m bts.mrs_anchors "$BTS_PRIVATE_ROOT/study" \
    "$BTS_PRIVATE_ROOT/preproc/sub-01/t1ce.nii.gz" \
    "$BTS_PRIVATE_ROOT/anchors/sub-01" --subject sub-01
```

These labels are auxiliary. The proposed method receives only the four
structural sequences and one positive 3D point.

### 6. Quality control

| Command | Figure |
|---|---|
| `python -m bts.qc_preproc ...` | preprocessed slices, brain mask, intensity |
| `python -m bts.qc_registration ...` | checkerboard and edge overlap |
| `python -m bts.qc_markers ...` | marker positions (private, do not commit) |
| `python -m bts.qc_anchors ...` | MRS anchor placement (private) |

Review the registration at several axial levels before using a point. A point
is accepted only when its location is defensible on the T1ce grid; otherwise
the case is documented as not having a usable point and is not run.

## Expected output

```
preproc/sub-01/
├── t1.nii.gz
├── t1ce.nii.gz
├── t2.nii.gz
├── flair.nii.gz
├── brainmask.nii.gz
├── transforms/
└── qc_report.json
```

## Privacy

Everything under `BTS_PRIVATE_ROOT` is protected health information. Never copy
it into the repository. The `.gitignore` excludes the known derivative paths,
and `scripts/check_repo.py` fails if a private figure is tracked. See
`docs/ETHICS_AND_PRIVACY.md`.

## Historical record

The chronological engineering log, including rejected alternatives and the
repair history, is kept in the authorised working environment. It is not part
of the public repository because it contains patient paths and intermediate
results.
