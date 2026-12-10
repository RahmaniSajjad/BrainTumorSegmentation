# Ethics and privacy

## 1. Why this file exists

The research uses three private clinical cases in addition to the public BraTS
2021 data. Patient 1 is identifiable:

- the patient's name is printed on the film photographs used to reconstruct the
  biopsy coordinates;
- the 1 mm T1 volume reconstructs a recognisable face;
- the DICOM filenames, the film panels, the marker overlays and the click tool
  all carry the same identity.

The repository therefore follows a strict separation: **code and public-data
results are published; private images, coordinates and identifiers are not.**

## 2. What is in the repository

- The preprocessing *code* for the private cases (`private_preprocessing/bts/`).
- The public BraTS 2021 artifacts and per-patient metrics.
- The implementation of the method and the evaluation code.

## 3. What is deliberately excluded

- Raw DICOM, NIfTI and any preprocessed volumes.
- Film photographs and any crop of them.
- `derivatives/click/`, `derivatives/markers/`, `derivatives/qc/markers/` and
  the browser click tool's output.
- Every private-case report, coordinate and prediction mask. The private case is
  described numerically in the manuscript only; no private-case result file is
  distributed with this repository.

The `.gitignore` covers the known paths, and `scripts/check_repo.py` fails the
build if a known private path is tracked.

## 4. Re-running the private pipeline

The private pipeline needs the original DICOM and the reconstructed biopsy
coordinates. Configure:

```bash
export BTS_PRIVATE_ROOT=/authorised/path
export BTS_SUB01_PREPROC=$BTS_PRIVATE_ROOT/sub-01/preproc
export BTS_SUB01_MARKERS=$BTS_PRIVATE_ROOT/sub-01/sub-01_biopsy-labels.json
```

Then:

```bash
PYTHONPATH=private_preprocessing .venv-preproc/bin/python -m bts.preprocess ...
python3 scripts/run_sub01.py --device cuda:0
```

Read `private_preprocessing/docs/PIPELINE.md` first; it records the
preprocessing stages and the registration parameters. The private data must stay
in the authorised environment: never copy volumes, masks or film images into a
Git working tree.

## 5. If PHI is exposed

Do not open a public issue and do not quote the content. Contact the
corresponding author and the first author, and follow `SECURITY.md`. Deleting
the file in a new commit is not enough: Git history keeps it. A history rewrite
(for example `git filter-repo`) and a force-push are required.

## 6. Clinical-use disclaimer

This is research software. It is not a medical device, has not been validated
for clinical use, and must not be used for diagnosis or treatment decisions.
