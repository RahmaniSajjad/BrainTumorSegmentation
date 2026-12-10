# single-point-bts

**Single-point volumetric brain-tumour segmentation from multiparametric MRI using an adapted foundation model**

[![CI](https://github.com/RahmaniSajjad/BrainTumorSegmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/RahmaniSajjad/BrainTumorSegmentation/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-lightgrey.svg)](LICENSE-DOCS.md)

Reference implementation and frozen result artifacts for single-point
volumetric brain tumour segmentation with an adapted foundation model
(Sajjad Rahmani, Sharif University of Technology).

The repository contains:

- the reference implementation of the method,
- the immutable BraTS 2021 split and point-bank manifests,
- the per-patient result records behind **every reported number**,
- scripts that rebuild every table and verify the headline values,
- documentation for data, reproducibility and privacy.

> **Status.** Research software, not a medical device. It is not validated for
> clinical use. The private clinical data are not included; see
> [`docs/ETHICS_AND_PRIVACY.md`](docs/ETHICS_AND_PRIVACY.md).

---

## The method in one paragraph

Four co-registered MRI sequences (T1, T1ce, T2, FLAIR) and **one positive 3D
point** are the only input. The target is the 26-connected whole-tumour
component that contains the point. SAM 2.1 Hiera Base+ is adapted to MRI with
low-rank adaptation (LoRA) on the image-encoder attention projections, then the
point is propagated bidirectionally through axial, coronal and sagittal views
of each sequence, giving **twelve candidate probability volumes**. Three ways of
combining them are evaluated: equal averaging (State 3), learned two-level
fusion (State 4) and learned fusion that also uses sequence-specific output
stability under ±2 mm prompt shifts (State 5). A fallback chain over States
5→4→3 is reported as a post-hoc analysis.

```
four volumes + point
        │
        ├─ per sequence, per view ──► SAM 2.1 (LoRA) ──► 12 candidates
        │                                      │
        │                                      └─ ±2 mm shifts ──► stability features
        │
        ├─ Stage 1: view fusion (3D U-Net, convex weights)
        ├─ Stage 2: sequence fusion + stability
        └─ threshold 0.5 ──► 26-connected component containing the point
```

## Headline results

BraTS 2021, 250 held-out test patients, one fixed point per patient. Failures
enter Dice as 0; HD95 and NSD are over definable outputs.

| Configuration | Dice | HD95 (mm) | NSD | Precision | Failure rate |
|---|---:|---:|---:|---:|---:|
| State 2 — frozen model, equal averaging | 0.219 | 68.78 | 0.121 | 0.221 | 0.000 |
| State 3 — adapted model, equal averaging | **0.881** | 5.97 | 0.859 | 0.911 | **0.004** |
| State 4 — learned fusion | 0.863 | **5.46** | **0.880** | 0.909 | 0.028 |
| State 5 — stability-aware fusion | 0.863 | 5.79 | 0.873 | **0.924** | 0.024 |
| Chain 5→4→3 (post hoc) | **0.882** | 5.72 | 0.875 | **0.924** | **0.004** |

Domain adaptation is the main prerequisite: the same averaging rule moves from
Dice 0.188 to 0.879 on validation. Learned fusion improves boundary quality but
introduces rare operational failures; the results show a trade-off rather than a
single winner. Every value above is recomputed from the frozen artifacts by
`make verify`.

## Repository map

```
.
├── src/                    method code
│   ├── sam21/              SAM 2.1 core, LoRA, runner, stability, fusion, metrics
│   ├── data/               split and point-bank construction
│   ├── eval/               evaluation helpers
│   ├── fusion/             fusion package
│   └── private/            private-case inference entry points
├── scripts/                production pipeline, stages 00–09, diagnostics
│   └── stages/             the locked end-to-end chain
├── tests/                  unit and integration tests
├── private_preprocessing/  private-case DICOM → NIfTI → registered pipeline
│   ├── bts/                preprocessing modules
│   ├── docs/               PIPELINE.md, DATA.md, REGISTRATION_METHOD.md
│   └── scripts/            survey_dicom.py, setup_env.sh
├── artifacts/              FROZEN results — the evidence, not regenerated at build
│   ├── manifest/           split_v1, points_train/val/test, case/split stats
│   ├── metrics/            per-patient records and summaries for every run
│   ├── analysis/           case-wise comparison, low-Dice audit, timing
│   ├── production/         source lock, locks, chunk plans, diagnostics
│   ├── checkpoints/        checkpoint metadata and SHA-256 (no weights)
│   └── classical/          historical random-walker / random-forest results
├── docs/                   architecture, pipeline, reproducibility, results,
│                           data and privacy
├── tools/                  table regeneration
├── third_party/            pinned SAM 2.1 source bundle
├── requirements/           exact pins: method, CPU, preprocessing, dev
├── Dockerfile              CPU tooling image
├── docker/Dockerfile.gpu   CUDA 13 + Python 3.10 image
└── Makefile
```

## Quick start

### 1. Verify the reported numbers

```bash
python3 scripts/verify_results.py
```

This reads only `artifacts/` and checks the headline values (validation, test,
fallback chain, robustness, timing, fusion weights). It prints a pass/fail
table and exits non-zero on any mismatch.

### 2. Rebuild the tables

```bash
python3 tools/tables/build_tables.py
```

Writes `artifacts/tables/*.tex` and `artifacts/tables/tables.md` from the frozen
per-patient records. No GPU and no data set are needed.

### 3. Run the tests

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements/method-cpu.txt -r requirements/dev.txt
make test
make lint
```

### 4. Full reproduction

```bash
# 1. environment
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements/method.txt
bash scripts/setup_env.sh                  # SAM 2.1 at the pinned commit

# 2. data (BraTS 2021, registration required)
bash scripts/download_brats.sh             # or follow docs/DATA.md

# 3. checkpoints (available on request)
bash scripts/fetch_checkpoints.sh          # checks SHA-256

# 4. the locked chain
bash scripts/stages/00_preflight_benchmark.sh
bash scripts/stages/01_train_lora.sh
bash scripts/stages/02_generate_candidates.sh
bash scripts/stages/03_generate_stability.sh
bash scripts/stages/04_train_fusion.sh
bash scripts/stages/05_select_on_validation.sh
bash scripts/stages/06_run_locked_test.sh
bash scripts/stages/07_run_jitter.sh
bash scripts/stages/08_run_sensitivity.sh
bash scripts/stages/09_run_private_sub01.sh
```

The full chain is compute-intensive and
is documented step by step in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
The frozen artifacts in `artifacts/` are what the reported results use; you do
**not** need to rerun the chain to verify them.

## Data

BraTS 2021 is public but requires registration. It is **not** redistributed
here. The exact folder layout expected by the code, the audit performed on the
1,251 patients, and the download routes are in [`docs/DATA.md`](docs/DATA.md).

The three private clinical cases are not included. Patient 1 is identifiable;
the film photographs and the 1 mm T1 volume are PHI. See
[`docs/ETHICS_AND_PRIVACY.md`](docs/ETHICS_AND_PRIVACY.md).

## Checkpoints

The adapted SAM 2.1 checkpoint (LoRA) and the two fusion networks are not stored
in Git. Their SHA-256 hashes, training configurations and selection metadata are
in [`artifacts/checkpoints/`](artifacts/checkpoints/) and
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). The weights are available
from the corresponding author on reasonable request;
`scripts/fetch_checkpoints.sh` verifies an archive once you have it.

## What is frozen and what is not

| Frozen (evidence) | Regenerable |
|---|---|
| split manifest, point banks | candidate caches, predictions |
| per-patient metrics for States 2–5 | checkpoints (retrain) |
| fallback chain, 10-point and ±2 mm analyses | tables (from artifacts) |
| candidate diagnostics, fusion weights, timing | |
| source lock and chunk plans | |

Every frozen file has a SHA-256 in `artifacts/CHECKSUMS.sha256`; refresh with
`make checksums` only when you intentionally add a new artifact.

## Documentation

| Document | What it answers |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | how the method maps to code |
| [`docs/PIPELINE.md`](docs/PIPELINE.md) | stages 00–09, inputs, outputs, gates |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | exact environment, data, commands, hashes |
| [`docs/RESULTS.md`](docs/RESULTS.md) | every reported table → artifact + script |
| [`docs/DATA.md`](docs/DATA.md) | BraTS download, layout, audit |
| [`docs/ETHICS_AND_PRIVACY.md`](docs/ETHICS_AND_PRIVACY.md) | private data, PHI, what is excluded |

## Citation

If you use this code, the artifacts or the results, please cite this software.
`CITATION.cff` is GitHub-ready; a BibTeX entry is in
[`docs/CITATION.bib`](docs/CITATION.bib). Please also cite BraTS 2021 and
SAM 2.1 as described in `NOTICE`.

## Licence

- Code: MIT (`LICENSE`).
- Documentation, figures and artifacts: CC BY 4.0 (`LICENSE-DOCS.md`).
- Third-party components keep their own licences (`NOTICE`).

## Contact

Sajjad Rahmani — rahmani.sajjad.dev@gmail.com

Department of Computer Engineering, Sharif University of Technology,
Tehran, Iran.
