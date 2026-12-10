# Scripts

## Build and verify (no GPU)

| Script | Purpose |
|---|---|
| `verify_results.py` | 116 checks of the headline numbers against `artifacts/` |
| `check_repo.py` | privacy, size and layout audit before a commit |
| `make_checksums.sh` | refresh `artifacts/CHECKSUMS.sha256` |
| `setup_env.sh` | clone SAM 2.1 at the pinned commit `pip install -e` |
| `fetch_checkpoints.sh` / `.py` | verify (or unpack) the checkpoint archive |
| `download_brats.sh` | Kaggle download helper; see `docs/DATA.md` |

## Production pipeline

`stages/00…09` is the locked chain. Run them in order; each one validates the
previous stage and writes a lock. See `docs/PIPELINE.md`.

## Evaluation and diagnostics

| Script | Purpose |
|---|---|
| `run_validation.py` | validation ladder, finalizer and method lock |
| `run_test.py` | one locked test evaluation |
| `run_jitter.py` | ±2 mm shifts on the selected method |
| `run_sensitivity.py` | ten points per patient on the 50-patient subset |
| `run_sub01.py` | private case, authorised environment only |
| `gen_candidates.py` | 12 probability volumes per point |
| `gen_stability.py` | five stability maps + six volume changes |
| `eval_frozen.py` | frozen States 1–2 diagnostic baselines |
| `finalize_evaluation.py`, `finalize_jitter.py` | aggregate parts and bootstrap |
| `stage_source_lock.py` | build/verify the provenance lock |
| `validate_artifacts.py` | stage gate; never repairs, stops on mismatch |
| `make_chunks.py` | disjoint compute chunks |
| `benchmark_gate.py` | ten-prompt preflight timing gate |
| `test_modules.py`, `test_fusion_train.py` | synthetic module and fusion tests |
| `probe_timing.py` | State-5 timing decomposition |
| `cleanup_invalid_artifacts.py` | remove invalid leftovers before stage 00 |

## Preprocessing

`private_preprocessing/` contains the DICOM →
NIfTI → registration → brain extraction → normalisation pipeline used for the
private case. It has its own dependencies in
`requirements/preprocessing.txt`.
