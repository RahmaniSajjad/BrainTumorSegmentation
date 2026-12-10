# Changelog

All notable changes to this repository are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] — 2026-12-11

First release of the reference implementation and the frozen result artifacts.

### Added

- Reference implementation of single-point volumetric whole-tumour
  segmentation: SAM 2.1 Hiera Base+ with encoder-only LoRA, three views, four
  sequences, twelve candidates, hierarchical fusion and stability-aware fusion.
- Frozen BraTS 2021 split manifest (876/125/250, seed 42) and the three point
  banks (20 per training patient, 2 per validation patient, 10 per test
  patient).
- Per-patient result records and summaries for States 2–5, the 5→4→3 fallback
  chain, the 10-point and ±2 mm analyses, candidate diagnostics, fusion-weight
  audits, the uniform-initialisation diagnostic and the State-5 timing run.
- Build tooling (`Makefile`), result verification
  (`scripts/verify_results.py`), repository audit (`scripts/check_repo.py`) and
  artifact checksums.
- Documentation: architecture, pipeline, reproducibility, results
  traceability, data and privacy.
- CI workflows for lint, tests and artifact verification.

### Notes

- Model checkpoints are not stored in Git; their SHA-256 hashes are recorded in
  `artifacts/checkpoints/` and `docs/REPRODUCIBILITY.md`.
- Private clinical data and private-case results are excluded for patient
  privacy reasons.
