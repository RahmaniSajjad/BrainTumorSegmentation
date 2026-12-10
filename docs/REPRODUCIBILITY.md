# Reproducibility

This document is the complete recipe. The frozen artifacts in `artifacts/` are
the evidence for the reported results; you do **not** need to rerun the
full chain to verify the reported numbers. Rerunning is needed only to produce
new results or new checkpoints.

## 1. At a glance

| Item | Value |
|---|---|
| OS | Linux (Ubuntu 22.04 on the production machine) |
| Python | 3.10.12 |
| PyTorch | 2.14.0+cu130 |
| CUDA | 13.0 |
| Base model | SAM 2.1 Hiera Base+ (official checkpoint) |
| SAM 2 commit | `2b90b9f5ceec907a1c18123530e92e794ad901a4` |
| Seed | 42 everywhere |
| Data | BraTS 2021 training, 1,251 patients |
| Split | 876 / 125 / 250 (patient level) |
| Threshold | 0.5, fixed before testing |
| Component rule | 26-connected WT component containing the point |

## 2. Environment

```bash
git clone https://github.com/RahmaniSajjad/BrainTumorSegmentation.git
cd single-point-bts

python3.10 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements/method.txt

# SAM 2.1 at the pinned commit; optionally fetch the base checkpoint
bash scripts/setup_env.sh --download-ckpt
```

`scripts/setup_env.sh` checks the SAM 2.1 commit and the SHA-256 of the base
checkpoint. The expected checkpoint hash is
`a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5`.

The exact package set is in `requirements/method.txt`. For a CPU-only machine
use `requirements/method-cpu.txt`; inference will be impractically slow but the
tests, table builder and document build work.

## 3. Data and manifests

1. Download BraTS 2021 and lay it out as described in `docs/DATA.md`:
   `data/brats2021/<case>/<case>_{t1,t1ce,t2,flair,seg}.nii.gz`.
2. Point the code at it if it is elsewhere:

   ```bash
   export BTS_BRATS_ROOT=/data/brats2021
   ```

3. The split and point banks are **already frozen** in `artifacts/manifest/`.
   Do not regenerate them for a reproduction; stage 00 would rebuild them and
   must yield the same SHA-256 values, which is itself a useful check.

Frozen hashes (also enforced by `scripts/verify_results.py`):

| File | SHA-256 |
|---|---|
| `manifest_v1.json` | `52e716795d2bd6ef098262d673ed522647e1f2f68478d10354544e547af01eee` |
| `points_train.json` | `3fd64232c04208b9f475f3b49dfc1b8127218f2c0afbbfe93e08da2c2a8056b6` |
| `points_val.json` | `3b51df026e3b350a81632f7a21896602b270ae3f26047e3f6bdfd597427a6df4` |
| `points_test.json` | `d46c0a91e0ecc89a9f734cb9b9548358ab34668655bb69e67a30928c692bba29` |

The 6,255-file NIfTI inventory is
`artifacts/production/brats_nifti_inventory_v1.json`; its hash is bound into
`artifacts/production/source_lock.json`.

## 4. Checkpoints

The weights are not in Git. `artifacts/checkpoints/CHECKPOINT_MANIFEST.json`
records every file, size, SHA-256 and selected epoch. They are available from
the corresponding author on reasonable request. Key entries:

| File | SHA-256 | Role |
|---|---|---|
| `lora_main/lora_best.pt` | `f57b9c73b93fecc99e9fa86e5a6589eaf770b4f0c83a8d60bacc87f51b4b4f7c` | adapted SAM 2.1 (epoch 7) |
| `fusion_basic_main/fusion_final.pt` | `c771998040adebf0717d44d03ba7401b5cd2f57e086296e80a70deb3b11e20ba` | State 4 (epoch 7) |
| `fusion_full_main/fusion_final.pt` | `a9d3ad70adf7801c54eb6f6b0f39cf2afb7010da2d6e0d9a797645c09b2686a6` | State 5 (epoch 8) |

Place them under `checkpoints/` and run:

```bash
bash scripts/fetch_checkpoints.sh --verify-only
```

## 5. The locked chain

The chain is deliberately sequential: each stage writes a lock and a validator
gate, and the next stage refuses to run on a mismatch. The full commands and
acceptance criteria are in `docs/PIPELINE.md`.

```bash
bash scripts/stages/00_preflight_benchmark.sh   # tests, manifest, 10-point benchmark, source lock
bash scripts/stages/01_train_lora.sh           # up to 12 epochs
bash scripts/stages/02_generate_candidates.sh  # train + val candidates, 12 per point
bash scripts/stages/03_generate_stability.sh   # 6 axial shifts per sequence per point
bash scripts/stages/04_train_fusion.sh         # State 4 and State 5 in parallel
bash scripts/stages/05_select_on_validation.sh # lock the method before test
bash scripts/stages/06_run_locked_test.sh      # one shot on the 250 test patients
bash scripts/stages/07_run_jitter.sh           # 50 patients × 6 shifts
bash scripts/stages/08_run_sensitivity.sh      # 50 patients × 10 points
bash scripts/stages/09_run_private_sub01.sh    # private case, authorised environment only
```

The candidate cache is large. Plan the storage before stage 02.

### Validation before test

`05_select_on_validation.sh` writes
`runs/metrics/prod_val_selection_lock.json` with `test_results_seen` forced to
`false`. Stage 06 refuses to run without it. This is the mechanism that keeps
the test set out of model selection; the post-hoc fallback chain is reported
separately and is labelled as post hoc in both documents.

### What each stage writes

| Stage | Main outputs |
|---|---|
| 00 | `source_lock.json`, `brats_nifti_inventory_v1.json`, `benchmark_gate.json` |
| 01 | `checkpoints/lora_main/lora_best.pt`, `lora_history.json`, per-rank evaluations |
| 02 | `candidates/prod_lora_{train,val}/` (12 probability volumes per point) |
| 03 | `candidates/prod_lora_{train,val}_stab/` (5 stability maps + 6 volume changes) |
| 04 | `checkpoints/fusion_{basic,full}_main/`, histories and selection records |
| 05 | `metrics/prod_val_*`, `prod_val_selection_lock.json` |
| 06 | `predictions/prod_test_*`, `metrics/prod_test_state{2,3,4,5}_*` |
| 07 | `metrics/robust50_jitter_state*_*` |
| 08 | `metrics/robust50_sensitivity_state*_*` |
| 09 | private-case reports only (no images in Git) |

## 6. Verification without rerunning

```bash
python3 scripts/verify_results.py
python3 tools/tables/build_tables.py
```

`verify_results.py` performs 116 checks: split sizes, split disjointness, point
bank sizes, SHA-256 of the manifest and point banks, every headline metric,
the timing decomposition, the fusion weights and the presence of the document
sources. It exits non-zero on any mismatch.

`build_tables.py` rewrites every table from `artifacts/` and is what CI runs.

## 7. Determinism and provenance

- Seed 42 is used for the split, point sampling, the deterministic main-point
  choice, the bootstrap (10,000 resamples) and the registration sampling.
- Candidate and stability packages carry a schema version, the exact point
  coordinates and a SHA-256; stage 02/03 validate them.
- `source_lock.json` binds the code hash (`source_sha256`), the SAM 2.1 commit
  and source-tree hash, the manifest and point banks, and the base checkpoint.
- Every model run writes a `*_run_config.json` with the code hash, versions,
  runtime information, arguments and seed. `artifacts/checkpoints/` keeps these records.

The production code hash is
`1cd93ade7d75d7c42d90a5ef898a26e6dea9dba5f059f3cf03d4b8e13b526845`.
The fusion training code hash is
`edbed53d2fe18494f2e509fca05e878a89363dd2320043122836d5fbe1efd036`.
They differ because the fusion stage added the stability path and the
`center_failed` repair; both are recorded in the run configurations.

These hashes identify the **original production tree**. This release applies
small portability patches (repository-relative paths, optional SAM 2 checkout
for light tests), so a freshly computed `source_sha256` will not equal them.
That is expected: start a new source lock (`python3 scripts/stage_source_lock.py
--initialize`) for a new run. The frozen artifacts and the values they contain
are unaffected.
