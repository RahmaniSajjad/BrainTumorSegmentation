# Pipeline

The production chain is ten stages. Each stage takes a lock, checks the source
lock, validates the previous stage's artifacts and writes its own gate. A
failure stops the chain; nothing repairs or silently substitutes data.

This page is the operational protocol; the claim-to-code mapping is in
`docs/ARCHITECTURE.md`.

## 0. Conventions

- Root: the repository root (`BTS_ROOT`).
- Python: `${BTS_PYTHON:-$ROOT/.venv/bin/python}`.
- Worker devices are selected with `CUDA_VISIBLE_DEVICES`; inside the process
  the code uses `cuda:0`.
- Seed 42; split 876/125/250; early-stopping subset 40; sensitivity subset 50.
- Outputs use the `prod_*` prefix. Historical or smoke outputs never mix with
  them.
- JSON and checkpoint writes are atomic; chunks are disjoint and their union is
  exactly the target split.

## Stage 00 — preflight, tests, benchmark, source lock

```bash
bash scripts/stages/00_preflight_benchmark.sh
```

- Removes invalid leftovers (`cleanup_invalid_artifacts.py --apply`).
- Rebuilds the manifest and point banks (`data.make_manifest --phase all`).
  On a reproduction they must hash to the frozen values.
- Compiles all Python, runs the unit/integration tests, the module tests and the
  synthetic fusion-training test.
- Runs a ten-prompt benchmark on one case; the gate is PASS if it takes at most
  720 s.
- Builds `runs/production/brats_nifti_inventory_v1.json` (6,255 NIfTI files)
  and `runs/production/source_lock.json`.

**Acceptance:** `benchmark_gate.json` has `n_prompts = 10` and
`gate = PASS`; the source lock exists and verifies.

## Stage 01 — LoRA adaptation

```bash
bash scripts/stages/01_train_lora.sh
```

- Four ranks, one patient exactly once per epoch, at most 12 epochs, patience 2.
- 64-slice clip, truncated BPTT every 4 slices; the full 64 slices are
  supervised.
- Early stopping on the 40-patient validation subset, using equal averaging of
  the twelve candidates (State 3 rule).
- A run stopped mid-way resumes only if its provenance matches the source lock.

**Output:** `runs/checkpoints/lora_main/lora_best.pt`,
`lora_history.json`, one `lora_eval_ep*_rank*.json` per rank/epoch.
**Selected epoch:** 7 (validation Dice 0.872 on the 40-patient subset).

## Stage 02 — candidates for train and validation

```bash
bash scripts/stages/02_generate_candidates.sh
```

- Train and validation are split into disjoint chunks, one per worker.
- Each patient uses the first boundary and first inner point (bank index 0/1).
- Each package has 12 probability volumes, the 4×3 real SAM quality scores,
  schema version 2 and coordinates that match the bank.

**Expected:** 1,752 train packages and 250 validation packages.

## Stage 03 — stability features

```bash
bash scripts/stages/03_generate_stability.sh
```

- Same chunks and points.
- Six axial ±2 mm shifts for each of the four sequences; the central axial
  output is shared with stage 02, so 24 extra propagations per point.
- A failure stays in the statistics as a zero volume. The denominator is 6 per
  sequence and 24 overall.

**Output per package:** five stability maps, six relative volume changes, the
central-failure flag and the failure rate.

## Stage 04 — fusion training

```bash
bash scripts/stages/04_train_fusion.sh
```

- State 4 (basic) and State 5 (full) are trained at the same time.
- 12 epochs in three stages of four: view fusion, sequence fusion with stage 1
  frozen, joint fine-tuning.
- Checkpoint selection only in the last four epochs, on all 125 validation
  patients, by patient-mean Dice; HD95 breaks ties.

**Selected:** epoch 7 for State 4, epoch 8 for State 5.

## Stage 05 — validation ladder and method lock

```bash
bash scripts/stages/05_select_on_validation.sh
```

- Four chunks compute States 3, 4 and 5; the frozen States 1–2 are regenerated
  as diagnostic baselines only.
- Selection is restricted to States 3–5: higher patient-mean Dice, then lower
  HD95, then lower cost.
- Writes `runs/metrics/prod_val_selection_lock.json` with
  `test_results_seen = false`.

**This is the last stage allowed to look at validation.** Test is untouched.

## Stage 06 — one locked test

```bash
bash scripts/stages/06_run_locked_test.sh
```

- Refuses to run without the selection lock.
- Runs the selected state as `prod_test`; States 2–4 are reference arms.
- Finalizes the selected arm with the three locked paired comparisons.
- Failures enter Dice/IoU/sensitivity as 0; precision, HD95 and NSD are over
  definable outputs.

**Outputs:** `prod_test_state{2,3,4,5}_summary.json`, the per-patient records,
the failure audit, the paired Dice CSV and the 5→4→3 fallback analysis
(`prod_test_fallback_5_4_3_summary.json`).

## Stage 07 — ±2 mm shift

```bash
bash scripts/stages/07_run_jitter.sh
```

Independent main-point ±2 mm evaluation on the selected method, separate from
the ten-point analysis. 50 patients, 300 shifted prompts.

## Stage 08 — ten-point sensitivity

```bash
bash scripts/stages/08_run_sensitivity.sh
```

The locked 50-patient subset, all ten points per patient (500 prompts). Reports
the within- and between-patient variance decomposition.

## Stage 09 — private case

```bash
bash scripts/stages/09_run_private_sub01.sh
```

- Refuses to overwrite an existing private output.
- Runs States 3–5 at the reconstructed point, six 3 mm and six 4 mm shifts.
- Requires the authorised private environment; no private image is written to
  Git.

**Outputs:** `runs/predictions/sub01_locked/` and `sub01_state_comparison/`.
The private outputs stay in the authorised environment; no private-case image or coordinate is committed.

## Validators

| Validator call | Checks |
|---|---|
| `validate manifest` | split sizes, disjointness, point-bank schema |
| `validate lora` | checkpoint scope, history, per-rank coverage |
| `validate candidates-train/val` | 12 volumes, schema 2, coordinates, coverage |
| `validate stability-train/val` | five maps, six deltas, failure denominators |
| `validate fusion` | selected epoch, validation split, weight range |
| `validate validation` | selection lock, `test_results_seen=false` |
| `validate test` | one lock, exact 250, paired references |
| `validate jitter`, `validate sensitivity` | subset size, prompt count |
| `validate private` | no image leaves the private root |

`scripts/stage_source_lock.py` binds the code hash, SAM 2.1 identity, manifest,
point banks, inventory and base checkpoint; `--verify-data-content` re-hashes
all 6,255 NIfTI files.
