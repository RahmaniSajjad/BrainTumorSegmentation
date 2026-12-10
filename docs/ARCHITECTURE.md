# Architecture

This document connects each claim in the method and reported results to the
code that implements it.

## 1. Data flow

```
BraTS 2021 NIfTI
      │
      ├─ make_manifest.py ──► split (876/125/250) + point banks
      │
      ├─ core.normalize_volume ──► per-sequence z-score in the brain, clip ±5,
      │                            map to [0,255], background 0, 3 identical channels
      │
      ├─ core.volume_to_frames + point_to_frame ──► 3 views × 4 sequences,
      │                                             point mapped to slice + (x=col, y=row)
      │
      ├─ runner.CaseRunner.run_prompts ──► 12 candidate probability volumes
      │        (SAM 2.1, bidirectional propagation, memory reset between prompts)
      │
      ├─ stability.py + jitter.py ──► 6 axial ±2 mm shifts per sequence
      │        (only axial; the central axial output is shared with the candidates)
      │
      ├─ fusion_inputs.build_inputs ──► per-voxel features (probability, logit,
      │        entropy, physical distance to point, distance to guide slice,
      │        3-view agreement, SAM quality score, one-hot view/sequence)
      │
      ├─ fusion.HierarchicalFusion ──► stage 1: view weights α (softmax),
      │                                stage 2: sequence weights β (softmax)
      │
      └─ core.postprocess ──► threshold 0.5 + 26-connected component containing p
```

## 2. Module map

| Module | Responsibility |
|---|---|
| `src/paths.py` | repository-relative roots, environment overrides, protocol constants (seed, split sizes, threshold, labels, clip length) |
| `src/sam21/core.py` | checkpoint loading (frozen and LoRA-adapted), normalisation, view assembly, affine point mapping, WT component, post-processing, Dice |
| `src/sam21/runner.py` | `CaseRunner`: one prompt through one sequence/view; embedding reuse; `simple_fusion` (equal average of 12) |
| `src/sam21/lora.py` | LoRA injection on Hiera attention `qkv`/`proj`; 64-slice clip; weighted Dice+BCE; truncated BPTT; distributed training; early stopping |
| `src/sam21/stability.py` | exact ±2 mm physical offsets, realised displacement, failure policy, online stability statistics, entropy |
| `src/sam21/jitter.py` | the 7-position (centre + 6 shifts) analysis |
| `src/sam21/fusion.py` | two-stage convex fusion networks, weight normalisation, fusion loss (Dice + BCE + point + TV) |
| `src/sam21/fusion_inputs.py` | feature construction shared by training and inference; candidate/stability loaders |
| `src/sam21/fusion_train.py` | 3-stage training (views, sequences, joint), validation selection, checkpoint writing |
| `src/sam21/evaluation.py` | locked-test evaluation, learned-fusion inference, memory/time snapshots, selection-lock validation |
| `src/sam21/metrics.py` | Dice, IoU, sensitivity, precision, relative volume error, HD95, NSD, patient-level bootstrap, Wilcoxon |
| `src/sam21/provenance.py` | code hash, SAM 2.1 identity, run configuration records |
| `src/data/make_manifest.py` | patient-level stratified split, point banks, per-case statistics, geometry audit |
| `src/private/` | private-case entry points |
| `private_preprocessing/bts/` | DICOM selection, conversion, bias correction, registration, HD-BET, normalisation, QC |
| `scripts/` | stage wrappers, validators, diagnostics, lock scripts |
| `tests/` | contract tests for geometry, metrics, failure policy, stability, privacy, timing |

## 3. Invariants enforced by tests and validators

1. **Patient-level split.** No patient appears in two partitions. The manifest
   audit and `scripts/verify_results.py` check this.
2. **Target definition.** The target is `C26(WT, p)`, the 26-connected
   whole-tumour component containing the point. The same function is used in
   training (`lora.build_clip`), inference (`core.postprocess`) and evaluation.
3. **Point geometry.** A physical point maps to exactly one slice and one
   `(x=column, y=row)` pair in each view; the inverse map returns it to the
   native grid. Tested in `tests/test_geometry_contract.py` and against the
   official SAM 2 predictor (`IoU 0.9997` for the prompt path).
4. **Prompt isolation.** Each candidate is generated with an independent prompt;
   only image embeddings are reused. Memory state is reset between prompts
   (`tests/test_candidate_cache_identity.py`, `tests/test_perturbation_contract.py`).
5. **Exact shifts.** The six shifts are exactly ±2 mm in physical space, not
   ±2 voxels; realised displacement is recorded. Tested in
   `tests/test_perturbation_contract.py`.
6. **Failure policy.** An empty output, or an output without a 26-component
   containing the point, is an operational failure: Dice = 0 in the main
   analysis, the run is never replaced by the nearest or largest component.
   Tested in `tests/test_metrics_contract.py` and the validator.
7. **Convex fusion.** Both stages output softmax weights, so the fused
   probability is a convex combination; the network cannot add an independent
   mask. Tested in `tests/test_probability_and_tv_contract.py`.
8. **Stability separation.** Axial stability features enter only stage 2, so
   they are not attributed to the coronal and sagittal views. State 4 uses the
   same networks without the stability package.
9. **Test isolation.** `prod_val_selection_lock.json` is written with
   `test_results_seen=false` before stage 06; stage 06 refuses otherwise.
10. **Privacy.** Private-case images and markers are never written into a
    package that is committed; `tests/test_private_atomic_privacy.py` checks the
    sanitiser.

## 4. Entry points

| Task | Command |
|---|---|
| split + point banks | `python -m data.make_manifest --phase all --workers 32` |
| adapt SAM 2.1 | `torchrun --nproc_per_node=4 src/sam21/lora.py ...` (see `scripts/stages/01_train_lora.sh`) |
| generate candidates | `python scripts/gen_candidates.py ...` |
| generate stability | `python scripts/gen_stability.py ...` |
| train fusion | `python -m sam21.fusion_train --version full ...` |
| validate / select | `python scripts/run_validation.py ...` |
| locked test | `python scripts/run_test.py ...` |
| robustness | `python scripts/run_jitter.py`, `python scripts/run_sensitivity.py` |
| private case | `python scripts/run_sub01.py ...` |

The stage wrappers are the supported interface; the individual scripts expose
more flags and are meant for debugging.

## 5. What is deliberately not modular

The method is one controlled combination, not a framework. The twelve
candidates, the 7-position stability package and the two fusion stages share a
fixed schema (`schema_version`) and fixed feature order. Changing the schema
invalidates the frozen candidate/stability packages, so it requires a new
artifact directory and a new release. This is intentional: it keeps the
reported numbers auditable.
