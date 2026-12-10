# Results traceability

Every reported number is backed by a frozen artifact. This page maps each result
group to its files and to the script that regenerates the table. The
machine-readable checks live in `scripts/verify_results.py`; the tables are
rebuilt by `tools/tables/build_tables.py` into `artifacts/tables/`.

## 1. Result groups

| Result | Artifact | Generated table |
|---|---|---|
| Validation, States 2–5 | `artifacts/metrics/prod_val_summary.json` | `table_validation.tex` |
| Test, States 2–5 + fallback chain | `prod_test_state{2,3,4,5}_summary.json`, `prod_test_fallback_5_4_3_summary.json` | `table_test.tex` |
| Failure transfer on test | `prod_test_failure_audit_all_states.json` | — |
| Ten-point and ±2 mm analyses | `robust50_state{3,4,5}_summary.json` | `table_robustness.tex` |
| State-5 cost decomposition | `artifacts/analysis/final_state5_timing_v1/timing_state5.json` | `table_timing.tex` |
| Twelve candidates, validation | `artifacts/production/candidate_diagnostics_val_v1/candidate_diagnostics_val_summary.json` | `table_candidates.tex` |
| Reference-based selection ceilings | same | `table_oracle.tex` |
| Selection accuracy and regret | same | `table_selection.tex` |
| Effective fusion weights | `artifacts/production/fusion_weight_audit_val_v1/fusion_weight_audit_val_summary.json` | `table_weights.tex` |
| Uniform-initialisation trajectory | `artifacts/production/fusion_uniform_train10_v1/weight_trajectory.json` | `table_uniform.tex` |
| Per-partition characteristics | `artifacts/manifest/split_stats.json` | `table_partitions.tex` |
| Classical baselines | `artifacts/classical/*.json` | — |
| Adaptation and fusion histories | `artifacts/checkpoints/*/lora_history.json`, `fusion_history.json` | — |
| Paired Dice, State 5 vs 3 | `prod_test_state5_minus_state3_paired_dice.csv` / `.png` | — |
| Case-wise comparison | `artifacts/analysis/statewise_test_comparison_v1/` | — |
| Low-Dice audit | `artifacts/analysis/low_dice_state45_visuals_v1/` | — |

## 2. What is *not* in `artifacts/`

- The candidate cache and the prediction set. They are regenerable; see
  `docs/REPRODUCIBILITY.md`.
- The model weights. See `artifacts/checkpoints/`.
- Private-case images, coordinates and reports. See
  `docs/ETHICS_AND_PRIVACY.md`.
- The intermediate `runs/` tree. Only the final summaries, per-patient records
  and locks are frozen here.

## 3. Rebuilding the tables

```bash
python3 tools/tables/build_tables.py
# -> artifacts/tables/*.tex and artifacts/tables/tables.md
```

The generated LaTeX uses `booktabs`. The per-partition table
(`table_partitions.tex`) summarises the split from `split_stats.json`.
