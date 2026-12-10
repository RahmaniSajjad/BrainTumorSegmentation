# Validation 12-candidate diagnostic

This external, post-hoc analysis reads only:

- `runs/candidates/prod_lora_val` (250 saved candidate packets),
- BraTS validation segmentations,
- `fusion_weight_audit_val_v1` records, and
- `runs/metrics/prod_val_all_records.json`.

It does not invoke SAM, does not load or modify checkpoints, does not use the
test split, and writes only under this directory plus its dedicated production
logs. `run.sh` uses four low-priority, single-thread CPU workers. It refuses
to begin while it detects an active SAM/pipeline process.

Outputs:

- `candidate_diagnostics_val_records.json`: prompt-level records for all 12
  candidates, flat/hierarchical Oracle, and State 4/5 selection/regret data.
- `candidate_diagnostics_val_summary.json`: patient-level and prompt-level
  tables for standalone candidate metrics, Oracles, and selection diagnostics.
- `part*.json`: resumable worker records.

The hierarchical Oracle necessarily has the same final winning candidate as
flat best-of-12. Its value is the decomposition into best-view-per-modality
and modality selection diagnostics.
