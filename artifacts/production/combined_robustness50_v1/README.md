# Combined robustness-50 runner

This external runner evaluates only the locked `multiprompt_test` cohort (50 cases), after Stage 06 completes. It produces separate Stage-07 jitter and Stage-08 ten-point sensitivity artifacts for post-selection States 3, 4, and 5.

It does not modify `src/` or `scripts/`. The runner partitions patients 13/13/12/12 across workers. For each patient it loads MRI once, builds the union of ten sensitivity points and six realized jitter positions, deduplicates by realized voxel coordinate, shares LoRA candidates across all three states, and caches identical axial stability candidates. State 5 applies the existing `center_failed_v1` runtime adapter.

The central jitter prompt is verified to be one of the ten sensitivity points for all 50 locked cases. Results retain separate state/stage artifacts and are finalized into per-state summaries and paired State3↔4, State4↔5, and State3↔5 comparisons.

Run only after Stage 06 PASS and runtime parity is recorded:

```bash
cd /workspace/sajjad/sam_bts
bash runs/production/combined_robustness50_v1/run_4gpu.sh
```

The 50-case jitter analysis is secondary; it is not the full 250-case test protocol.
