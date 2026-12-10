# Generated tables

Everything here is produced by

```bash
python3 tools/tables/build_tables.py
```

from the frozen JSON in `artifacts/`. Do not edit these files by hand; edit the
builder and rerun.

| File | Content |
|---|---|
| `table_validation.tex` | validation results |
| `table_test.tex` | test results and the fallback chain |
| `table_robustness.tex` | ten-point and ±2 mm analyses |
| `table_timing.tex` | State-5 cost decomposition |
| `table_candidates.tex` | the twelve candidates on validation |
| `table_oracle.tex` | reference-based selection ceilings |
| `table_selection.tex` | selection accuracy and regret |
| `table_weights.tex` | effective fusion weights |
| `table_uniform.tex` | uniform-initialisation trajectory |
| `table_partitions.tex` | per-partition characteristics |
| `tables.md` | all of the above in Markdown |

`table_partitions.tex` summarises the split from `split_stats.json`; rerun the
builder after a manifest change.
