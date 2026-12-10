# Checkpoints

The weights are **not** stored in Git. This directory contains everything
needed to identify and verify them:

- `CHECKPOINT_MANIFEST.json` — file names, sizes, SHA-256, selected epoch and
  role of every checkpoint used by the reported results.
- `lora_main/` — LoRA training history, per-epoch/per-rank evaluation records,
  run configuration and the selection metadata.
- `fusion_basic_main/`, `fusion_full_main/` — fusion training history, the
  selection record (epoch 7 for State 4, epoch 8 for State 5) and the run
  configuration.
- `HOTFIX_LOCK.json` — the `center_failed` repair lock used for State 5.

## How to obtain the weights

The weights are available from the corresponding author on reasonable request.
Unpack the archive so that the paths match the manifest:

```
checkpoints/
├── sam2.1_hiera_base_plus.pt
├── lora_main/lora_best.pt
├── fusion_basic_main/fusion_final.pt
└── fusion_full_main/fusion_final.pt
```

Then verify:

```bash
bash scripts/fetch_checkpoints.sh --verify-only
```

If you train from scratch, the pipeline writes the same names under
`runs/checkpoints/`; copy or symlink them into `checkpoints/` or set
`BTS_CHECKPOINT_ROOT`.

## Why the base SAM 2.1 checkpoint is separate

`sam2.1_hiera_base_plus.pt` is distributed by Meta under the SAM 2 licence. It
is not redistributed here; download it from the official SAM 2 release and
check the SHA-256 above. `scripts/setup_env.sh` prints the expected value.
