# center_failed_v1

This directory is outside the source-hash tree. `bundle/train` and `bundle/val`
are immutable derived stability inputs: unchanged packets are symlinks to raw
Stage-03 packets; packets with one or more `center_failed` modality are rewritten
only by clipping that modality's six relative-volume values to `[0, 1]`.

Raw Stage-03 artifacts, candidates, LoRA checkpoint, and source tree are never
modified. `HOTFIX_LOCK.json` and `audit.json` bind the rule, input source lock,
script hash, packet counts, and before/after hashes for every changed packet.

Run Stage 04 only with:

```bash
cd /workspace/sajjad/sam_bts
bash runs/production/hotfix_center_failed_v1/run_stage04_repaired.sh
```

The standard `scripts/stages/04_train_fusion.sh` must not be used for this run,
because it would read the unrepaired Full-Fusion stability artifacts.

Before any State-5 online validation, test, sensitivity, or private inference,
the same `center_failed_v1` rule must be applied to the in-memory stability
bundle before `build_inputs`. That runtime adapter must be separately locked and
its SHA-256 recorded before test results are observed.

## Online State-5 runtime contract

The offline derived bundle repairs Stage-03 inputs for Full Fusion training. If
validation selects `state5`, online stability packets generated later for test,
independent jitter, location sensitivity, or the private case must receive the
same post-lock rule. Use the corresponding external launcher in this directory:

```bash
bash runs/production/hotfix_center_failed_v1/run_06_run_locked_test.sh
bash runs/production/hotfix_center_failed_v1/run_07_run_jitter.sh
bash runs/production/hotfix_center_failed_v1/run_08_run_sensitivity.sh
bash runs/production/hotfix_center_failed_v1/run_09_run_private_sub01.sh
```

Each launcher opts in through `SAM_BTS_CENTER_FAILED_HOTFIX=1`. Its
`sitecustomize.py` wraps only `sam21.evaluation.make_stability_many`; for a
modality whose runtime diagnostics say `center_failed=true`, it clips the six
`relative_volume_changes` to `[0,1]`. All other stability features, central
candidates, SAM propagation, and source files remain unchanged. Runtime
provenance records the hotfix identifier and SHA-256 hashes of the lock and
adapter. Do not use these launchers for ordinary State-4 evaluation.

## Validation-selection contract

Do **not** use the standard Stage-05 launcher. Use:

```bash
bash runs/production/hotfix_center_failed_v1/run_stage05_repaired.sh
```

It evaluates State 5 from `bundle/val`, then creates
`runs/metrics/prod_val_hotfix_center_failed_v1_binding.json` immediately after
the pre-test selection lock. The sidecar binds the selection-lock SHA-256,
source SHA-256, hotfix-lock SHA-256, deterministic identity of the repaired
validation packet set, and LoRA/Full-Fusion checkpoint hashes. The external
launchers for stages 06--09 verify this binding automatically only if State 5
was selected.

Stage 05 is deliberately non-resumable: its external launcher refuses any
existing canonical `prod_val*` or frozen-validation shard under `runs/metrics`.
It never removes prior outputs. After validation finalization, the binding tool
verifies all four worker provenance files point to `bundle/val`, and verifies
that Full Fusion's `fusion_run_config.json` records `bundle/train` and
`bundle/val` with the locked source hash before it creates the selection
sidecar.

## Fusion source-drift compatibility

The external launchers for Stages 04--09 set
`SAM_BTS_ALLOW_FUSION_SOURCE_DRIFT=1`. This is a scoped compatibility mode for
Fusion loader/trainer revisions: it preserves artifact, data, point, and
checkpoint checks while relaxing only global source-SHA equality for downstream
Fusion consumption. Producer stages retain strict locking by default. Fusion
provenance records this mode explicitly.

### Stage-04 epoch budget

Before any Fusion validation/test result was observed, Stage 04 was fixed to
nine epochs: stages 1/2/3 are epochs 1--3, 4--6, and 7--9.  The epoch-1
checkpoints produced under the prior 12-epoch budget remain stage-1 checkpoints
and are resumed from epoch 2.  This decision and the launcher hash are recorded
in `HOTFIX_LOCK.json`.
