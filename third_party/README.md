# Third-party source

## `sam2_local_source_v1.zip`

A snapshot of the SAM 2 source tree used for the reported results.

- Upstream: <https://github.com/facebookresearch/sam2>
- Commit: `2b90b9f5ceec907a1c18123530e92e794ad901a4`
- Files: 103
- Source-tree SHA-256: `d93664d763bde7e2115a555baaba58c7f6762ebbbbad220c4d20e7d13e414071`
- Bundle SHA-256: `ec784afec59cb8343eb4245475896f46a6abe8e520e453fd9e6e6b2eafa5625f`
- Licence: Apache 2.0 (`LICENSE-SAM2`); the upstream `LICENSE` file is not
  present in the bundle itself.

The bundle is kept for provenance and for reproducing the exact video
predictor behaviour. The supported installation route is still
`scripts/setup_env.sh`, which clones the same commit. The zip is not a Python
package; do not add it to `PYTHONPATH`.

## Why a snapshot

The paper's implementation section refers to "the official SAM 2.1" checkpoint.
Between the start and the end of the project the upstream repository changed;
the production run recorded the commit and a source-tree hash in
`artifacts/production/source_lock.json`. The snapshot makes that identity
auditable even if the upstream repository moves or disappears.
