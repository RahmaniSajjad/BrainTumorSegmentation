# Contributing

Thank you for considering a contribution. This repository is a research
artifact tied to a submitted manuscript, so the bar for
changing the **results pipeline** is higher than for documentation, tooling and
bug fixes.

## Ground rules

1. **Do not commit patient data.** No DICOM, no NIfTI from the private cases,
   no film photographs, no marker overlays, no screenshots that show the
   private MRI. The `.gitignore` covers the known paths; check your diff.
2. **Do not commit model checkpoints or large volumes.** They are distributed
   separately; see `artifacts/checkpoints/README.md`.
3. **Do not change a reported number without changing its artifact.** Every
   headline value is checked by `scripts/verify_results.py`. If a change to the
   code alters a result, the frozen artifact and the separately submitted
   manuscript must be updated together, with a note in `CHANGELOG.md`.
4. **Keep the protocol frozen.** Split sizes (876/125/250), seed 42, the
   40-patient early-stopping subset, the 50-patient sensitivity subset, the
   threshold 0.5 and the 26-connected component rule are part of the protocol.
   Changes need a new protocol version and a new artifact directory.

## Development workflow

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements/method-cpu.txt -r requirements/dev.txt
bash scripts/setup_env.sh          # optional: SAM 2.1 for GPU work

make lint
make test
make verify
```

## Pull requests

- One logical change per pull request.
- Explain *why*, not only *what*.
- For a code change that can affect results: state which artifacts and which
  documents are affected, and attach the output of `make verify`.
- For a new experiment: add a directory under `artifacts/` with a `README.md`
  that records the command, the code commit, the checkpoint hashes, the input
  manifest hash and the random seeds.

## Reporting a problem

Use the GitHub issue tracker. For a security or privacy problem, do **not**
open a public issue; follow `SECURITY.md`.
