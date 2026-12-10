"""Stage 0: raw Siemens study -> anonymised BraTS-style NIfTI.

Usage:
    python -m bts.convert data/RESTRICTED_STUDY derivatives/nifti --subject sub-01
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

from bts.series_select import STRUCTURAL, PHYSIO, pick_best, scan_study

# Tags carrying direct identifiers. dcm2niix writes a BIDS sidecar; we strip
# these from it so nothing identifying leaves the machine with the images.
PHI_SIDECAR_KEYS = [
    "PatientName", "PatientID", "PatientBirthDate", "PatientSex", "PatientWeight",
    "PatientAge", "AccessionNumber", "InstitutionName", "InstitutionAddress",
    "InstitutionalDepartmentName", "ReferringPhysicianName", "PerformingPhysician",
    "PerformingPhysicianName", "OperatorsName", "StationName", "DeviceSerialNumber",
    "ProcedureStepDescription", "StudyID",
]


def _dcm2niix_bin() -> str:
    local = os.path.join(os.path.dirname(sys.executable), "dcm2niix")
    return local if os.path.exists(local) else "dcm2niix"


def convert_series(series_dir: str, out_dir: str, stem: str) -> str | None:
    """Convert one series directory to <out_dir>/<stem>.nii.gz. Returns the path."""
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            _dcm2niix_bin(),
            "-b", "y",       # BIDS sidecar
            "-ba", "y",      # anonymise the sidecar
            "-z", "y",       # gzip
            "-f", stem,
            "-o", tmp,
            series_dir,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"dcm2niix failed for selected series (exit {r.returncode}): "
                               f"{r.stderr[-400:]}")
        produced = sorted(f for f in os.listdir(tmp) if f.endswith(".nii.gz"))
        if not produced:
            print(f"  ! {stem}: dcm2niix produced nothing\n{r.stdout[-400:]}{r.stderr[-400:]}")
            return None
        # Multiple outputs are clinically ambiguous (for example multi-echo).
        # A role-specific caller must choose with metadata; never choose by byte size.
        if len(produced) != 1:
            raise RuntimeError(f"dcm2niix produced {len(produced)} NIfTIs for one selected series")
        chosen = produced[0]
        base = chosen[: -len(".nii.gz")]

        dst_nii = os.path.join(out_dir, f"{stem}.nii.gz")
        shutil.copy2(os.path.join(tmp, chosen), dst_nii)

        side = os.path.join(tmp, base + ".json")
        if os.path.exists(side):
            with open(side) as fh:
                meta = json.load(fh)
            for k in PHI_SIDECAR_KEYS:
                meta.pop(k, None)
            with open(os.path.join(out_dir, f"{stem}.json"), "w") as fh:
                json.dump(meta, fh, indent=2)

        if len(produced) > 1:
            print(f"    ({stem}: dcm2niix split into {len(produced)} files, kept largest)")
        return dst_nii


def select_roles(best: dict, roles=None) -> tuple[list[str], list[str]]:
    """Return selected roles and required roles without performing conversion."""
    explicit_roles = roles is not None
    selected = list(roles) if explicit_roles else list(STRUCTURAL) + [
        role for role in PHYSIO if best.get(role) is not None]
    return selected, (selected if explicit_roles else list(STRUCTURAL))


def convert_study(study_dir: str, out_root: str, subject: str, roles=None) -> dict:
    """Convert all required roles atomically; never leave a partial subject."""
    series = scan_study(study_dir)
    best = pick_best(series)
    roles, required = select_roles(best, roles)
    missing = [role for role in required if best.get(role) is None]
    if missing:
        raise RuntimeError("required roles missing: " + ", ".join(missing))
    os.makedirs(out_root, exist_ok=True)
    final_dir = os.path.join(out_root, subject)
    if os.path.exists(final_dir):
        raise FileExistsError(f"refusing to overwrite existing subject output: {final_dir}")
    stage_dir = tempfile.mkdtemp(prefix=f".{subject}.staging-", dir=out_root)
    manifest = {"subject": subject, "series": {}}
    try:
        for role in roles:
            selected = best[role]
            path = convert_series(selected.path, stage_dir, f"{subject}_{role}")
            if path is None:
                raise RuntimeError(f"conversion produced no image for required role {role}")
            # Export only non-identifying, role-level metadata.
            manifest["series"][role] = {
                "series_number": selected.series_number,
                "n_slices": selected.n_slices,
                "spacing": [*selected.pixel_spacing, selected.slice_thickness],
                "frame_of_reference": selected.frame_of_reference,
                "nifti": os.path.basename(path),
            }
        with open(os.path.join(stage_dir, f"{subject}_manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=2)
        os.replace(stage_dir, final_dir)
        return manifest
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study_dir")
    ap.add_argument("out_root")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--roles", nargs="*", default=None)
    a = ap.parse_args()
    convert_study(a.study_dir, a.out_root, a.subject, a.roles)


if __name__ == "__main__":
    main()
