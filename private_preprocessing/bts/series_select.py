"""Classify the series of a raw Siemens brain study into modality roles.

Selection is driven by DICOM attributes, not directory names: series numbers and
folder names differ between studies, but ImageType / ContrastBolusAgent /
InversionTime are stable across the protocol.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import pydicom

# Roles we want out of a study. The four structural ones mirror BraTS; the rest
# are the physiological maps this protocol adds on top.
STRUCTURAL = ["t1", "t1ce", "t2", "flair"]
PHYSIO = ["adc", "rcbv", "rcbf", "ttp", "mtt", "fa", "dwi"]
ROLES = STRUCTURAL + PHYSIO


@dataclass
class SeriesInfo:
    path: str
    n_files: int
    description: str
    image_type: list[str]
    series_number: int
    rows: int
    cols: int
    n_slices: int
    slice_thickness: float
    pixel_spacing: tuple[float, float]
    inversion_time: float | None
    echo_time: float | None
    repetition_time: float | None
    contrast_agent: str
    frame_of_reference: str
    roles: list[str] = field(default_factory=list)

    @property
    def is_3d_iso(self) -> bool:
        return self.slice_thickness > 0 and self.slice_thickness <= 1.5

    @property
    def voxel_volume(self) -> float:
        return self.pixel_spacing[0] * self.pixel_spacing[1] * max(self.slice_thickness, 1e-6)


def _num(ds, kw, default=None):
    v = getattr(ds, kw, None)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def read_series(series_dir: str) -> SeriesInfo | None:
    """Read one series directory into a SeriesInfo, or None if it holds no DICOM."""
    files = sorted(
        glob.glob(os.path.join(series_dir, "*.IMA"))
        + glob.glob(os.path.join(series_dir, "*.dcm"))
        + glob.glob(os.path.join(series_dir, "*.DCM"))
    )
    if not files:
        return None
    try:
        ds = pydicom.dcmread(files[0], stop_before_pixels=True, force=True)
    except Exception:
        return None
    if getattr(ds, "Modality", None) != "MR":
        return None

    image_type = [str(x).upper() for x in getattr(ds, "ImageType", [])]
    ps = getattr(ds, "PixelSpacing", None)
    pixel_spacing = (float(ps[0]), float(ps[1])) if ps else (0.0, 0.0)

    # Distinct slice locations, not file count: perfusion and diffusion series
    # repeat the same geometry across phases / b-values / directions.
    locations = set()
    for f in files:
        try:
            d = pydicom.dcmread(f, stop_before_pixels=True, force=True,
                                specific_tags=["SliceLocation", "ImagePositionPatient"])
        except Exception:
            continue
        loc = getattr(d, "SliceLocation", None)
        if loc is None:
            ipp = getattr(d, "ImagePositionPatient", None)
            loc = tuple(round(float(x), 3) for x in ipp) if ipp else None
        if loc is not None:
            locations.add(round(float(loc), 3) if not isinstance(loc, tuple) else loc)

    return SeriesInfo(
        path=series_dir,
        n_files=len(files),
        description=str(getattr(ds, "SeriesDescription", "")),
        image_type=image_type,
        series_number=int(getattr(ds, "SeriesNumber", -1) or -1),
        rows=int(getattr(ds, "Rows", 0) or 0),
        cols=int(getattr(ds, "Columns", 0) or 0),
        n_slices=len(locations) or len(files),
        slice_thickness=_num(ds, "SliceThickness", 0.0) or 0.0,
        pixel_spacing=pixel_spacing,
        inversion_time=_num(ds, "InversionTime"),
        echo_time=_num(ds, "EchoTime"),
        repetition_time=_num(ds, "RepetitionTime"),
        contrast_agent=str(getattr(ds, "ContrastBolusAgent", "") or "").strip(),
        frame_of_reference=str(getattr(ds, "FrameOfReferenceUID", "") or ""),
    )


def assign_roles(s: SeriesInfo) -> list[str]:
    """Every role this series is a candidate for. Ranking happens in pick_best."""
    d = s.description.lower()
    it = s.image_type
    roles: list[str] = []

    derived = "DERIVED" in it
    original = "ORIGINAL" in it

    # --- physiological / derived maps: ImageType is authoritative ---
    if "ADC" in it:
        roles.append("adc")
    if "RELCBV" in it:
        roles.append("rcbv")
    if "RELCBF" in it:
        roles.append("rcbf")
    if "TTP" in it:
        roles.append("ttp")
    if "RELMTT" in it:
        roles.append("mtt")
    # ColFA is an RGB directional map, not a scalar FA volume -> exclude.
    if "FA" in it and "COLFA" not in "".join(it) and "colfa" not in d:
        roles.append("fa")
    if "TRACEW" in it:
        roles.append("dwi")

    # Anything derived that matched above is done; don't let it also claim a
    # structural role (e.g. a TRACEW EPI must never be picked as "t2").
    if roles:
        return roles

    # --- structural ---
    # FLAIR: inversion recovery with a long TI and a long TE.
    if s.inversion_time and s.inversion_time > 1500 and (s.echo_time or 0) > 60:
        roles.append("flair")
    elif "dark-fluid" in d or "tirm" in d or "flair" in d:
        roles.append("flair")

    if original and not roles:
        is_t1w = bool(re.search(r"\bt1", d))
        is_t2w = bool(re.search(r"\bt2", d))
        # Fall back to contrast weighting when the description is uninformative.
        if not (is_t1w or is_t2w) and s.echo_time and s.repetition_time:
            is_t1w = s.echo_time < 20 and s.repetition_time < 800
            is_t2w = s.echo_time > 60 and s.repetition_time > 2000

        if is_t1w:
            roles.append("t1ce" if s.contrast_agent else "t1")
        elif is_t2w:
            # Multi-echo T2 mapping is a quantitative series, not a T2w volume.
            if "measurment" not in d and "measurement" not in d:
                roles.append("t2")

    return roles


def _score(s: SeriesInfo, role: str) -> tuple:
    """Higher is better. Prefer whole-brain coverage, then isotropy, then in-plane res."""
    localizer = 1 if "localizer" in s.description.lower() else 0
    # Axial acquisitions are the convention for these pipelines; sagittal/coronal
    # T1/T2 exist in this protocol and should lose to their axial counterparts.
    axial = 1 if re.search(r"tra|ax", s.description.lower()) else 0
    return (-localizer, s.n_slices >= 40, axial, -s.voxel_volume, s.n_slices, s.series_number)


def pick_best(series: list[SeriesInfo]) -> dict[str, SeriesInfo]:
    """One series per role, best-scoring wins."""
    for s in series:
        s.roles = assign_roles(s)
    chosen: dict[str, SeriesInfo] = {}
    for role in ROLES:
        cands = [s for s in series if role in s.roles]
        if cands:
            chosen[role] = max(cands, key=lambda s: _score(s, role))
    return chosen


def scan_study(study_dir: str) -> list[SeriesInfo]:
    out = []
    for name in sorted(os.listdir(study_dir)):
        p = os.path.join(study_dir, name)
        if os.path.isdir(p):
            si = read_series(p)
            if si is not None:
                out.append(si)
    return out
