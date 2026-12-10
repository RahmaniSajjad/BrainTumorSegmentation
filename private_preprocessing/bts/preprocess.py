"""Stage 1: co-registration, bias correction, brain extraction, normalisation.

Target space is the native T1ce grid (1 mm isotropic), not an atlas. The biopsy
markers were clicked on that grid, so working there keeps them at exactly the
voxel they were placed at -- resampling labels through an atlas transform would
blur a 3 mm sphere that is already the uncertain part of the pipeline.

Why registration is needed even though every series shares a FrameOfReferenceUID:
the UID means they share a scanner coordinate origin, not that the anatomy is
aligned. This study runs from 17:35 to 19:39, so head motion between sequences
is certain. The shared frame gives a very good *initialisation*; rigid
registration removes the residual motion.

Order of operations:
    N4 bias correction -> rigid registration to T1ce -> resample
    -> brain mask from T1ce -> apply -> z-score within mask

N4 comes first because a smooth multiplicative field biases the intensity
statistics that mutual information is computed from.

Usage:
    python -m bts.preprocess derivatives/nifti/sub-01 derivatives/preproc/sub-01 --subject sub-01
"""
from __future__ import annotations

import argparse
import json
import os
import time
import tempfile
import shutil

import numpy as np
import SimpleITK as sitk

REFERENCE_ROLE = "t1ce"
# Roles registered to the reference. Derived perfusion/diffusion maps are
# registered through their own geometry rather than assumed aligned.
MOVING_ROLES = ["t1", "t2", "flair", "adc", "dwi", "rcbv", "rcbf", "ttp", "mtt", "fa"]


def n4_correct(img: sitk.Image, shrink: int = 4, mask: sitk.Image | None = None) -> sitk.Image:
    """N4 bias field correction. The field is estimated on a shrunk image and
    applied at full resolution -- same result, far cheaper."""
    f = sitk.Cast(img, sitk.sitkFloat32)
    if mask is None:
        mask = sitk.OtsuThreshold(f, 0, 1, 200)
    small = sitk.Shrink(f, [shrink] * f.GetDimension())
    small_mask = sitk.Shrink(mask, [shrink] * mask.GetDimension())

    corr = sitk.N4BiasFieldCorrectionImageFilter()
    corr.SetMaximumNumberOfIterations([50, 50, 30, 20])
    corr.Execute(small, small_mask)
    log_field = corr.GetLogBiasFieldAsImage(f)
    return f / sitk.Exp(log_field)


def rigid_register(fixed: sitk.Image, moving: sitk.Image) -> tuple[sitk.Transform, dict]:
    """6-DOF rigid registration, Mattes MI, multi-resolution.

    Initialised from the images' existing physical-space alignment: both come
    from the same session and share a frame of reference, so the header geometry
    already places them within a few millimetres.
    """
    f = sitk.Cast(fixed, sitk.sitkFloat32)
    m = sitk.Cast(moving, sitk.sitkFloat32)

    init = sitk.CenteredTransformInitializer(
        f, m, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY)

    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.15, seed=42)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=250,
        gradientMagnitudeTolerance=1e-6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1])
    R.SetSmoothingSigmasPerLevel([2, 1, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(init, inPlace=False)

    tf = R.Execute(f, m)
    return tf, {"metric": float(R.GetMetricValue()),
                "iterations": int(R.GetOptimizerIteration()),
                "stop": R.GetOptimizerStopConditionDescription()}


def resample(moving: sitk.Image, reference: sitk.Image, transform: sitk.Transform,
             interp=sitk.sitkLinear, default=0.0) -> sitk.Image:
    return sitk.Resample(moving, reference, transform, interp, default,
                         sitk.sitkFloat32)


EXPECTED_BRAIN_ML = (900, 2000)   # adult brain incl. mass effect; outside this, distrust


def load_brain_mask(path: str, reference: sitk.Image) -> sitk.Image:
    """Load an externally computed brain mask (HD-BET, SynthStrip, manual)."""
    m = sitk.ReadImage(path)
    m = sitk.Cast(m > 0, sitk.sitkUInt8)
    same_geometry = (m.GetSize() == reference.GetSize() and
                     np.allclose(m.GetSpacing(), reference.GetSpacing(), rtol=0, atol=1e-6) and
                     np.allclose(m.GetOrigin(), reference.GetOrigin(), rtol=0, atol=1e-6) and
                     np.allclose(m.GetDirection(), reference.GetDirection(), rtol=0, atol=1e-6))
    if not same_geometry:
        m = sitk.Resample(m, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0,
                          sitk.sitkUInt8)
    return m


def brain_mask(t1ce: sitk.Image) -> sitk.Image:
    """Fallback brain extraction from the reference volume.

    Otsu -> largest connected component -> closing -> hole filling -> erosion.
    On a post-contrast T1 this does NOT work: skull marrow and scalp fat are as
    bright as brain, so the largest component is the whole head (measured 2918 mL
    on sub-01 against an expected ~1400 mL). Kept only as a last resort -- prefer
    passing --brain-mask from HD-BET or SynthStrip.
    """
    f = sitk.Cast(t1ce, sitk.sitkFloat32)
    sm = sitk.CurvatureFlow(f, timeStep=0.06, numberOfIterations=4)
    m = sitk.OtsuThreshold(sm, 0, 1, 128)
    m = sitk.BinaryMorphologicalOpening(m, [2, 2, 2])
    cc = sitk.ConnectedComponent(m)
    cc = sitk.RelabelComponent(cc, sortByObjectSize=True)
    m = sitk.BinaryThreshold(cc, 1, 1, 1, 0)
    m = sitk.BinaryMorphologicalClosing(m, [5, 5, 5])
    m = sitk.BinaryFillhole(m)
    m = sitk.BinaryErode(m, [1, 1, 1])
    return m


def zscore(img: sitk.Image, mask: sitk.Image) -> sitk.Image:
    a = sitk.GetArrayFromImage(sitk.Cast(img, sitk.sitkFloat32))
    mk = sitk.GetArrayFromImage(mask).astype(bool)
    vals = a[mk & np.isfinite(a)]
    if vals.size < 100:
        return img
    mu, sd = float(vals.mean()), float(vals.std())
    out = np.where(mk, (a - mu) / max(sd, 1e-6), 0.0).astype(np.float32)
    r = sitk.GetImageFromArray(out)
    r.CopyInformation(img)
    return r


def run(nifti_dir: str, out_dir: str, subject: str, skip_n4: bool = False,
        brain_mask_path: str | None = None) -> dict:
    required_roles = ("t1", "t1ce", "t2", "flair")
    missing = [role for role in required_roles if not os.path.isfile(
        os.path.join(nifti_dir, f"{subject}_{role}.nii.gz"))]
    if missing:
        raise SystemExit(f"required modalities missing; refusing partial subject: {missing}")
    final_out = os.path.abspath(out_dir)
    if os.path.exists(final_out):
        raise SystemExit(f"refusing to overwrite existing output: {final_out}")
    parent = os.path.dirname(final_out)
    os.makedirs(parent, exist_ok=True)
    stage_out = tempfile.mkdtemp(prefix=f".{subject}.staging-", dir=parent)
    out_dir = stage_out
    ref_path = os.path.join(nifti_dir, f"{subject}_{REFERENCE_ROLE}.nii.gz")

    print(f"reference: {REFERENCE_ROLE}")
    ref_raw = sitk.ReadImage(ref_path)
    t0 = time.time()
    ref = ref_raw if skip_n4 else n4_correct(ref_raw)
    print(f"  N4 on reference: {time.time()-t0:.1f}s")

    if brain_mask_path:
        mask = load_brain_mask(brain_mask_path, ref)
        mask_src = os.path.basename(brain_mask_path)
    else:
        mask = brain_mask(ref)
        mask_src = "otsu-fallback"
    sitk.WriteImage(sitk.Cast(mask, sitk.sitkUInt8),
                    os.path.join(out_dir, f"{subject}_brainmask.nii.gz"))
    nvox = int(sitk.GetArrayFromImage(mask).sum())
    sp = ref.GetSpacing()
    ml = nvox * sp[0] * sp[1] * sp[2] / 1000
    flag = "" if EXPECTED_BRAIN_ML[0] <= ml <= EXPECTED_BRAIN_ML[1] else "  <-- IMPLAUSIBLE"
    print(f"  brain mask ({mask_src}): {nvox} voxels = {ml:.0f} mL{flag}")
    if flag:
        raise RuntimeError(
            f"brain-mask QC failed ({ml:.0f} mL outside {EXPECTED_BRAIN_ML}); "
            "refusing to produce a potentially unsafe subject output")

    sitk.WriteImage(zscore(ref, mask),
                    os.path.join(out_dir, f"{subject}_{REFERENCE_ROLE}.nii.gz"))

    report = {"subject": subject, "reference": REFERENCE_ROLE,
              "brain_voxels": nvox, "brain_ml": round(ml, 1), "brain_mask_source": mask_src,
              "n4": not skip_n4, "registrations": {}}

    for role in MOVING_ROLES:
        p = os.path.join(nifti_dir, f"{subject}_{role}.nii.gz")
        if not os.path.exists(p):
            continue
        t0 = time.time()
        mv = sitk.ReadImage(p)
        if not skip_n4 and role in ("t1", "t2", "flair"):
            mv = n4_correct(mv)
        try:
            tf, info = rigid_register(ref, mv)
        except RuntimeError as e:
            print(f"  {role:6s} REGISTRATION FAILED: {e}")
            report["registrations"][role] = {"error": str(e)}
            if role in required_roles:
                raise RuntimeError(f"required registration failed for {role}") from e
            continue
        res = resample(mv, ref, tf)
        sitk.WriteImage(zscore(res, mask), os.path.join(out_dir, f"{subject}_{role}.nii.gz"))
        sitk.WriteTransform(tf, os.path.join(out_dir, f"{subject}_{role}_to_ref.tfm"))

        par = tf.GetParameters()
        rot_deg = np.degrees(np.linalg.norm(par[:3]))
        trans_mm = float(np.linalg.norm(par[3:6]))
        report["registrations"][role] = {
            "metric": round(info["metric"], 4), "iterations": info["iterations"],
            "rotation_deg": round(float(rot_deg), 2),
            "translation_mm": round(trans_mm, 2), "seconds": round(time.time() - t0, 1),
        }
        print(f"  {role:6s} MI={info['metric']:+.4f}  rot={rot_deg:5.2f}deg  "
              f"trans={trans_mm:5.2f}mm  ({time.time()-t0:.0f}s)")

    with open(os.path.join(out_dir, f"{subject}_preproc.json"), "w") as fh:
        json.dump(report, fh, indent=2)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(stage_out, final_out)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nifti_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--skip-n4", action="store_true")
    ap.add_argument("--brain-mask", default=None,
                    help="External brain mask (HD-BET / SynthStrip). Strongly recommended: "
                         "the built-in Otsu fallback fails on post-contrast T1.")
    a = ap.parse_args()
    run(a.nifti_dir, a.out_dir, a.subject, a.skip_n4, a.brain_mask)


if __name__ == "__main__":
    main()
