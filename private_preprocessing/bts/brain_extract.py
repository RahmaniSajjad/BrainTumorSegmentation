"""Brain extraction (skull stripping) with HD-BET, single-process.

The bundled `hd-bet` CLI calls nnU-Net with num_processes_preprocessing=4 and
num_processes_segmentation_export=8 -- twelve worker processes. On a 4-core /
7 GB machine those queues deadlock: observed 2h12m elapsed for 5s of CPU with no
output. This wrapper calls predict_single_npy_array instead, which does
everything in the calling process, so there is nothing to deadlock.

HD-BET matters here specifically because it was trained on brains *with tumours*
(and on multiple sequences), unlike classical tools tuned on healthy anatomy.
A large mass distorts the anatomy those tools assume.

Usage:
    python -m bts.brain_extract derivatives/nifti/sub-01/sub-01_t1ce.nii.gz \\
        derivatives/bet/sub-01/sub-01_brainmask.nii.gz
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import SimpleITK as sitk
import torch


def extract(in_path: str, out_mask: str, use_tta: bool = False,
            threads: int | None = None) -> dict:
    from HD_BET.checkpoint_download import maybe_download_parameters
    from HD_BET.hd_bet_prediction import get_hdbet_predictor

    maybe_download_parameters()
    torch.set_num_threads(threads or os.cpu_count() or 4)

    predictor = get_hdbet_predictor(use_tta=use_tta, device=torch.device("cpu"),
                                    verbose=False)

    img = sitk.ReadImage(in_path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)   # z,y,x
    props = {
        "spacing": list(img.GetSpacing())[::-1],           # nnU-Net wants z,y,x
        "sitk_stuff": {
            "spacing": img.GetSpacing(),
            "origin": img.GetOrigin(),
            "direction": img.GetDirection(),
        },
    }

    t0 = time.time()
    seg = predictor.predict_single_npy_array(arr[None], props, None, None, False)
    dt = time.time() - t0

    m = sitk.GetImageFromArray((seg > 0).astype(np.uint8))
    m.CopyInformation(img)
    os.makedirs(os.path.dirname(out_mask) or ".", exist_ok=True)
    sitk.WriteImage(m, out_mask)

    sp = img.GetSpacing()
    nvox = int((seg > 0).sum())
    ml = nvox * sp[0] * sp[1] * sp[2] / 1000.0
    print(f"brain mask: {nvox} voxels = {ml:.0f} mL   ({dt:.0f}s)")
    print(f"wrote {out_mask}")
    return {"voxels": nvox, "ml": ml, "seconds": dt}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    ap.add_argument("output_mask")
    ap.add_argument("--tta", action="store_true",
                    help="Test-time augmentation: better, ~8x slower. Off by default on CPU.")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    extract(a.input, a.output_mask, a.tta, a.threads)


if __name__ == "__main__":
    main()
