"""آزمون تفکیکی: تفاوت باقی‌مانده بین _train_step و مسیر رسمی از کجاست؟
سه مسیر روی همان state رسمی (precompute=False):
  B1: رسمی کامل (add_new_points + propagate fwd + rev)  — مرجع
  A2: مسیر آموزش اما روی state رسمی st2 (در inference_mode)
مقایسه‌ی فریم‌به‌فریم B1 در برابر A2 ⇒ اگر فقط فریم‌های rev اختلاف داشته‌ند،
ریشه = منطق بانک مشترک در جهت rev؛ اگر همه، ریشه = عددی‌سازی.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib

from paths import BRATS_ROOT, VIEWS
from sam21.core import normalize_volume, volume_to_frames, point_to_frame
from sam21.core import init_state_from_frames as core_init_state
from sam21 import lora as L


def main():
    dev = "cuda:0"
    from sam2.build_sam import build_sam2_video_predictor
    from paths import SAM21_CKPT, SAM21_CFG
    model = build_sam2_video_predictor(SAM21_CFG, SAM21_CKPT, device=dev,
                                       apply_postprocessing=False)
    model.eval()

    m = json.load(open("runs/manifest/manifest_v1.json"))
    points = json.load(open("runs/manifest/points_val.json"))
    case = m["split"]["val"][0]
    p = points[case]["points"][0]
    ijk = tuple(p["ijk"])

    v = "axial"
    vol = normalize_volume(nib.load(
        os.path.join(BRATS_ROOT, case, f"{case}_t1ce.nii.gz")).get_fdata().astype(np.float32))
    frames_full = volume_to_frames(vol, v)
    trc = point_to_frame(ijk, v)
    t0 = trc[0]
    T = frames_full.shape[0]
    half = L.CLIP_SLICES // 2
    lo, hi = t0 - half, t0 + half
    pad_lo, pad_hi = max(0, -lo), max(0, hi - T)
    lo_c, hi_c = max(0, lo), min(T, hi)
    frames = frames_full[lo_c:hi_c]
    if pad_lo or pad_hi:
        frames = np.pad(frames, ((pad_lo, pad_hi), (0, 0), (0, 0), (0, 0)))
    t_clip = t0 - lo_c + pad_lo
    TC = frames.shape[0]

    # ---------- مسیر B1: رسمی ----------
    with torch.inference_mode():
        st2 = core_init_state(model, frames, precompute=False)
        model.add_new_points_or_box(
            inference_state=st2, frame_idx=t_clip, obj_id=1,
            points=np.array([[trc[2], trc[1]]], dtype=np.float32),
            labels=np.array([1], dtype=np.int32),
        )
        b1 = {}
        for out in model.propagate_in_video(st2, start_frame_idx=t_clip, reverse=False):
            fi, _, logits = out
            b1[fi] = logits[0, 0].float().cpu()
        for out in model.propagate_in_video(st2, start_frame_idx=t_clip, reverse=True):
            fi, _, logits = out
            b1[fi] = logits[0, 0].float().cpu()

    # ---------- مسیر A2: منطق آموزش، روی state جدید، در inference_mode ----------
    with torch.inference_mode():
        st3 = core_init_state(model, frames, precompute=False)
        points_t = torch.tensor([[trc[2], trc[1]]], dtype=torch.float32, device=dev)
        labels = torch.tensor([1], dtype=torch.int32, device=dev)
        video_H, video_W = st3["video_height"], st3["video_width"]
        points_n = points_t / torch.tensor([video_W, video_H], device=dev,
                                           dtype=torch.float32)
        points_n = points_n * model.image_size
        output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        a2 = {}
        feats = model._get_image_feature(st3, frame_idx=t_clip, batch_size=1)
        _, _, cvf, cvp, fs = feats
        point_inputs = {"point_coords": points_n.unsqueeze(0),
                        "point_labels": labels.unsqueeze(0)}
        cur = model.track_step(
            frame_idx=t_clip, is_init_cond_frame=True,
            current_vision_feats=cvf, current_vision_pos_embeds=cvp, feat_sizes=fs,
            point_inputs=point_inputs, mask_inputs=None,
            output_dict=output_dict, num_frames=TC,
            track_in_reverse=False, run_mem_encoder=True)
        # فشرده‌سازی state مطابق _run_single_frame_inference رسمی (bf16)
        cur["maskmem_features"] = cur["maskmem_features"].to(torch.bfloat16).to(dev)
        output_dict["cond_frame_outputs"][t_clip] = cur
        # رسمی برای فریم prompt: high_res (1024) → interpolate به 240
        a2[t_clip] = cur["pred_masks_high_res"][0, 0].float().cpu()
        for direction in ("fwd", "rev"):
            rng = (range(t_clip + 1, TC) if direction == "fwd"
                   else range(t_clip - 1, -1, -1))
            for fi in rng:
                f2 = model._get_image_feature(st3, frame_idx=fi, batch_size=1)
                _, _, cvf2, cvp2, fs2 = f2
                out_f = model.track_step(
                    frame_idx=fi, is_init_cond_frame=False,
                    current_vision_feats=cvf2, current_vision_pos_embeds=cvp2,
                    feat_sizes=fs2, point_inputs=None, mask_inputs=None,
                    output_dict=output_dict, num_frames=TC,
                    track_in_reverse=(direction == "rev"), run_mem_encoder=True)
                # فشرده‌سازی state مطابق رسمی (bf16)
                out_f["maskmem_features"] = out_f["maskmem_features"].to(
                    torch.bfloat16).to(dev)
                output_dict["non_cond_frame_outputs"][fi] = out_f
                # رسمی برای فریم‌های غیر-prompt: low_res (256) → interpolate به 240
                a2[fi] = out_f["pred_masks"][0, 0].float().cpu()

    # ---------- مقایسه در ۲۴۰ (خروجی رسمی همین رزولوشن است؛ آموزش ۱۰۲۴→۲۴۰) ----------
    fwd_d, rev_d, prompt_d = [], [], []
    for fi in sorted(a2):
        if fi not in b1:
            continue
        a = a2[fi]
        if a.shape[-2:] != (st2["video_height"], st2["video_width"]):
            a = F.interpolate(a[None, None], size=(st2["video_height"], st2["video_width"]),
                              mode="bilinear", align_corners=False)[0, 0]
        a = a.sigmoid()  # رسمی: interpolate روی logits سپس sigmoid
        b = b1[fi].sigmoid()
        d = float((a - b).abs().max())
        (prompt_d if fi == t_clip else
         fwd_d if fi > t_clip else rev_d).append((fi, d))
    print(f"[prompt] max|Δ| = {prompt_d[0][1]:.6f}")
    print(f"[fwd   ] n={len(fwd_d)} max|Δ| = {max(d for _, d in fwd_d):.6f} "
          f"mean = {np.mean([d for _, d in fwd_d]):.6f}")
    print(f"[rev   ] n={len(rev_d)} max|Δ| = {max(d for _, d in rev_d):.6f} "
          f"mean = {np.mean([d for _, d in rev_d]):.6f}")
    worst = sorted(rev_d, key=lambda x: -x[1])[:5]
    print("[rev worst 5]:", worst)


if __name__ == "__main__":
    main()
