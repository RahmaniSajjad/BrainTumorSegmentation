"""آزمون اعتبارسنجی مسیر آموزش دوطرفه (lora.py _train_step) در برابر
مسیر رسمی استنتاج SAM 2.1 (add_new_points + propagate_in_video دو جهت).

پیش‌فرض: مدل frozen (بدون LoRA) ⇒ خروجی‌ها باید یکسان باشند اگر
(output_dict مشترک بین جهت‌ها + ترتیب fwd سپس rev) معادل رفتار رسمی باشد.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
import torch.nn.functional as F

from paths import BRATS_ROOT, MODALITIES, VIEWS
from sam21.core import (load_video_predictor, normalize_volume, volume_to_frames,
                        point_to_frame)
from sam21 import lora as L


def main():
    dev = "cuda:0"
    # مدل آموزشی بدون compile (همان که _train_step می‌بیند)
    from sam2.build_sam import build_sam2_video_predictor
    from paths import SAM21_CKPT, SAM21_CFG
    model = build_sam2_video_predictor(SAM21_CFG, SAM21_CKPT, device=dev,
                                       apply_postprocessing=False)
    model.eval()  # frozen؛ فقط اعتبارسنجی مسیر

    m = json.load(open(os.path.join("runs/manifest/manifest_v1.json")))
    points = json.load(open("runs/manifest/points_val.json"))
    case = m["split"]["val"][0]
    p = points[case]["points"][0]
    ijk = tuple(p["ijk"])

    results = {}
    for v in VIEWS:
        mod = "t1ce"
        nii_path = os.path.join(BRATS_ROOT, case, f"{case}_{mod}.nii.gz")
        import nibabel as nib
        vol = normalize_volume(nib.load(nii_path).get_fdata().astype(np.float32))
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

        # ---- مسیر A: _train_step بدون گرادیان (مسیر آموزش lora.py) ----
        imgs = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0
        imgs = imgs.permute(1, 0, 2, 3).to(dev)
        imgs = F.interpolate(imgs, size=(model.image_size, model.image_size),
                             mode="bilinear", align_corners=False, antialias=True)
        mean = torch.tensor([x / 255.0 for x in (123.675, 116.28, 103.53)],
                            device=dev)[:, None, None]
        std = torch.tensor([x / 255.0 for x in (58.395, 57.12, 57.375)],
                           device=dev)[:, None, None]
        imgs = (imgs - mean) / std

        st = L._train_state(model, imgs, frames.shape[1], frames.shape[2])
        with torch.no_grad():
            # بازتولید _train_step بدون opt (فقط خروجی‌ها)
            points_t = torch.tensor([[trc[2], trc[1]]], dtype=torch.float32, device=dev)
            labels = torch.tensor([1], dtype=torch.int32, device=dev)
            video_H, video_W = st["video_height"], st["video_width"]
            points_t = points_t / torch.tensor([video_W, video_H], device=dev,
                                               dtype=torch.float32)
            points_t = points_t * model.image_size
            output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
            all_masks = {}
            features = model._get_image_feature(st, frame_idx=t_clip, batch_size=1)
            _, _, cvf, cvp, fs = features
            point_inputs = {"point_coords": points_t.unsqueeze(0),
                            "point_labels": labels.unsqueeze(0)}
            current_out = model.track_step(
                frame_idx=t_clip, is_init_cond_frame=True,
                current_vision_feats=cvf, current_vision_pos_embeds=cvp, feat_sizes=fs,
                point_inputs=point_inputs, mask_inputs=None,
                output_dict=output_dict, num_frames=st["num_frames"],
                track_in_reverse=False, run_mem_encoder=True)
            output_dict["cond_frame_outputs"][t_clip] = current_out
            all_masks[t_clip] = current_out["pred_masks_high_res"]
            for direction in ("fwd", "rev"):
                rng = (range(t_clip + 1, st["num_frames"]) if direction == "fwd"
                       else range(t_clip - 1, -1, -1))
                for fi in rng:
                    feats = model._get_image_feature(st, frame_idx=fi, batch_size=1)
                    _, _, cvf2, cvp2, fs2 = feats
                    out_f = model.track_step(
                        frame_idx=fi, is_init_cond_frame=False,
                        current_vision_feats=cvf2, current_vision_pos_embeds=cvp2,
                        feat_sizes=fs2, point_inputs=None, mask_inputs=None,
                        output_dict=output_dict, num_frames=st["num_frames"],
                        track_in_reverse=(direction == "rev"), run_mem_encoder=True)
                    output_dict["non_cond_frame_outputs"][fi] = out_f
                    all_masks[fi] = out_f["pred_masks_high_res"]
        train_path_masks = {f: m_[0, 0].float().cpu().numpy()
                            for f, m_ in all_masks.items()}

        # ---- مسیر B: رسمی init_state + add_new_points + propagate دو جهت ----
        # precompute=False ⇒ ویژگی‌ها fp32 تک‌فریمی (همان عددی‌سازی مسیر آموزش)؛
        # بدین ترتیب هر تفاوت باقی‌مانده فقط از منطق بانک حافظه خواهد بود.
        from sam21.core import init_state_from_frames as core_init_state
        with torch.inference_mode():
            st2 = core_init_state(model, frames, precompute=False)
            # ثبت شیء 1 با نقطه
            model.add_new_points_or_box(
                inference_state=st2, frame_idx=t_clip, obj_id=1,
                points=np.array([[trc[2], trc[1]]], dtype=np.float32),
                labels=np.array([1], dtype=np.int32),
            )
            out_masks = {}
            # forward از t_clip تا انتها
            for out in model.propagate_in_video(st2, start_frame_idx=t_clip,
                                                reverse=False):
                fi, _, logits = out
                out_masks[fi] = torch.sigmoid(logits[0, 0]).float().cpu().numpy()
            # reverse از t_clip-1 تا صفر
            for out in model.propagate_in_video(st2, start_frame_idx=t_clip,
                                                reverse=True):
                fi, _, logits = out
                out_masks[fi] = torch.sigmoid(logits[0, 0]).float().cpu().numpy()

        # ---- مقایسه (در رزولوشن اصلی ویدیو — مسیر آموزش ۱۰۲۴→۲۴۰ می‌رود) ----
        import torch.nn.functional as _F
        diffs = []
        for fi in sorted(train_path_masks):
            if fi not in out_masks:
                continue
            a = torch.from_numpy(train_path_masks[fi]).sigmoid()
            if a.shape[-2:] != (st2["video_height"], st2["video_width"]):
                a = _F.interpolate(a[None, None],
                                   size=(st2["video_height"], st2["video_width"]),
                                   mode="bilinear", align_corners=False)[0, 0]
            b = torch.from_numpy(np.asarray(out_masks[fi], dtype=np.float32))
            diffs.append(float((a - b).abs().max()))
        results[v] = (len(train_path_masks), len(out_masks), max(diffs), np.mean(diffs))
        print(f"[eqtest-dir] view={v}: train_frames={len(train_path_masks)} "
              f"official={len(out_masks)} max|Δ|={max(diffs):.6f} mean|Δ|={np.mean(diffs):.6f}",
              flush=True)

    worst = max(r[2] for r in results.values())
    print(f"[eqtest-dir] WORST max|Δ| = {worst:.6f} "
          f"({'MATCH' if worst < 1e-4 else 'MISMATCH'})", flush=True)


if __name__ == "__main__":
    main()
