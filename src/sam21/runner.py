# درایور ۱۲ کاندید — §۵ و §۱۴
#
# الگو: هر prompt مستقل اجرا می‌شود (ثبت نقطه → انتشار دوسویه از برش خودش →
# خواندن خروجی → پاک‌کردن نتایج). state هر (مدالیته، نما) با ویژگی‌های
# precompute کش می‌شود، اما به‌دلیل محدودیت حافظه
# فقط state فعالِ جاری نگه داشته می‌شود؛ با رفتن به (مدالیته/نما)ی بعدی،
# state قبلی آزاد و برای همان کلید در صورت مراجعه‌ی مجدد دوباره ساخته می‌شود.
# بنابراین با ترتیب فعلی run_prompt (m→view برای هر prompt)، ویژگی‌ها عملاً
# به‌ازای هر prompt یک‌بار محاسبه می‌شوند؛ صرفه‌جویی کش فقط برای فراخوانی‌های
# متوالی روی همان (m,view) (یا run_prompts با ترتیب group-by) به دست می‌آید.
# این فقط روی سرعت اثر دارد، نه تعریف روش.
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import MODALITIES, VIEWS
from sam21.core import (normalize_volume, volume_to_frames, point_to_frame,
                        init_state_from_frames, assemble_view_prob,
                        IMG_MEAN, IMG_STD)


class CaseRunner:
    """اجرای همه‌ی promptهای یک کیس با کش embedding هر (مدالیته، نما)."""

    def __init__(self, predictor, case_dir: str, case: str,
                 modalities=MODALITIES, views=VIEWS):
        self.predictor = predictor
        self.case_dir = case_dir
        self.case = case
        self.modalities = modalities
        self.views = views
        self._vols255 = None
        self._states = {}     # (m, view) -> inference_state
        self._loaded = False
        self.shape3d = None

    def load(self):
        import nibabel as nib
        self._vols255 = {}
        for m in self.modalities:
            nii = nib.load(os.path.join(self.case_dir, f"{self.case}_{m}.nii.gz"))
            if self.shape3d is None:
                self.shape3d = nii.shape
            self._vols255[m] = normalize_volume(nii.get_fdata().astype(np.float32))
        self._loaded = True

    def _get_state(self, m, view):
        key = (m, view)
        if key not in self._states:
            # کنترل حافظه: فقط یک state (با ویژگی‌های precompute) هم‌زمان روی GPU
            if self._states:
                for k in list(self._states):
                    self._states.pop(k)
                torch.cuda.empty_cache()
            frames = volume_to_frames(self._vols255[m], view)
            self._states[key] = init_state_from_frames(self.predictor, frames,
                                                       precompute=True)
        else:
            self._reset_outputs(self._states[key])
        return self._states[key]

    def _reset_outputs(self, st):
        """پاک‌کردن نتایج prompt قبلی بدون از دست دادن کش ویژگی — معادل reset_state."""
        st["obj_id_to_idx"].clear()
        st["obj_idx_to_id"].clear()
        st["obj_ids"] = []
        st["output_dict_per_obj"] = {}
        st["temp_output_dict_per_obj"] = {}
        st["frames_tracked_per_obj"] = {}
        st["point_inputs_per_obj"] = {}
        st["mask_inputs_per_obj"] = {}

    @torch.inference_mode()
    def _run_on_state(self, state, point_ijk, view, return_quality=False):
        """Run one independent prompt on an embedded view state.

        The genuine decoder quality is captured only when requested; axial
        perturbation runs do not consume it and avoid the associated sync.
        """
        self._reset_outputs(state)
        t, r, c = point_to_frame(point_ijk, view)
        captured_iou = []

        def _quality_hook(_module, _inputs, decoder_output):
            # SAM2's video path selects the candidate with maximum predicted
            # IoU; capture that same genuine decoder score before propagation.
            ious = decoder_output[1]
            captured_iou.append(float(ious.detach().float().max().cpu()))

        hook = (self.predictor.sam_mask_decoder.register_forward_hook(_quality_hook)
                if return_quality else None)
        try:
            self.predictor.add_new_points_or_box(
                state, frame_idx=t, obj_id=1,
                points=np.array([[c, r]], dtype=np.float32),
                labels=np.array([1], dtype=np.int32),
            )
        finally:
            if hook is not None:
                hook.remove()
        if return_quality and (len(captured_iou) != 1 or
                               not np.isfinite(captured_iou[0])):
            raise RuntimeError(f"failed to capture genuine SAM quality: {captured_iou}")
        T = state["num_frames"]
        H, W = state["video_height"], state["video_width"]
        probs_gpu = torch.zeros(T, H, W, device=state["device"], dtype=torch.float32)
        for frame_idx, _, logits in self.predictor.propagate_in_video(
                state, start_frame_idx=t):
            probs_gpu[frame_idx] = torch.sigmoid(logits[0, 0])
        if t > 0:
            for frame_idx, _, logits in self.predictor.propagate_in_video(
                    state, start_frame_idx=t, reverse=True):
                probs_gpu[frame_idx] = torch.sigmoid(logits[0, 0])
        probs = probs_gpu.cpu().numpy()
        del probs_gpu
        quality = captured_iou[0] if return_quality else None
        return assemble_view_prob(probs, (t, r, c), view, self.shape3d), quality

    @torch.inference_mode()
    def run_prompt(self, point_ijk: tuple, modalities=None, views=None,
                   return_quality: bool = False):
        """Run one point independently; return 12 candidates and qualities."""
        result = self.run_prompts([point_ijk], modalities=modalities, views=views,
                                  return_quality=return_quality)
        if return_quality:
            outputs, qualities = result
            return outputs[0], qualities[0]
        return result[0]

    @torch.inference_mode()
    def run_prompts(self, points_ijk: list, modalities=None, views=None,
                    return_quality: bool = False):
        """Run independent prompts grouped by modality/view.

        Backbone features for a modality/view are computed once and reused for
        every point, while prompt/tracking outputs are reset between points.
        """
        if not self._loaded:
            self.load()
        modalities = modalities or self.modalities
        views = views or self.views
        points = [tuple(int(x) for x in point) for point in points_ijk]
        outputs = [{m: {} for m in modalities} for _ in points]
        qualities = [{m: {} for m in modalities} for _ in points]
        for modality in modalities:
            for view in views:
                state = self._get_state(modality, view)
                for index, point in enumerate(points):
                    volume, quality = self._run_on_state(
                        state, point, view, return_quality=return_quality)
                    outputs[index][modality][view] = volume
                    qualities[index][modality][view] = quality
        return (outputs, qualities) if return_quality else outputs

    def release(self):
        self._states.clear()
        self._vols255 = None
        self._loaded = False
        torch.cuda.empty_cache()


def simple_fusion(cands: dict) -> np.ndarray:
    """تلفیق ساده (وضعیت ۲، §۱۱): میانگین ساده‌ی همه‌ی ۱۲ کاندید."""
    arrs = [cands[m][v] for m in cands for v in cands[m]]
    return np.mean(arrs, axis=0)
