# هسته‌ی SAM 2.1 برای بخش‌بندی حجمی با یک نقطه — پروتکل §۴–§۶ و §۱۰
#
# وظایف:
#   - بارگذاری SAM 2.1 Hiera Base+ به‌صورت video predictor (frozen یا با وزن‌های سازگارشده)
#   - پیش‌پردازش حجم (§۴): z-score درون مغز از voxelهای غیرصفر، کلیپ [-5,5]، نگاشت [0,255]، پس‌زمینه صفر، تکرار RGB
#   - سه دید × چهار توالی = ۱۲ کاندید با انتشار دوسویه تا انتهای حجم (§۵)
#   - مونتاژ حجمی برش‌های هر دید در حجم (بدون وزن‌دهی نما؛ تلفیق ساده = میانگین ۱۲ کاندید، §۱۱)
#   - آستانه ۰٫۵ + مؤلفه‌ی ۲۶-متصل حاوی نقطه (§۱۰)
# نکته: وزن‌های ۱/۰٫۲۵/۲ (برش دارای تومور/خالی/برش prompt) وزن نظارتِ آموزش LoRA هستند (§۹)
# و در src/sam21/lora.py به کار می‌روند؛ در استنتاج وزن نما وجود ندارد.
from __future__ import annotations

import os
import sys
from collections import OrderedDict

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as TF

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import SAM21_CKPT, SAM21_CFG, MODALITIES, VIEWS

# ---- ثابت‌های پروتکل ----
# تلفیق ساده‌ی وضعیت ۲ (§۱۱): میانگین ساده‌ی ۱۲ کاندید نما-مدالیته؛
# وزن‌دهی نما وجود ندارد. مقادیر ۱/۰٫۲۵/۲ وزن نظارتِ برش‌ها در آموزش LoRA هستند
# (§۹: برش دارای تومور=۱، خالی=۰٫۲۵، برش prompt=۲) و در src/sam21/lora.py به کار می‌روند.
THRESHOLD = 0.5                                                    # §۱۰
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------
# بارگذاری مدل
# ----------------------------------------------------------------------------

def load_video_predictor(device: str = "cuda:1", weights_path: str | None = None,
                         hydra_extra: list | None = None):
    """بارگذاری SAM2VideoPredictor.
    weights_path=None → checkpoint رسمی frozen؛ وگرنه state_dict کامل مدل سازگارشده.
    طبق §۱۴: torch.compile روی encoder و BF16 فعال می‌شوند (autocast در
    _precompute_all_features و forward_image)."""
    from sam2.build_sam import build_sam2_video_predictor
    # Checkpoints produced by lora.py contain LoRA wrapper parameters and
    # cannot be passed to SAM2's stock loader. Build the official model,
    # recreate the wrappers, then restore the exact adapted state.
    adapted = None
    if weights_path:
        try:
            candidate = torch.load(weights_path, map_location="cpu", weights_only=False)
            if (isinstance(candidate, dict) and
                    candidate.get("checkpoint_type") == "sam21_lora_adapted"):
                adapted = candidate
        except Exception as exc:
            raise RuntimeError(f"cannot inspect checkpoint {weights_path}: {exc}") from exc
    model = build_sam2_video_predictor(
        SAM21_CFG, SAM21_CKPT if adapted is not None else (weights_path or SAM21_CKPT),
        device=device, apply_postprocessing=False,
        hydra_overrides_extra=hydra_extra or [],
    )
    if adapted is not None:
        from sam21.lora import inject_lora
        meta = adapted.get("lora", {})
        if meta.get("scope") != "image_encoder_attention":
            raise ValueError(
                "adapted checkpoint does not certify encoder-only LoRA scope")
        inject_lora(model, r=int(meta.get("rank", 8)),
                    alpha=float(meta.get("alpha", 16.0)), device=device)
        state = adapted.get("model")
        if not isinstance(state, dict):
            raise ValueError("adapted checkpoint lacks a model state_dict")
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"adapted checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.eval()
    # طبق §۱۴ torch.compile — فقط اجزای اندازه‌ثابت کامپایل می‌شوند؛
    # memory_attention به دلیل رشد بانک حافظه بین فریم‌ها recompile می‌شود و
    # در این محیط کندتر از eager است ⇒ eager می‌ماند (اندازه‌گیری شد).
    try:
        model.image_encoder.forward = torch.compile(
            model.image_encoder.forward, dynamic=False)
        model.sam_mask_decoder.forward = torch.compile(
            model.sam_mask_decoder.forward, dynamic=False)
        model.memory_encoder.forward = torch.compile(
            model.memory_encoder.forward, dynamic=False)
    except Exception:
        pass
    return model


# ----------------------------------------------------------------------------
# پیش‌پردازش حجم (§۴)
# ----------------------------------------------------------------------------

def normalize_volume(vol: np.ndarray) -> np.ndarray:
    """z-score از voxelهای غیرصفر، کلیپ [-5,5]، نگاشت [0,255]، پس‌زمینه صفر."""
    fg = vol[vol != 0]
    if fg.size == 0:
        return np.zeros_like(vol, dtype=np.float32)
    mu, sd = fg.mean(), fg.std()
    sd = sd if sd > 1e-6 else 1e-6
    z = np.clip((vol - mu) / sd, -5, 5)
    out = (z + 5) / 10 * 255.0
    out = np.where(vol != 0, out, 0.0)
    return out.astype(np.float32)


def volume_to_frames(vol255: np.ndarray, view: str) -> np.ndarray:
    """(X,Y,Z) → (T,H,W,3) uint8.
    axial: t=Z,(row=X,col=Y)؛ coronal: t=Y,(row=X,col=Z)؛ sagittal: t=X,(row=Y,col=Z)."""
    if view == "axial":
        sl = np.transpose(vol255, (2, 0, 1))
    elif view == "coronal":
        sl = np.transpose(vol255, (1, 0, 2))
    elif view == "sagittal":
        sl = vol255
    else:
        raise ValueError(view)
    return np.repeat(sl[..., None].astype(np.uint8), 3, axis=-1)


def point_to_frame(ijk: tuple[int, int, int], view: str) -> tuple[int, int, int]:
    """(i,j,k) → (t, row, col) مطابق volume_to_frames."""
    i, j, k = ijk
    if view == "axial":
        return (k, i, j)
    if view == "coronal":
        return (j, i, k)
    if view == "sagittal":
        return (i, j, k)
    raise ValueError(view)


def frame_mask_to_volume(mask: np.ndarray, t: int, view: str, shape3d) -> np.ndarray:
    vol = np.zeros(shape3d, dtype=mask.dtype)
    if view == "axial":
        vol[:, :, t] = mask
    elif view == "coronal":
        vol[:, t, :] = mask
    elif view == "sagittal":
        vol[t, :, :] = mask
    return vol


# ----------------------------------------------------------------------------
# init_state با فریم‌های درون‌حافظه
# ----------------------------------------------------------------------------

def init_state_from_frames(predictor, frames: np.ndarray, precompute: bool = True):
    """ساخت inference_state مطابق init_state رسمی، مستقیم از (T,H,W,3) uint8.
    resize دسته‌ای روی GPU — سریع‌تر از حلقه‌ی CPU.
    precompute=True: ویژگی backbone همه‌ی فریم‌ها به‌صورت دسته‌ای از پیش محاسبه و
    در cached_features قرار می‌گیرد (به‌جای کش تک‌فریمی رسمی) — انتشار دوسویه
    هر فریم را فقط یک‌بار از backbone عبور می‌دهد."""
    device = predictor.device
    image_size = predictor.image_size
    T = len(frames)
    imgs = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0  # (3,T,H,W)
    imgs = imgs.permute(1, 0, 2, 3)                                       # (T,3,H,W)
    imgs = imgs.to(device, non_blocking=True)
    imgs = TF.interpolate(imgs, size=(image_size, image_size), mode="bilinear",
                          align_corners=False, antialias=True)
    h, w = frames.shape[1], frames.shape[2]
    mean = torch.tensor(IMG_MEAN, dtype=torch.float32, device=device)[:, None, None]
    std = torch.tensor(IMG_STD, dtype=torch.float32, device=device)[:, None, None]
    imgs = (imgs - mean) / std

    st = {}
    st["images"] = imgs
    st["num_frames"] = T
    st["offload_video_to_cpu"] = False
    st["offload_state_to_cpu"] = False
    st["video_height"] = h
    st["video_width"] = w
    st["device"] = device
    st["storage_device"] = device
    st["point_inputs_per_obj"] = {}
    st["mask_inputs_per_obj"] = {}
    st["cached_features"] = {}
    st["constants"] = {}
    st["obj_id_to_idx"] = OrderedDict()
    st["obj_idx_to_id"] = OrderedDict()
    st["obj_ids"] = []
    st["output_dict_per_obj"] = {}
    st["temp_output_dict_per_obj"] = {}
    st["frames_tracked_per_obj"] = {}
    if precompute:
        _precompute_all_features(predictor, st)
        st["keep_all_cached_features"] = True  # پچ‌شده در مخزن محلی
    else:
        predictor._get_image_feature(st, frame_idx=0, batch_size=1)
    return st


@torch.inference_mode()
def _precompute_all_features(predictor, st, batch: int = 8):
    """ویژگی backbone همه‌ی فریم‌ها به‌صورت دسته‌ای (پرش از کش تک‌فریمی رسمی).
    نتیجه در st['cached_features'] به‌صورت {frame_idx: (image, backbone_out)}.
    BF16 autocast برای سرعت (§۱۴)؛ خروجی float32 برای سازگاری با مسیر ردیابی.
    توجه به حافظه: با حافظه کافی مسئله‌ای نیست."""
    device = st["device"]
    imgs = st["images"]
    T = imgs.shape[0]
    out = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, T, batch):
            e = min(s + batch, T)
            chunk = imgs[s:e]
            bb = predictor.forward_image(chunk)
            # جداکردن اعضای دسته برای ذخیره‌ی per-frame (ساختار مورد انتظار _get_image_feature)
            for j in range(e - s):
                f = s + j
                image = imgs[f:f+1]
                backbone_out = {
                    "backbone_fpn": [lvl[j:j+1].float().contiguous() for lvl in bb["backbone_fpn"]],
                    "vision_pos_enc": [lvl[j:j+1].float().contiguous() for lvl in bb["vision_pos_enc"]],
                }
                out[f] = (image, backbone_out)
            del bb
    st["cached_features"] = out


# ----------------------------------------------------------------------------
# انتشار دوسویه (§۵): دو فراخوانی propagate_in_video — رو به جلو و معکوس
# ----------------------------------------------------------------------------

@torch.inference_mode()
def run_view_propagation(predictor, frames: np.ndarray, prompt_trc: tuple) -> np.ndarray:
    """نقطه روی برش prompt؛ انتشار رو به جلو تا انتهای حجم و معکوس تا ابتدا.
    prompt_trc: (t, row, col)؛ نقطه به API با قالب (x=col, y=row) داده می‌شود.
    خروجی: (T,H,W) float32 احتمال (sigmoid خروجی ماسک واحد)."""
    state = init_state_from_frames(predictor, frames)
    t, r, c = prompt_trc
    predictor.add_new_points_or_box(
        state, frame_idx=t, obj_id=1,
        points=np.array([[c, r]], dtype=np.float32),   # (x, y) = (col, row)
        labels=np.array([1], dtype=np.int32),
    )
    T, H, W = frames.shape[:3]
    probs = np.zeros((T, H, W), dtype=np.float32)
    # رو به جلو: t → T-1
    for fidx, _, logits in predictor.propagate_in_video(state, start_frame_idx=t):
        probs[fidx] = torch.sigmoid(logits[0, 0]).float().cpu().numpy()
    # معکوس: t → 0 (تا انتهای حجم در هر دو جهت، §۵)
    if t > 0:
        for fidx, _, logits in predictor.propagate_in_video(state, start_frame_idx=t, reverse=True):
            probs[fidx] = torch.sigmoid(logits[0, 0]).float().cpu().numpy()
    predictor.reset_state(state)
    return probs


# ----------------------------------------------------------------------------
# مونتاژ حجمی (§۶)
# ----------------------------------------------------------------------------

def assemble_view_prob(prob_frames: np.ndarray, prompt_trc: tuple, view: str,
                       shape3d) -> np.ndarray:
    """مونتاژ ماسک‌های برش یک دید در حجم — بدون وزن‌دهی (هر voxel فقط از یک برش
    هر دید مقدار می‌گیرد؛ وزن‌دهی نما در پروتکل وجود ندارد).
    برداری‌شده: probs به ترتیب (T,H,W) به محور مربوط منتقل می‌شود."""
    if view == "axial":
        # فریم t = برش k؛ (T,H,W)→(H,W,T)
        return prob_frames.transpose(1, 2, 0).copy()
    if view == "coronal":
        # فریم t = برش j؛ (T,H,W) با row=X,col=Z → حجم (X, T, Z)
        return prob_frames.transpose(1, 2, 0).transpose(0, 2, 1).copy()
    if view == "sagittal":
        # فریم t = برش i؛ (T,H,W) با row=Y,col=Z → حجم (T, Y, Z)
        return prob_frames.copy()
    raise ValueError(view)


# ----------------------------------------------------------------------------
# پس‌پردازش (§۱۰)
# ----------------------------------------------------------------------------

def validate_probability_volume(prob_vol: np.ndarray, point_ijk: tuple,
                                *, shape=None, allow_logits: bool = False) -> np.ndarray:
    """Canonical probability contract used before every threshold/postprocess."""
    arr = np.asarray(prob_vol, dtype=np.float32)
    if arr.ndim != 3 or (shape is not None and tuple(arr.shape) != tuple(shape)):
        raise ValueError(f"invalid probability shape: {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite probability volume")
    if not allow_logits and (np.any(arr < 0) or np.any(arr > 1)):
        raise ValueError("probability volume is outside [0,1]")
    point = tuple(int(x) for x in point_ijk)
    if len(point) != 3 or any(x < 0 or x >= arr.shape[d] for d, x in enumerate(point)):
        raise ValueError(f"invalid point coordinate: {point}")
    return arr


def connected_component_with_point(binary: np.ndarray, point_ijk: tuple):
    from scipy import ndimage
    if not binary[tuple(point_ijk)]:
        return None
    lab, _ = ndimage.label(binary, structure=np.ones((3, 3, 3), dtype=int))
    l = lab[tuple(point_ijk)]
    return None if l == 0 else lab == l


def postprocess(prob_vol: np.ndarray, point_ijk: tuple, thr: float = THRESHOLD):
    try:
        prob_vol = validate_probability_volume(prob_vol, point_ijk)
    except (TypeError, ValueError):
        return None, True
    binary = prob_vol >= thr
    comp = connected_component_with_point(binary, point_ijk)
    if comp is None:
        return None, True
    return comp, False


# ----------------------------------------------------------------------------
# درایور ۱۲ کاندید مرکزی (§۵)
# ----------------------------------------------------------------------------

def load_case_volumes(case_dir: str, case: str, modalities=MODALITIES) -> dict:
    return {m: nib.load(os.path.join(case_dir, f"{case}_{m}.nii.gz"))
            for m in modalities}


def run_all_views_modalities(predictor, case_dir: str, case: str, point_ijk: tuple,
                             modalities=MODALITIES, views=VIEWS,
                             save_dir: str | None = None) -> dict:
    """۱۲ انتشار مرکزی. خروجی: {m: {view: prob_vol(float32)}}."""
    niis = load_case_volumes(case_dir, case, modalities)
    shape3d = niis[modalities[0]].shape
    out = {}
    for m in modalities:
        vol255 = normalize_volume(niis[m].get_fdata().astype(np.float32))
        out[m] = {}
        for view in views:
            frames = volume_to_frames(vol255, view)
            trc = point_to_frame(point_ijk, view)
            probs = run_view_propagation(predictor, frames, trc)
            out[m][view] = assemble_view_prob(probs, trc, view, shape3d).astype(np.float32)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(os.path.join(save_dir, f"{case}_central.npz"),
                            **{f"{m}_{v}": out[m][v] for m in modalities for v in views})
    return out


# ----------------------------------------------------------------------------
# سنجه‌ها
# ----------------------------------------------------------------------------

def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else 2.0 * (p & g).sum() / s


def wt_and_component(seg: np.ndarray, point_ijk: tuple):
    """اجتماع WT + مؤلفه‌ی حاوی نقطه — مرجع ارزیابی (§۱)."""
    wt = np.isin(seg, (1, 2, 4))
    return connected_component_with_point(wt, point_ijk)
