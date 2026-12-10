# سازگارسازی کم‌پارامتر SAM 2.1 با LoRA — پروتکل §۹
#
# معماری آموزش:
#   - encoder تصویر (Hiera) ثابت؛ LoRA فقط روی projectionهای q/k/v/out توجه
#   - mask decoder و memory attention و memory encoder آموزش کامل
#   - prompt encoder ثابت
#   - یک مدل مشترک برای همه‌ی نماها و مدالیته‌ها
# نمونه‌گیری هر گام (§۹): بیمار → نقطه از بانک ۲۰گانه → مدالیته و نما متوازن →
# کلیپ ۶۴ برشی حول برش prompt (padding در ابتدا/انتها) → نظارت همه‌ی برش‌ها
# با وزن ۱ (توموردار) / ۰٫۲۵ (خالی) / ۲ (برش prompt)
# توقف: حداکثر ۱۲ epoch، patience 2 با Dice وضعیت ۳ روی زیرمجموعه‌ی ۴۰کیسی
import argparse
import json
import copy
import math
import os
import random
import sys
import time

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import (BRATS_ROOT, MANIFEST_DIR, CHECKPOINTS, LOGS, MODALITIES, VIEWS,
                   CLIP_SLICES, SEED)
from sam21.core import (load_video_predictor, normalize_volume, volume_to_frames,
                        point_to_frame, IMG_MEAN, IMG_STD)

LORA_RANK = 8
LORA_ALPHA = 16.0
W_TUMOR, W_EMPTY, W_PROMPT = 1.0, 0.25, 2.0   # §۹


# ----------------------------------------------------------------------------
# LoRA روی لایه‌های خطی توجه
# ----------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """W' = W + (alpha/r)·B@A — برای projectionهای توجه."""

    def __init__(self, base: nn.Linear, r: int = LORA_RANK, alpha: float = LORA_ALPHA):
        super().__init__()
        self.base = base
        self.r, self.alpha = r, alpha
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B صفر شروع می‌شود ⇒ شروع آموزش بی‌اثر

    def forward(self, x):
        return self.base(x) + (self.alpha / self.r) * (x @ self.lora_A.T @ self.lora_B.T)


def _inject_lora_into_image_encoder(image_encoder, attention_type, r, alpha, dev):
    """Wrap only Hiera attention projections owned by ``image_encoder``.

    This small, dependency-injected helper makes the scope contract testable
    without constructing a full SAM 2 model. It deliberately never walks a
    parent model, so memory attention cannot acquire LoRA wrappers by mistake.
    """
    n = 0
    # Hiera stores Q/K/V in one concatenated projection (qkv) and uses proj for
    # the output projection. Applying LoRA to qkv updates the stacked Q/K/V
    # matrices while keeping the update exclusively in the image encoder.
    for _name, mod in list(image_encoder.named_modules()):
        if not isinstance(mod, attention_type):
            continue
        for attr in ("qkv", "proj"):
            linear = getattr(mod, attr, None)
            if isinstance(linear, nn.Linear):
                setattr(mod, attr, LoRALinear(linear, r, alpha).to(dev))
                n += 1
    return n


def _assert_encoder_only_lora(model):
    """Fail closed if a LoRA wrapper ever appears outside the image encoder."""
    outside = [name for name, mod in model.named_modules()
               if isinstance(mod, LoRALinear) and not name.startswith("image_encoder.")]
    if outside:
        raise RuntimeError(
            "LoRA is restricted to model.image_encoder; found wrappers outside it: "
            + ", ".join(outside[:3]))


def inject_lora(model, r=LORA_RANK, alpha=LORA_ALPHA, device=None):
    """Inject LoRA only into Hiera attention projections in ``image_encoder``.

    The mask decoder, memory attention, and memory encoder remain ordinary
    modules and are trained in full by :func:`set_trainable`. ``device`` is
    the LoRA parameter device (by default the model's device). Returns the
    number of wrapped projections.
    """
    from sam2.modeling.backbones.hieradet import MultiScaleAttention

    dev = device or next(model.parameters()).device
    image_encoder = getattr(model, "image_encoder", None)
    if image_encoder is None:
        raise RuntimeError("SAM model has no image_encoder for LoRA injection")
    n = _inject_lora_into_image_encoder(
        image_encoder, MultiScaleAttention, r, alpha, dev)
    if n == 0:
        raise RuntimeError("no Hiera attention projections found in image_encoder")
    _assert_encoder_only_lora(model)
    return n


def set_trainable(model):
    """encoder تصویر: فقط LoRA آموزش می‌بیند؛ prompt encoder ثابت؛
    mask decoder و memory attention و memory encoder کامل آموزش (§۹)."""
    for p in model.parameters():
        p.requires_grad_(False)
    _assert_encoder_only_lora(model)
    # LoRA فقط داخل image encoder
    for mod in model.image_encoder.modules():
        if isinstance(mod, LoRALinear):
            mod.lora_A.requires_grad_(True)
            mod.lora_B.requires_grad_(True)
    # اجزای memory + decoder (خارج از image encoder و prompt encoder)
    for target in (model.sam_mask_decoder, model.memory_attention,
                   model.memory_encoder):
        for p in target.parameters():
            p.requires_grad_(True)
    # obj_ptrs_proj و no_obj_embed هم جزو مسیر memory — آموزش آزاد
    for pname, p in model.named_parameters():
        if pname.startswith(("obj_ptr_tpos_proj", "no_obj_embed_spatial",
                             "maskmem_tpos_enc")):
            p.requires_grad_(True)


# ----------------------------------------------------------------------------
# دیتاست آموزش: نمونه‌گیری بیمار → نقطه → مدالیته/نما → کلیپ ۶۴
# ----------------------------------------------------------------------------

class TrainSampler:
    """One shuffled pass over patients with balanced modality/view pairs.

    Its generator state is checkpointed after every completed epoch.  This is
    required because resuming at epoch ``k`` must draw exactly the same cases,
    prompts, modalities, and views as an uninterrupted run at epoch ``k``.
    """

    def __init__(self, train_cases, points_train, seed=SEED):
        self.cases = train_cases
        self.banks = points_train
        self.rng = np.random.default_rng(seed)

    def state_dict(self):
        return {"bit_generator_state": copy.deepcopy(self.rng.bit_generator.state)}

    def load_state_dict(self, state):
        if not isinstance(state, dict) or "bit_generator_state" not in state:
            raise ValueError("resume checkpoint lacks TrainSampler generator state")
        self.rng.bit_generator.state = copy.deepcopy(state["bit_generator_state"])

    def epoch_samples(self, rank=0, world_size=1):
        """Yield a deterministic disjoint shard; global pair imbalance <= one.

        Prompt choice is made for the complete patient permutation *before*
        rank sharding.  Thus all ranks reconstruct the identical 876-sample
        global schedule and receive every ``world_size``-th item, rather than
        advancing identical rank-local RNGs in lockstep after sharding.
        """
        order = self.rng.permutation(len(self.cases))
        pairs = [(m, v) for m in MODALITIES for v in VIEWS]
        tiled = [pairs[i % len(pairs)] for i in range(len(order))]
        self.rng.shuffle(tiled)
        if len(order) % world_size:
            raise ValueError("training case count must be divisible by distributed world size")
        global_samples = []
        for oi, (m, v) in zip(order, tiled):
            case = self.cases[int(oi)]
            pts = self.banks[case]["points"]
            point = pts[int(self.rng.integers(len(pts)))]
            global_samples.append((case, point, m, v))
        yield from global_samples[rank::world_size]


def _capture_rng_state(device):
    """Capture every stochastic source used by this process for exact resume."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device),
    }


def _restore_rng_state(state, device):
    """Restore a rank-local stochastic state; reject incomplete checkpoints."""
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    if not isinstance(state, dict) or set(state) != required:
        missing = required - set(state or {})
        raise ValueError(f"resume checkpoint has incomplete RNG state; missing={sorted(missing)}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"], device=device)


def _scaler_contract(scaler):
    """BF16 requires no loss scaling; keep this invariant explicit and testable."""
    if scaler.is_enabled():
        raise RuntimeError(
            "BF16 training must run with GradScaler disabled; enabled loss scaling "
            "could desynchronize independent DDP scaler states")
    state = scaler.state_dict()
    if state:
        raise RuntimeError("disabled BF16 GradScaler must have an empty state dict")
    return {"autocast_dtype": "bfloat16", "grad_scaler_enabled": False}


def build_clip(case, point, m, v, seg=None):
    """کلیپ ۶۴ برشی حول برش prompt + ماسک هدف WT و وزن برش‌ها (§۹)."""
    nii = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_{m}.nii.gz"))
    if seg is None:
        seg = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz")).get_fdata().astype(np.uint8)
    vol255 = normalize_volume(nii.get_fdata().astype(np.float32))
    frames = volume_to_frames(vol255, v)          # (T,H,W,3)
    ijk = tuple(point["ijk"])
    trc = point_to_frame(ijk, v)
    t0 = trc[0]
    T = frames.shape[0]

    # ماسک هدف در دستگاه فریم: مؤلفه‌ی ۲۶-متصلِ WT حاوی نقطه (§۱ — نه کل WT)
    wt = np.isin(seg, (1, 2, 4))
    from scipy import ndimage as _ndi
    lab, _ = _ndi.label(wt, structure=np.ones((3, 3, 3), dtype=int))
    l_pt = lab[ijk]
    target = (lab == l_pt) if l_pt > 0 else np.zeros_like(wt)
    # تبدیل target به آرایه فریم دید (T,H,W)
    if v == "axial":
        wt_f = np.transpose(target, (2, 0, 1))
    elif v == "coronal":
        wt_f = np.transpose(target, (1, 0, 2))
    else:
        wt_f = target

    # کلیپ ۶۴تایی حول t0 با padding
    half = CLIP_SLICES // 2
    lo, hi = t0 - half, t0 + half
    pad_lo, pad_hi = max(0, -lo), max(0, hi - T)
    lo_c, hi_c = max(0, lo), min(T, hi)
    clip_frames = frames[lo_c:hi_c]
    clip_wt = wt_f[lo_c:hi_c]
    if pad_lo or pad_hi:
        clip_frames = np.pad(clip_frames, ((pad_lo, pad_hi), (0, 0), (0, 0), (0, 0)))
        clip_wt = np.pad(clip_wt, ((pad_lo, pad_hi), (0, 0), (0, 0)))
    # وزن برش‌ها
    w = np.where(clip_wt.any(axis=(1, 2)), W_TUMOR, W_EMPTY).astype(np.float32)
    w[t0 - lo_c + pad_lo] = W_PROMPT  # برش prompt
    # (نقطه‌ی داخل padding نمی‌افتد چون t0 درون [0,T) است)

    # مختصات نقطه در کلیپ: فریم = t0 - lo + pad_lo؛ (r,c) همان trc
    t_clip = t0 - lo_c + pad_lo
    return clip_frames, clip_wt, w, (t_clip, trc[1], trc[2])


# ----------------------------------------------------------------------------
# حلقه‌ی آموزش
# ----------------------------------------------------------------------------

def train(args):
    # torchrun support: one full model per GPU, disjoint patient shards and
    # explicit gradient averaging.  WORLD_SIZE=1 retains the same code path.
    import torch.distributed as dist
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            # Bind NCCL to this rank's device and remove ambiguous-device barriers.
            dist.init_process_group(backend="nccl", device_id=torch.device(device))
    else:
        device = args.device
    # All stochastic sources are seeded explicitly.  Their rank-local states
    # are restored from ``lora_auto.pt`` on resume (below).
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    m = json.load(open(os.path.join(MANIFEST_DIR, "manifest_v1.json")))
    train_cases = m["split"]["train"]
    if args.train_limit:
        train_cases = train_cases[:args.train_limit]
    points_train = json.load(open(os.path.join(MANIFEST_DIR, "points_train.json")))
    earlystop = m["earlystop_val"]
    points_val = json.load(open(os.path.join(MANIFEST_DIR, "points_val.json")))
    sampler = TrainSampler(train_cases, points_train)

    # ثبت منشأ کد، محیط و همه‌ی آرگومان‌های اجرای تولیدی.
    from sam21.provenance import write_runtime_record
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if rank == 0:
        write_runtime_record(
            os.path.join(CHECKPOINTS, "lora_run_config.json"), project_root, args,
            extra={"manifest": "manifest_v1.json", "points": "points_train.json",
                   "seed": SEED, "loss": "weighted_soft_dice_plus_bce",
                   "world_size": world_size},
        )

    # مدل آموزش بدون torch.compile (مسیر آموزش از کامپایل جدا نگه داشته می‌شود)
    from sam2.build_sam import build_sam2_video_predictor
    from paths import SAM21_CKPT, SAM21_CFG
    model = build_sam2_video_predictor(SAM21_CFG, SAM21_CKPT, device=device,
                                       apply_postprocessing=False)
    model.train()

    n_inj = inject_lora(model)
    set_trainable(model)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[lora] LoRA modules: {n_inj} | trainable params: {n_train/1e6:.2f}M", flush=True)

    # بهینه‌ساز: LoRA و اجزای آموزش‌پذیر با نرخ‌های متفاوت
    lora_params, full_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in pname:
            lora_params.append(p)
        else:
            full_params.append(p)
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lora_lr},
        {"params": full_params, "lr": args.full_lr},
    ], weight_decay=args.wd)

    # Autocast is BF16 throughout this trainer.  BF16 has the exponent range
    # of FP32, so dynamic loss scaling is unnecessary.  Disabling GradScaler
    # removes an otherwise rank-local mutable state from manual-DDP training;
    # the contract is verified again on resume and before every checkpoint.
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    amp_contract = _scaler_contract(scaler)
    if len(train_cases) % world_size:
        raise ValueError(f"{len(train_cases)} train cases not divisible by {world_size} ranks")
    steps_per_epoch = len(train_cases) // world_size
    os.makedirs(CHECKPOINTS, exist_ok=True)
    hist_path = os.path.join(CHECKPOINTS, "lora_history.json")
    auto_ckpt = os.path.join(CHECKPOINTS, "lora_auto.pt")

    # --- رژیم resume (مقاوم در برابر توقف): state کامل = مدل + opt + شمارنده‌ها + RNG هر rank ---
    start_epoch = 1
    best_dice, best_epoch, wait = -1.0, -1, 0
    hist = []
    if args.resume and os.path.exists(auto_ckpt):
        ck = torch.load(auto_ckpt, map_location=device, weights_only=False)
        if ck.get("world_size") != world_size:
            raise ValueError(f"resume world_size mismatch: saved={ck.get('world_size')}, "
                             f"requested={world_size}")
        if ck.get("amp_contract") != amp_contract:
            raise ValueError("resume AMP/scaler contract mismatch; start a fresh run")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        # Disabled BF16 GradScaler has no state.  Reject legacy/non-empty
        # scaler checkpoints rather than silently mixing AMP regimes.
        saved_scaler = ck.get("scaler")
        if saved_scaler != {}:
            raise ValueError("resume checkpoint has incompatible GradScaler state; "
                             "start a fresh BF16 run")
        scaler.load_state_dict(saved_scaler)
        _scaler_contract(scaler)
        rank_states = ck.get("rank_runtime_states")
        if not isinstance(rank_states, list) or len(rank_states) != world_size:
            raise ValueError("resume checkpoint lacks exact per-rank runtime states")
        local_state = rank_states[rank]
        if not isinstance(local_state, dict):
            raise ValueError(f"resume checkpoint lacks runtime state for rank {rank}")
        sampler.load_state_dict(local_state.get("sampler"))
        _restore_rng_state(local_state.get("rng"), device)
        if bool(ck.get("terminal", False)):
            if rank == 0:
                print(f"[lora] checkpoint is terminal ({ck.get('stop_reason', 'completed')}); refusing implicit continuation", flush=True)
            if distributed:
                dist.barrier()
                dist.destroy_process_group()
            return
        start_epoch = ck["epoch"] + 1
        best_dice, best_epoch, wait = ck["best_dice"], ck["best_epoch"], ck["wait"]
        hist = ck.get("hist", [])
        saved_chunk = ck.get("bptt_chunk_slices")
        if saved_chunk is not None and saved_chunk != args.bptt_chunk_slices:
            raise ValueError(f"resume bptt chunk mismatch: saved={saved_chunk}, "
                             f"requested={args.bptt_chunk_slices}")
        if rank == 0:
            print(f"[lora] RESUME از epoch {start_epoch} (best={best_dice:.4f} @ ep{best_epoch})", flush=True)
    elif rank == 0 and os.path.exists(hist_path):
        os.replace(hist_path, hist_path + ".prev")
    if distributed:
        dist.barrier()

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.time()
        ep_loss = 0.0
        n_steps = 0
        for si, (case, p, mname, vname) in enumerate(
                sampler.epoch_samples(rank=rank, world_size=world_size)):
            clip_frames, clip_wt, w, trc = build_clip(case, p, mname, vname)
            # پیش‌پردازش فریم‌ها مثل استنتاج
            imgs = torch.from_numpy(clip_frames).permute(3, 0, 1, 2).float() / 255.0
            imgs = imgs.permute(1, 0, 2, 3).to(device)
            imgs = F.interpolate(imgs, size=(model.image_size, model.image_size),
                                 mode="bilinear", align_corners=False, antialias=True)
            mean = torch.tensor(IMG_MEAN, device=device)[:, None, None]
            std = torch.tensor(IMG_STD, device=device)[:, None, None]
            imgs = (imgs - mean) / std

            # state آموزشی روی کلیپ (ابعاد اصلی برای نرمال‌سازی نقطه)
            st = _train_state(model, imgs, clip_frames.shape[1], clip_frames.shape[2])
            t_clip, r, c = trc
            loss = _train_step(
                model, st, (t_clip, r, c), clip_wt, w, device, scaler, opt,
                lambda_dice=args.lambda_dice, lambda_bce=args.lambda_bce,
                distributed=distributed, world_size=world_size,
                bptt_chunk_slices=args.bptt_chunk_slices,
            )
            # گارد NaN (دستور کاربر): هر گام NaN ⇒ توقف فوری
            bad = not np.isfinite(loss)
            if distributed:
                flag = torch.tensor([int(bad)], device=device, dtype=torch.int32)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                bad = bool(flag.item())
            if bad:
                if rank == 0:
                    _atomic_torch_save({"model": model.state_dict(),
                        "opt": opt.state_dict(), "epoch": epoch,
                        "fatal": "nan_loss", "case_on_rank0": case},
                        os.path.join(CHECKPOINTS, "lora_nan_crash.pt"))
                raise RuntimeError(f"non-finite distributed loss at epoch {epoch} step {si}")
            ep_loss += loss
            n_steps += 1
        el = time.time() - t_ep
        if distributed:
            totals = torch.tensor([ep_loss, n_steps], device=device, dtype=torch.float64)
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            epoch_loss = float(totals[0].item() / max(1.0, totals[1].item()))
        else:
            epoch_loss = ep_loss / max(1, n_steps)
        if rank == 0:
            print(f"[lora] epoch {epoch}: loss={epoch_loss:.4f} ({el/60:.1f}m)", flush=True)

        # Evaluate disjoint locked validation patients on every rank, then
        # aggregate a patient-weighted mean.  This keeps all GPUs useful during
        # the expensive full-volume early-stopping pass.
        model.eval()
        eval_cases_all = earlystop[:args.eval_cases] if args.eval_cases else earlystop
        eval_cases_local = eval_cases_all[rank::world_size]
        suffix = f"_rank{rank}" if distributed else ""
        eval_path = os.path.join(CHECKPOINTS,
                                 f"lora_eval_ep{epoch}{suffix}.json")
        local_dice = _eval_state3(model, eval_cases_local, points_val, device,
                                  epoch=epoch, out_path=eval_path)
        if distributed:
            aggregate = torch.tensor(
                [local_dice * len(eval_cases_local), len(eval_cases_local)],
                device=device, dtype=torch.float64)
            dist.all_reduce(aggregate, op=dist.ReduceOp.SUM)
            dice = float(aggregate[0].item() / max(1.0, aggregate[1].item()))
        else:
            dice = local_dice
        model.train()
        hist.append({"epoch": epoch, "loss": epoch_loss, "dice40": dice})
        # نوشتن فوری تاریخچه (فایل همیشه JSON سالم — کل آرایه هر بار بازنویسی)
        if rank == 0:
            with open(hist_path, "w") as f:
                json.dump(hist, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
        print(f"[lora] epoch {epoch}: dice40={dice:.4f} (best={best_dice:.4f} @ ep{best_epoch})", flush=True)

        should_stop = False
        if dice > best_dice:
            best_dice, best_epoch, wait = dice, epoch, 0
            if rank == 0:
                _save_checkpoint(
                    model, os.path.join(CHECKPOINTS, "lora_best.pt"),
                    training={"bptt_chunk_slices": args.bptt_chunk_slices,
                              "clip_slices": CLIP_SLICES})
        else:
            wait += 1
            if wait >= args.patience:
                print(f"[lora] early stop at epoch {epoch} (patience {args.patience})", flush=True)
                should_stop = True

        # گارد خط‌سیر معکوس پایدار (دستور کاربر): سه دوره‌ی پیاپی افت dice40
        if len(hist) >= 4:
            d = [h["dice40"] for h in hist[-4:]]
            if d[0] > d[1] > d[2] > d[3]:
                print(f"[lora] FATAL: افت پایدار dice40 در ۳ epoch پیاپی "
                      f"({', '.join(f'{x:.4f}' for x in d)}) — توقف", flush=True)
                should_stop = True

        # Save every completed epoch, including the terminal epoch.  A
        # checkpoint contains the exact sampler/RNG state needed to begin the
        # next epoch identically after a pre-emption.
        local_runtime_state = {"sampler": sampler.state_dict(),
                               "rng": _capture_rng_state(device)}
        if distributed:
            rank_runtime_states = [None] * world_size
            dist.all_gather_object(rank_runtime_states, local_runtime_state)
        else:
            rank_runtime_states = [local_runtime_state]
        _scaler_contract(scaler)
        if rank == 0:
            _atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch,
                        "best_dice": best_dice, "wait": wait,
                        "hist": hist,
                        "bptt_chunk_slices": args.bptt_chunk_slices,
                        "world_size": world_size, "amp_contract": amp_contract,
                        "rank_runtime_states": rank_runtime_states,
                        "completed": bool(should_stop or epoch == args.epochs),
                        "early_stopped": bool(should_stop and epoch < args.epochs),
                        "terminal": bool(should_stop or epoch == args.epochs),
                        "last_epoch": int(epoch), "best_epoch": int(best_epoch),
                        "stop_reason": ("early_stopped" if should_stop and epoch < args.epochs
                                        else "completed" if epoch == args.epochs else None)}, auto_ckpt)
            # Keep the latest three epochs (all rank shards for each).
            import re
            eval_files = [name for name in os.listdir(CHECKPOINTS)
                          if re.fullmatch(r"lora_eval_ep\d+(?:_rank\d+)?\.json", name)]
            epochs_present = sorted({int(re.search(r"ep(\d+)", name).group(1))
                                     for name in eval_files})
            keep_epochs = set(epochs_present[-3:])
            for name in eval_files:
                if int(re.search(r"ep(\d+)", name).group(1)) not in keep_epochs:
                    os.remove(os.path.join(CHECKPOINTS, name))
        if should_stop:
            break

    if rank == 0:
        print(f"[lora] DONE best dice40={best_dice:.4f} @ epoch {best_epoch}", flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def _train_state(model, imgs, orig_h, orig_w):
    """ساخت inference_state آموزشی روی کلیپ (بدون no_grad).
    orig_h/orig_w = ابعاد اصلی فریم‌ها پیش از resize (قرارداد رسمی
    video_height/width برای نرمال‌سازی نقطه و خروجی)."""
    from collections import OrderedDict
    st = {}
    st["images"] = imgs
    st["num_frames"] = imgs.shape[0]
    st["offload_video_to_cpu"] = False
    st["offload_state_to_cpu"] = False
    st["video_height"] = orig_h
    st["video_width"] = orig_w
    st["device"] = imgs.device
    st["storage_device"] = imgs.device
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
    st["keep_all_cached_features"] = True
    return st


def weighted_slice_loss_terms(all_masks, clip_wt, weights, device,
                              lambda_dice=1.0, lambda_bce=1.0, eps=1e-6):
    """Return weighted numerator and included weight sum.

    Chunks use the full 64-slice denominator, so splitting a clip preserves the
    protocol objective and every slice's direct gradient.
    """
    gt = torch.as_tensor(clip_wt, device=device, dtype=torch.float32)
    w_t = torch.as_tensor(weights, device=device, dtype=torch.float32)
    total = torch.zeros((), device=device, dtype=torch.float32)
    weight_sum = torch.zeros((), device=device, dtype=torch.float32)
    for frame_idx, high_res_logits in all_masks.items():
        logits = high_res_logits[0, 0].float()
        target = gt[frame_idx]
        if target.shape != logits.shape:
            target = F.interpolate(target[None, None], size=logits.shape[-2:],
                                   mode="nearest")[0, 0]
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="mean")
        probability = torch.sigmoid(logits)
        intersection = (probability * target).sum()
        soft_dice = 1.0 - (2.0 * intersection + eps) / (
            probability.sum() + target.sum() + eps)
        weight = w_t[frame_idx]
        total = total + weight * (lambda_dice * soft_dice + lambda_bce * bce)
        weight_sum = weight_sum + weight
    if not all_masks or float(weight_sum.detach()) <= 0:
        raise ValueError("weighted slice loss requires at least one positive weight")
    return total, weight_sum


def weighted_slice_loss(all_masks, clip_wt, weights, device,
                        lambda_dice=1.0, lambda_bce=1.0, eps=1e-6):
    """Protocol loss: weighted (soft Dice + BCE), normalized by weight sum."""
    total, weight_sum = weighted_slice_loss_terms(
        all_masks, clip_wt, weights, device,
        lambda_dice=lambda_dice, lambda_bce=lambda_bce, eps=eps)
    return total / weight_sum.clamp_min(eps)


def _detach_tree(value):
    """Detach tensors in SAM's nested memory dictionaries without changing values."""
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, dict):
        return {key: _detach_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_detach_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach_tree(item) for item in value)
    return value


def _flush_loss_chunk(all_masks, output_dict, st, clip_wt, w, device, scaler,
                      full_weight_sum, lambda_dice, lambda_bce):
    """Backpropagate a chunk, then detach the SAM memory carried forward.

    Forward values and the full weighted objective remain unchanged. Temporal
    backpropagation is truncated only at chunk boundaries; inside each chunk,
    later masks train preceding memory states. All 64 losses contribute before
    the single optimizer step.
    """
    numerator, _ = weighted_slice_loss_terms(
        all_masks, clip_wt, w, device,
        lambda_dice=lambda_dice, lambda_bce=lambda_bce)
    piece = numerator / full_weight_sum
    scaler.scale(piece).backward()
    detached_output = _detach_tree(output_dict)
    output_dict.clear()
    output_dict.update(detached_output)
    # Cached image features are never needed after their frame has passed;
    # clearing them is both safe and substantially smaller than retaining
    # detached 1024x1024 feature pyramids for all 64 frames.
    st["cached_features"].clear()
    all_masks.clear()
    return float(piece.detach())


def _supervised_direction_indices(num_frames, prompt_frame):
    """Return the two directional schedules; together they cover every slice once."""
    if not 0 <= prompt_frame < num_frames:
        raise ValueError("prompt frame outside clip")
    forward = [prompt_frame, *range(prompt_frame + 1, num_frames)]
    reverse = list(range(prompt_frame - 1, -1, -1))
    return forward, reverse


def _train_step(model, st, trc, clip_wt, w, device, scaler, opt,
                lambda_dice=1.0, lambda_bce=1.0,
                distributed=False, world_size=1, bptt_chunk_slices=4):
    """Train all 64 slices with bounded, chunked temporal backpropagation."""
    t, r, c = trc
    T = st["num_frames"]
    if bptt_chunk_slices < 1:
        raise ValueError("bptt_chunk_slices must be positive")

    points = torch.tensor([[c, r]], dtype=torch.float32, device=device)
    labels = torch.tensor([1], dtype=torch.int32, device=device)
    video_H, video_W = st["video_height"], st["video_width"]
    points = points / torch.tensor([video_W, video_H], device=device,
                                   dtype=torch.float32)
    points = points * model.image_size
    point_inputs = {"point_coords": points.unsqueeze(0),
                    "point_labels": labels.unsqueeze(0)}
    full_weight_sum = torch.as_tensor(w, device=device, dtype=torch.float32).sum()
    if not torch.isfinite(full_weight_sum) or float(full_weight_sum) <= 0:
        raise ValueError("full clip weight sum must be finite and positive")

    opt.zero_grad(set_to_none=True)
    total_loss = 0.0

    # This is deliberately one shared memory bank, matching the two official
    # propagate_in_video calls used at inference.  Chunk flushing detaches the
    # retained values, not the dictionary itself, so reverse reads the same
    # forward-memory values while temporal gradients remain bounded.
    output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
    chunk_masks = {}
    chunk_count = 0

    def flush_chunk():
        nonlocal total_loss, chunk_count
        if chunk_masks:
            total_loss += _flush_loss_chunk(
                chunk_masks, output_dict, st, clip_wt, w, device, scaler,
                full_weight_sum, lambda_dice, lambda_bce)
            chunk_count = 0

    def run_frames(frame_indices, reverse):
        nonlocal chunk_count
        for fi in frame_indices:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feats = model._get_image_feature(st, frame_idx=fi, batch_size=1)
                _, _, cvf2, cvp2, fs2 = feats
                out_f = model.track_step(
                    frame_idx=fi, is_init_cond_frame=False,
                    current_vision_feats=cvf2, current_vision_pos_embeds=cvp2,
                    feat_sizes=fs2, point_inputs=None, mask_inputs=None,
                    output_dict=output_dict, num_frames=T,
                    track_in_reverse=reverse, run_mem_encoder=True)
                output_dict["non_cond_frame_outputs"][fi] = out_f
                chunk_masks[fi] = out_f["pred_masks_high_res"]
                chunk_count += 1
            if chunk_count >= bptt_chunk_slices:
                flush_chunk()

    # Prompt is created once, in the forward convention used by the official
    # predictor.  Reverse then observes this same conditional output plus the
    # detached forward non-conditional memories.
    st["cached_features"].clear()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = model._get_image_feature(st, frame_idx=t, batch_size=1)
        _, _, cvf, cvp, fs = features
        prompt_out = model.track_step(
            frame_idx=t, is_init_cond_frame=True,
            current_vision_feats=cvf, current_vision_pos_embeds=cvp,
            feat_sizes=fs, point_inputs=point_inputs, mask_inputs=None,
            output_dict=output_dict, num_frames=T,
            track_in_reverse=False, run_mem_encoder=True)
        output_dict["cond_frame_outputs"][t] = prompt_out
        chunk_masks[t] = prompt_out["pred_masks_high_res"]
        chunk_count = 1

    # Prompt loss is counted once; every other slice appears in one direction.
    forward_indices, reverse_indices = _supervised_direction_indices(T, t)
    run_frames(forward_indices[1:], reverse=False)
    # Never retain the last forward graph across the direction boundary, but
    # preserve its detached values in the shared official memory bank.
    flush_chunk()
    if reverse_indices:
        run_frames(reverse_indices, reverse=True)
    flush_chunk()

    if distributed:
        import torch.distributed as dist
        scaler.unscale_(opt)
        for param in model.parameters():
            if not param.requires_grad:
                continue
            # Collective order must be identical even if a branch left this
            # parameter unused on one rank; otherwise torchrun can deadlock.
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(world_size)
    scaler.step(opt)
    scaler.update()
    return total_loss


@torch.no_grad()
def _eval_state3(model, earlystop_cases, points_val, device, max_cases=None,
                 epoch=None, out_path=None):
    """وضعیت ۳ (§۹): ۱۲ کاندید مدل جاری با میانگین ساده + پس‌پردازش §۱۰؛
    Dice بیمارمحور روی دو prompt ثابت زیرمجموعه‌ی ۴۰کیسی.
    پیوست‌بودن (دستور کاربر): اگر out_path داده شود، هر رکورد کیس بلافاصله
    با flush نوشته می‌شود (فایلِ حین اجرا = ناقص ولی سالم JSON)."""
    from sam21.core import postprocess, dice_score, wt_and_component, assemble_view_prob
    from sam21.runner import CaseRunner
    was_training = model.training
    model.eval()
    cases = earlystop_cases[:max_cases] if max_cases else earlystop_cases
    if out_path:
        done = set()
        prev = []
        if os.path.exists(out_path):
            try:
                prev = json.load(open(out_path))
                done = {r["case"] for r in prev}
            except Exception:
                prev, done = [], set()
        recs = list(prev)
        f = open(out_path, "w")
    ds = []
    for case in cases:
        d_case = None
        if case in done:
            d_case = next(r["dice"] for r in recs if r["case"] == case)
            ds.append(d_case)
            continue
        try:
            seg = nib.load(os.path.join(BRATS_ROOT, case, f"{case}_seg.nii.gz")).get_fdata().astype(np.uint8)
            runner = CaseRunner(model, os.path.join(BRATS_ROOT, case), case)
            point_records = points_val[case]["points"]
            point_tuples = [tuple(point["ijk"]) for point in point_records]
            all_candidates = runner.run_prompts(point_tuples)
            d_case = []
            for ijk, cands in zip(point_tuples, all_candidates):
                gt = wt_and_component(seg, ijk)
                fusion = np.mean([cands[m][v] for m in cands for v in cands[m]], axis=0)
                mask, fail = postprocess(fusion, ijk)
                d_case.append(0.0 if (fail or gt is None) else dice_score(mask, gt))
            runner.release()
            d_case = float(np.mean(d_case))
            ds.append(d_case)
        except Exception as e:
            if "runner" in locals():
                runner.release()
            raise RuntimeError(f"early-stop evaluation failed for {case}: {e}") from e
        if out_path and d_case is not None:
            recs.append({"epoch": epoch, "case": case, "dice": d_case})
            f.seek(0)
            json.dump(recs, f, indent=1)
            f.truncate()
            f.flush()
            os.fsync(f.fileno())
    if out_path:
        f.close()
    if was_training:
        model.train()
    return float(np.mean([d for d in ds if d is not None])) if ds else 0.0


def _atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _save_checkpoint(model, path, training=None):
    # Self-describing format consumed by core.load_video_predictor.
    from paths import SAM21_CKPT
    _atomic_torch_save({
        "checkpoint_type": "sam21_lora_adapted",
        "format_version": 1,
        "base_checkpoint": os.path.basename(SAM21_CKPT),
        "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA,
                 "scope": "image_encoder_attention"},
        "training": training or {},
        "model": model.state_dict(),
    }, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--lambda-dice", type=float, default=1.0)
    ap.add_argument("--lambda-bce", type=float, default=1.0)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--full-lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--bptt-chunk-slices", type=int, default=4,
                    help="فعال‌سازی هم‌زمان این تعداد برش؛ زیان کامل ۶۴ برش حفظ می‌شود")
    ap.add_argument("--eval-cases", type=int, default=None)
    ap.add_argument("--train-limit", type=int, default=None,
                    help="محدودکردن شمار بیماران هر epoch (smoke test)")
    ap.add_argument("--out-dir", default=None,
                    help="پوشه‌ی خروجی جدا برای اجرای موازی (پیش‌فرض CHECKPOINTS)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        globals()["CHECKPOINTS"] = a.out_dir
    train(a)
