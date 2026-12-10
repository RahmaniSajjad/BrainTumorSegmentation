"""تست واحد ماژول‌های تلفیق §۷–۸، پایداری §۶ و سنجه‌ها §۱۲ با داده‌ی سنتزی.
اجرای سریع روی GPU 1 (سبک) — خروجی PASS/FAIL برای هر بخش."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
import torch.nn.functional as F

from paths import MODALITIES, VIEWS
from sam21.fusion import (HierarchicalFusion, ViewFusionNet, ModalityFusionNet,
                          fusion_loss, STAGE1_IN_PER_CAND,
                          STAGE2_IN_PER_MOD_BASIC, STAGE2_IN_PER_MOD_FULL,
                          STAGE2_GLOBAL_FULL, STAGE2_STATIC_GLOBAL_FULL, N_VIEW, N_MOD)
from sam21.stability import (perturbation_offsets_mm, world_to_ijk_offset,
                             shifted_ijk, operational_failure, entropy_map,
                             ModalityStabilityAccumulator,
                             global_stability_features)
from sam21 import metrics as M

DEV = os.environ.get("SAM_BTS_TEST_DEVICE", "cuda:0") if torch.cuda.is_available() else "cpu"
PASS = []
FAIL = []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def test_fusion_shapes():
    """آزمون ۱: شکل‌ها و قراردادهای معماری — نسخه‌ی بدون پایداری."""
    torch.manual_seed(42)
    net = HierarchicalFusion(use_stability=False).to(DEV)
    B, X, Y, Z = 1, 32, 40, 48
    s1 = {m: torch.randn(B, N_VIEW * STAGE1_IN_PER_CAND, X, Y, Z, device=DEV)
          for m in MODALITIES}
    # کانال ۰ِ هر نما = prob (سایگموید مستقیم وارد می‌شود)
    for m in MODALITIES:
        for vi in range(N_VIEW):
            s1[m][:, vi * STAGE1_IN_PER_CAND] = torch.sigmoid(
                s1[m][:, vi * STAGE1_IN_PER_CAND])
    s2 = torch.rand(B, N_MOD * (STAGE2_IN_PER_MOD_BASIC - 1) + STAGE2_STATIC_GLOBAL_FULL, X, Y, Z, device=DEV)
    out = net(s1, s2)
    check("fusion:shape w_view",
          all(w.shape == (B, N_VIEW, X, Y, Z) for w in out["w_view"].values()))
    check("fusion:shape w_mod", out["w_mod"].shape == (B, N_MOD, X, Y, Z))
    check("fusion:shape prob", out["prob_final"].shape == (B, 1, X, Y, Z))
    # محدب بودن: مجموع وزن‌ها = ۱، غیرمنفی
    for m in MODALITIES:
        s = out["w_view"][m].sum(dim=1)
        check(f"fusion:convex view {m}", bool((s > 0.999).all() and (s < 1.001).all()))
    s = out["w_mod"].sum(dim=1)
    check("fusion:convex mod", bool((s > 0.999).all() and (s < 1.001).all()))
    check("fusion:prob range", bool((out["prob_final"] >= 0).all()
                                    and (out["prob_final"] <= 1).all()))
    # شمار پارامتر (سبک بودن)
    n = sum(p.numel() for p in net.parameters())
    check("fusion:param count light", n < 2_000_000, f"({n/1e6:.2f}M)")


def test_fusion_full_version():
    """آزمون ۲: نسخه‌ی کامل با پایداری — شکل ورودی مرحله ۲."""
    torch.manual_seed(42)
    net = HierarchicalFusion(use_stability=True).to(DEV)
    B, X, Y, Z = 1, 32, 40, 48
    s1 = {m: torch.rand(B, N_VIEW * STAGE1_IN_PER_CAND, X, Y, Z, device=DEV)
          for m in MODALITIES}
    # s2 = ۴ بسته‌ی پایداری (۶ کانال + one-hot ۴) بدون prob + ۳ مشترک
    C2 = N_MOD * (STAGE2_IN_PER_MOD_FULL - 1) + STAGE2_STATIC_GLOBAL_FULL
    s2 = torch.rand(B, C2, X, Y, Z, device=DEV)
    out = net(s1, s2)
    check("fusion-full:prob shape", out["prob_final"].shape == (B, 1, X, Y, Z))


def test_loss_and_backprop():
    """آزمون ۳: هزینه §۸ + گرادیان به هر دو مرحله."""
    torch.manual_seed(42)
    net = HierarchicalFusion(use_stability=False).to(DEV)
    B, X, Y, Z = 1, 24, 24, 24
    s1 = {m: torch.rand(B, N_VIEW * STAGE1_IN_PER_CAND, X, Y, Z, device=DEV)
          for m in MODALITIES}
    s2 = torch.rand(B, N_MOD * (STAGE2_IN_PER_MOD_BASIC - 1) + STAGE2_STATIC_GLOBAL_FULL, X, Y, Z, device=DEV)
    # هدف سنتزی: کره‌ای حول نقطه
    ii, jj, kk = torch.meshgrid(torch.arange(X), torch.arange(Y), torch.arange(Z),
                                indexing="ij")
    ctr = (X // 2, Y // 2, Z // 2)
    tgt = (((ii - ctr[0])**2 + (jj - ctr[1])**2 + (kk - ctr[2])**2) < 8**2
           ).float()[None, None].to(DEV)
    out = net(s1, s2)
    loss, parts = fusion_loss(out["prob_final"], tgt, [ctr],
                              list(out["w_view"].values()) + [out["w_mod"]])
    loss.backward()
    g1 = any(p.grad is not None and p.grad.abs().sum() > 0
             for p in net.stage1.parameters())
    g2 = any(p.grad is not None and p.grad.abs().sum() > 0
             for p in net.stage2.parameters())
    check("loss:finite", bool(torch.isfinite(loss)), f"loss={float(loss.detach()):.4f}")
    check("loss:grad stage1", g1)
    check("loss:grad stage2", g2)
    check("loss:parts", set(parts) == {"bce", "dice", "point", "smooth"})


def test_three_stage_training_steps():
    """آزمون ۴: سه مرحله‌ی آموزش §۸ — فریز/آزادسازی پارامترها."""
    net = HierarchicalFusion(use_stability=False)
    # مرحله ۱: فقط stage1
    for p in net.stage2.parameters():
        p.requires_grad_(False)
    ok1 = all(not p.requires_grad for p in net.stage2.parameters())
    for p in net.stage2.parameters():
        p.requires_grad_(True)
    # مرحله ۲: فقط stage2
    for p in net.stage1.parameters():
        p.requires_grad_(False)
    ok2 = all(not p.requires_grad for p in net.stage1.parameters())
    for p in net.stage1.parameters():
        p.requires_grad_(True)
    # مرحله ۳: هر دو
    ok3 = all(p.requires_grad for p in net.parameters())
    check("training:3-stage freeze/unfreeze", ok1 and ok2 and ok3)


def test_stability():
    """آزمون ۵: ویژگی‌های پایداری §۶."""
    off = perturbation_offsets_mm()
    check("stab:6 offsets ±2mm", off.shape == (6, 3)
          and np.allclose(np.abs(off).max(axis=1), 2.0))
    # تبدیل affine: هویت
    aff = np.eye(4)
    ijk = shifted_ijk((10, 10, 10), aff, [2.0, 0, 0], (240, 240, 155))
    check("stab:identity shift", ijk == (12, 10, 10))
    # affine با spacing های نابرابر
    aff2 = np.diag([1.0, 2.0, 3.0, 1.0])
    ijk2 = shifted_ijk((10, 10, 10), aff2, [0, 4.0, 0], (240, 240, 155))
    check("stab:affine spacing", ijk2 == (10, 12, 10))
    # failure عملیاتی
    z = np.zeros((8, 8, 8), dtype=np.float32)
    check("stab:failure empty", operational_failure(z, (4, 4, 4)))
    good = np.zeros((8, 8, 8), dtype=np.float32)
    good[2:6, 2:6, 2:6] = 1.0
    check("stab:failure ok", not operational_failure(good, (4, 4, 4)))
    check("stab:failure point-out", operational_failure(good, (0, 0, 0)))
    # انباشت ۷ حجم + بسته‌ی ویژگی
    acc = ModalityStabilityAccumulator((8, 8, 8))
    acc.add(good, False)
    for i in range(6):
        if i < 2:
            acc.add(None, True)          # ۲ failure
        else:
            acc.add(good * (0.9 if i % 2 else 1.0), False)
    check("stab:ready", acc.ready)
    feats = acc.features()
    check("stab:fail rate", abs(feats["fail_rate"] - 2 / 6) < 1e-9)
    check("stab:channels", all(k in feats for k in
          ("mean", "var", "abs_dev", "entropy_center", "mask_agreement")))
    check("stab:entropy range", float(feats["entropy_center"].max()) <= 1.0 + 1e-6)
    # ویژگی مشترک
    cp = {m: good for m in MODALITIES}
    gf = global_stability_features(cp, {m: 2 for m in MODALITIES})
    check("stab:global fail 24", abs(gf["overall_fail_rate"] - 8 / 24) < 1e-9)
    check("stab:global shapes", gf["cross_mod_agreement"].shape == (8, 8, 8))


def test_metrics():
    """آزمون ۶: سنجه‌های §۱۲ روی داده‌ی سنتزی با پاسخ تحلیلی."""
    # دو مکعب ۸³ هم‌مرکز با آفست ۲ voxel: Dice تحلیلی = 2*216/(2*216+2*3*64*... )
    a = np.zeros((32, 32, 32), bool)
    b = np.zeros((32, 32, 32), bool)
    a[8:16, 8:16, 8:16] = True
    b[10:18, 8:16, 8:16] = True   # همپوشانی 6×8×8=384
    cm = M.confusion_metrics(a, b)
    inter = 6 * 8 * 8
    exp_dice = 2 * inter / (512 + 512)
    check("metrics:dice analytic", abs(cm["dice"] - exp_dice) < 1e-6,
          f"({cm['dice']:.4f} vs {exp_dice:.4f})")
    # HD95: هویتی = 0
    check("metrics:hd95 identical", M.hd95(a, a) == 0.0)
    # NSD هویتی = 1
    check("metrics:nsd identical", M.nsd(a, a) == 1.0)
    # ماسک خالی ⇒ None
    check("metrics:hd95 empty", M.hd95(np.zeros_like(a), a) is None)
    # full_metrics با failure ⇒ dice=0
    fm = M.full_metrics(np.zeros_like(a), a, failed=True)
    check("metrics:failure zero", fm["dice"] == 0.0 and fm["hd95"] is None)
    # bootstrap
    rng = np.random.default_rng(0)
    vals = rng.normal(0.7, 0.15, 120)
    ci = M.bootstrap_ci(vals, n_boot=2000)
    check("metrics:bootstrap covers mean",
          ci["ci95_lo"] < ci["mean"] < ci["ci95_hi"])
    # paired wilcoxon: شیفت مثبت معنادار
    rng = np.random.default_rng(1)
    x = rng.normal(0.6, 0.1, 100)
    y = x - 0.05
    w = M.paired_wilcoxon({f"c{i}": x[i] for i in range(100)},
                          {f"c{i}": y[i] for i in range(100)})
    check("metrics:wilcoxon detects", w["p"] < 0.001)
    # sensitivity analysis — با واریانس درون‌کیسی واقعی (promptها پراکنده)
    d = {f"c{i}": list(rng.normal(0.6 + 0.1 * i / 50, 0.15, 10)) for i in range(50)}
    sa = M.sensitivity_analysis(d)
    check("metrics:sensitivity shares",
          sa["var_within_share"] is not None
          and abs(sa["var_within_share"] + sa["var_between_share"] - 1) < 1e-9,
          f"(w={sa['var_within_share']:.3f})")
    check("metrics:sensitivity n", sa["n_cases"] == 50)


def test_integration_fusion_with_stability():
    """آزمون ۷: انتها‌به‌انتها — ویژگی‌های پایداری سنتزی → ورودی مرحله ۲
    نسخه‌ی کامل → خروجی + هزینه."""
    torch.manual_seed(42)
    net = HierarchicalFusion(use_stability=True).to(DEV)
    B, X, Y, Z = 1, 24, 28, 32
    s1 = {m: torch.rand(B, N_VIEW * STAGE1_IN_PER_CAND, X, Y, Z, device=DEV)
          for m in MODALITIES}
    # بسته‌های پایداری سنتزی برای ۴ مدالیته + ویژگی مشترک
    # قرارداد کانال per (بدون prob که در forward الحاق می‌شود):
    # five maps + fail rate + six relative-volume scalars (۱۲) + one-hot (۴)
    per_mod_feats = []
    for m in MODALITIES:
        stab = torch.rand(B, 12, X, Y, Z, device=DEV)
        oh = F.one_hot(torch.tensor([MODALITIES.index(m)]), N_MOD
                       ).float().to(DEV)[:, :, None, None, None].expand(
                           B, N_MOD, X, Y, Z)
        per_mod_feats.append(torch.cat([stab, oh], dim=1))
    glob = torch.rand(B, STAGE2_STATIC_GLOBAL_FULL, X, Y, Z, device=DEV)
    s2 = torch.cat(per_mod_feats + [glob], dim=1)
    C2 = N_MOD * (STAGE2_IN_PER_MOD_FULL - 1) + STAGE2_STATIC_GLOBAL_FULL
    check("integration:s2 channels", s2.shape[1] == C2,
          f"({s2.shape[1]} vs {C2})")
    out = net(s1, s2)
    tgt = (torch.rand(B, 1, X, Y, Z, device=DEV) > 0.5).float()
    loss, _ = fusion_loss(out["prob_final"], tgt, [(X // 2, Y // 2, Z // 2)],
                          list(out["w_view"].values()) + [out["w_mod"]])
    check("integration:forward+loss finite", bool(torch.isfinite(loss)))


if __name__ == "__main__":
    print(f"device={DEV}", flush=True)
    test_fusion_shapes()
    test_fusion_full_version()
    test_loss_and_backprop()
    test_three_stage_training_steps()
    test_stability()
    test_metrics()
    test_integration_fusion_with_stability()
    print(f"\n=== {len(PASS)} PASS / {len(FAIL)} FAIL ===", flush=True)
    if FAIL:
        print("FAILED:", FAIL, flush=True)
        sys.exit(1)
