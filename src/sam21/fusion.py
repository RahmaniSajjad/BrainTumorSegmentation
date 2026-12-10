"""Hierarchical confidence/stability fusion for the registered MRI volumes.

Both stages produce convex, voxel-wise weights.  Stage one shares one real
three-level 3-D U-Net across modalities and fuses the three views.  Stage two
fuses the four modality probabilities.  The full variant additionally sees
per-modality perturbation statistics and cross-modality features computed from
Q_m *after* view fusion.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import MODALITIES, VIEWS

N_MOD = len(MODALITIES)
N_VIEW = len(VIEWS)

# Per view: probability, logit, entropy, three physical-distance components,
# physical slice distance, view-label agreement, genuine SAM quality, modality
# one-hot and view one-hot.
STAGE1_IN_PER_CAND = 1 + 1 + 1 + 3 + 1 + 1 + 1 + N_MOD + N_VIEW  # 16

STAGE2_STABILITY_MAPS = 5  # mean, variance, abs deviation, entropy, agreement
STAGE2_REL_VOLUME = 6      # one scalar (broadcast map) per perturbation
STAGE2_IN_PER_MOD_FULL = 1 + N_MOD + STAGE2_STABILITY_MAPS + 1 + STAGE2_REL_VOLUME
# Basic receives exactly the same channels, with perturbation-derived channels set
# to zero.  This fixes the architecture in the stability ablation.
STAGE2_IN_PER_MOD_BASIC = STAGE2_IN_PER_MOD_FULL
# Agreement/dispersion are computed dynamically from Q_m.  Overall failure is
# read from the stored perturbation packet.
# Both variants receive central cross-modality agreement and dispersion.
# Full adds only the perturbation-derived overall failure-rate map.
STAGE2_GLOBAL_FULL = 3
STAGE2_GLOBAL_BASIC = 3
STAGE2_STATIC_GLOBAL_FULL = 1
STAGE2_STATIC_GLOBAL_BASIC = 1


def _conv_gn(cin: int, cout: int) -> nn.Sequential:
    groups = min(8, cout)
    while cout % groups:
        groups -= 1
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(groups, cout),
        nn.SiLU(),
    )


class ResBlock3d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = _conv_gn(ch, ch)
        self.c2 = _conv_gn(ch, ch)

    def forward(self, x):
        return x + self.c2(self.c1(x))


class FusionUNet3d(nn.Module):
    """Light three-level 3-D U-Net with residual blocks and real skip links."""

    def __init__(self, c_in: int, n_out: int, base=(16, 32, 64)):
        super().__init__()
        b1, b2, b3 = base
        self.stem = _conv_gn(c_in, b1)
        self.r1 = ResBlock3d(b1)
        self.d2 = nn.Conv3d(b1, b2, 3, stride=2, padding=1)
        self.n2 = nn.GroupNorm(8, b2)
        self.r2 = ResBlock3d(b2)
        self.d3 = nn.Conv3d(b2, b3, 3, stride=2, padding=1)
        self.n3 = nn.GroupNorm(8, b3)
        self.r3 = ResBlock3d(b3)
        self.u2 = nn.ConvTranspose3d(b3, b2, 2, stride=2)
        self.merge2 = _conv_gn(2 * b2, b2)
        self.r2u = ResBlock3d(b2)
        self.u1 = nn.ConvTranspose3d(b2, b1, 2, stride=2)
        self.merge1 = _conv_gn(2 * b1, b1)
        self.r1u = ResBlock3d(b1)
        self.head = nn.Conv3d(b1, n_out, 1)

    @staticmethod
    def _match(x, ref):
        if x.shape[-3:] == ref.shape[-3:]:
            return x
        return F.interpolate(x, size=ref.shape[-3:], mode="trilinear",
                             align_corners=False)

    def forward(self, x):
        spatial = x.shape[-3:]
        x1 = self.r1(self.stem(x))
        x2 = self.r2(F.silu(self.n2(self.d2(x1))))
        x3 = self.r3(F.silu(self.n3(self.d3(x2))))
        y2 = self._match(self.u2(x3), x2)
        y2 = self.r2u(self.merge2(torch.cat([y2, x2], dim=1)))
        y1 = self._match(self.u1(y2), x1)
        y1 = self.r1u(self.merge1(torch.cat([y1, x1], dim=1)))
        weights = self.head(y1)
        if weights.shape[-3:] != spatial:
            weights = F.interpolate(weights, size=spatial, mode="trilinear",
                                    align_corners=False)
        return torch.softmax(weights, dim=1)


class ViewFusionNet(FusionUNet3d):
    def __init__(self):
        super().__init__(N_VIEW * STAGE1_IN_PER_CAND, N_VIEW)


class ModalityFusionNet(FusionUNet3d):
    def __init__(self, use_stability: bool):
        per = STAGE2_IN_PER_MOD_FULL if use_stability else STAGE2_IN_PER_MOD_BASIC
        glob = STAGE2_GLOBAL_FULL if use_stability else STAGE2_GLOBAL_BASIC
        super().__init__(N_MOD * per + glob, N_MOD)
        self.use_stability = use_stability


class HierarchicalFusion(nn.Module):
    """Two-stage convex fusion.

    ``s1[m]`` has ``3 * STAGE1_IN_PER_CAND`` channels.  ``s2`` contains
    per-modality *static* features without Q_m and, in the full variant, one
    final overall-failure channel.  Cross-modality maps are intentionally
    computed inside ``fuse_modalities`` from the learned Q_m values.
    """

    def __init__(self, use_stability: bool = False):
        super().__init__()
        self.stage1 = ViewFusionNet()
        self.stage2 = ModalityFusionNet(use_stability)
        self.use_stability = use_stability

    def fuse_views(self, s1):
        w_view = {m: self.stage1(s1[m]) for m in MODALITIES}
        probs_mod = []
        for m in MODALITIES:
            x = s1[m]
            pv = torch.stack(
                [x[:, vi * STAGE1_IN_PER_CAND] for vi in range(N_VIEW)], dim=1)
            probs_mod.append((w_view[m] * pv).sum(dim=1, keepdim=True))
        return w_view, torch.cat(probs_mod, dim=1)

    @staticmethod
    def cross_modality_features(probs_mod):
        labels = probs_mod >= 0.5
        frac_pos = labels.float().mean(dim=1, keepdim=True)
        agreement = torch.maximum(frac_pos, 1.0 - frac_pos)
        dispersion = probs_mod.float().std(dim=1, keepdim=True, unbiased=False)
        return agreement.to(probs_mod.dtype), dispersion.to(probs_mod.dtype)

    def fuse_modalities(self, probs_mod, s2):
        per = STAGE2_IN_PER_MOD_FULL if self.use_stability else STAGE2_IN_PER_MOD_BASIC
        per_extra = per - 1
        static_global = STAGE2_STATIC_GLOBAL_FULL
        expected = N_MOD * per_extra + static_global
        if s2.ndim != 5 or s2.shape[1] != expected:
            got = tuple(s2.shape) if hasattr(s2, "shape") else type(s2)
            raise ValueError(f"stage-2 static input expects {expected} channels; got {got}")

        blocks = []
        pos = 0
        for mi in range(N_MOD):
            blocks.extend((probs_mod[:, mi:mi + 1], s2[:, pos:pos + per_extra]))
            pos += per_extra
        agreement, dispersion = self.cross_modality_features(probs_mod)
        blocks.extend((agreement, dispersion))
        # The final channel is perturbation failure rate for Full and exact
        # zero for Basic; both networks therefore have the same architecture.
        blocks.append(s2[:, pos:pos + 1])
        s2_in = torch.cat(blocks, dim=1)
        w_mod = self.stage2(s2_in)
        return w_mod, (w_mod * probs_mod).sum(dim=1, keepdim=True)

    def forward(self, s1, s2):
        w_view, probs_mod = self.fuse_views(s1)
        w_mod, prob_final = self.fuse_modalities(probs_mod, s2)
        return {"w_view": w_view, "probs_mod": probs_mod,
                "w_mod": w_mod, "prob_final": prob_final}


def fusion_loss(pred_prob, target_mask, point_ijk, w_map,
                lam_prompt=0.1, lam_smooth=1e-3, eps=1e-6):
    """Soft Dice + BCE + point consistency + spatial weight smoothness."""
    bce = F.binary_cross_entropy(pred_prob.clamp(eps, 1 - eps), target_mask)
    p, t = pred_prob.flatten(1), target_mask.flatten(1)
    inter = (p * t).sum(1)
    dice = 1 - ((2 * inter + eps) / (p.sum(1) + t.sum(1) + eps)).mean()
    point_loss = pred_prob.new_zeros(())
    for bi in range(pred_prob.shape[0]):
        i, j, k = (int(x) for x in point_ijk[bi])
        i = min(max(i, 0), pred_prob.shape[-3] - 1)
        j = min(max(j, 0), pred_prob.shape[-2] - 1)
        k = min(max(k, 0), pred_prob.shape[-1] - 1)
        point_loss = point_loss + (1 - pred_prob[bi, 0, i, j, k])
    point_loss = point_loss / max(1, pred_prob.shape[0])
    smooth = pred_prob.new_zeros(())
    for weights in w_map:
        # Spatial mean per map, sum over maps, then mean over batch.
        for d in (-3, -2, -1):
            per_map = weights.diff(dim=d).abs().mean(dim=(-3, -2, -1))
            smooth = smooth + per_map.sum(dim=1).mean()
    loss = bce + dice + lam_prompt * point_loss + lam_smooth * smooth
    return loss, {"bce": float(bce.detach()), "dice": float(dice.detach()),
                  "point": float(point_loss.detach()),
                  "smooth": float(smooth.detach())}
