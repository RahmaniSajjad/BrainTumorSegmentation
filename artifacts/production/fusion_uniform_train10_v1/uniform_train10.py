#!/usr/bin/env python3
"""Validation-free, 10%-train diagnostic for uniform-start Full Fusion.

This is intentionally outside the production source tree. It reads immutable
production candidates/stability packets and writes only under its own run
folder. It never writes a production checkpoint, selection lock, metric, or
manifest. The experiment is diagnostic: it measures whether learned weights
drift from an exactly uniform effective 1/12 initialization on training data.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from paths import BRATS_ROOT, CANDIDATES, MANIFEST_DIR, MODALITIES, SEED, VIEWS
from sam21.core import wt_and_component
from sam21.fusion import (HierarchicalFusion, STAGE1_IN_PER_CAND,
                          STAGE2_IN_PER_MOD_FULL, fusion_loss)
from sam21.fusion_inputs import (build_inputs, load_candidate_npz, load_stability,
                                 select_boundary_inner_indices, tensorize_inputs)

VERSION = 'uniform_train10_v1'
N_EPOCHS = 9
N_TRAIN = 88                  # nearest exact count to 0.10 * 876; fixed before execution
N_PROBE = 20                  # fixed stratified training-only probe
ORDER = [f'{m}/{v}' for m in MODALITIES for v in VIEWS]
CAND_ROOT = ROOT / 'runs/candidates/prod_lora_train'
STAB_ROOT = ROOT / 'runs/production/hotfix_center_failed_v1/bundle/train'
SUBSET = RUN / 'subset.json'
TRAJ = RUN / 'weight_trajectory.json'
AUTO = RUN / 'uniform_auto.pt'
FINAL = RUN / 'uniform_final.pt'
CONFIG = RUN / 'run_config.json'


def json_default(v):
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, np.ndarray): return v.tolist()
    raise TypeError(type(v).__name__)


def atomic_json(p: Path, x) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2, sort_keys=True,
                              default=json_default))
    os.replace(tmp, p)


def atomic_torch(p: Path, x) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    torch.save(x, tmp)
    os.replace(tmp, p)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def stratify(stats: list[dict]) -> dict[str, str]:
    vols = np.asarray([x['wt_mL'] for x in stats], dtype=float)
    q1, q2, q3 = np.quantile(vols, [0.25, 0.5, 0.75])
    result = {}
    for s in stats:
        q = 0 if s['wt_mL'] <= q1 else 1 if s['wt_mL'] <= q2 else 2 if s['wt_mL'] <= q3 else 3
        result[s['case']] = f"q{q}_et{int(s['has_et'])}_ncr{int(s['has_ncr'])}"
    return result


def hamilton(by_cell: dict[str, list[str]], target: int) -> dict[str, int]:
    cells = sorted(by_cell)
    total = sum(map(len, by_cell.values()))
    if not 0 <= target <= total: raise ValueError('bad target')
    out = {c: 1 if target >= len(cells) else 0 for c in cells}
    remain = target - sum(out.values())
    if remain <= 0: return out
    cap = {c: len(by_cell[c]) - out[c] for c in cells}
    denom = sum(cap.values())
    quota = {c: cap[c] * remain / denom for c in cells}
    extra = {c: math.floor(quota[c]) for c in cells}
    left = remain - sum(extra.values())
    for c in sorted(cells, key=lambda c: (-(quota[c] - extra[c]), c))[:left]: extra[c] += 1
    for c in cells: out[c] += extra[c]
    assert sum(out.values()) == target and all(out[c] <= len(by_cell[c]) for c in cells)
    return out


def choose(by_cell: dict[str, list[str]], target: int, tag: str) -> tuple[list[str], dict[str, int]]:
    alloc = hamilton(by_cell, target); out = []
    for c in sorted(by_cell):
        cases = sorted(by_cell[c], key=lambda case: hashlib.sha256(
            f'{SEED}|{tag}|{c}|{case}'.encode()).digest())
        out.extend(cases[:alloc[c]])
    assert len(out) == target == len(set(out))
    return sorted(out), alloc


def prepare() -> None:
    manifest = json.loads((ROOT / 'runs/manifest/manifest_v1.json').read_text())
    train = list(manifest['split']['train'])
    assert len(train) == 876 and len(set(train)) == 876
    stats = json.loads((ROOT / 'runs/manifest/case_stats.json').read_text())
    cells = stratify(stats)
    by_cell: dict[str, list[str]] = {}
    for case in train: by_cell.setdefault(cells[case], []).append(case)
    cases, alloc = choose(by_cell, N_TRAIN, VERSION + ':train')
    probe_cell: dict[str, list[str]] = {}
    for case in cases: probe_cell.setdefault(cells[case], []).append(case)
    probe, probe_alloc = choose(probe_cell, N_PROBE, VERSION + ':probe')
    x = {
        'kind': VERSION, 'seed': SEED, 'parent_train_cases': len(train),
        'n_train_cases': len(cases), 'n_probe_cases': len(probe),
        'training_fraction': len(cases) / len(train), 'cases': cases, 'probe_cases': probe,
        'stratum_allocation': alloc, 'probe_stratum_allocation': probe_alloc,
        'candidate_root': str(CAND_ROOT), 'stability_root': str(STAB_ROOT),
        'manifest_sha256': sha256(ROOT / 'runs/manifest/manifest_v1.json'),
        'points_train_sha256': sha256(ROOT / 'runs/manifest/points_train.json'),
    }
    if SUBSET.exists():
        old = json.loads(SUBSET.read_text())
        if old != x: raise RuntimeError('existing subset contract differs; refuse overwrite')
    else:
        atomic_json(SUBSET, x)
    print(f'[uniform10] PREPARE PASS train={len(cases)} probe={len(probe)} fraction={x["training_fraction"]:.6f}', flush=True)


class Dataset:
    def __init__(self, bank: dict, use_stability: bool = True):
        self.bank, self.use_stability, self.cache = bank, use_stability, {}
    def points(self, case): return select_boundary_inner_indices(self.bank[case])
    def load(self, case, pi):
        point = tuple(map(int, self.bank[case]['points'][pi]['ijk']))
        cand_path = CAND_ROOT / case / f'p{pi:02d}.npz'
        cands, qualities, stored = load_candidate_npz(str(cand_path), expected_bank_index=int(pi))
        if tuple(stored) != point: raise ValueError(f'candidate point mismatch {case} p{pi}')
        if case not in self.cache:
            ref = nib.load(str(Path(BRATS_ROOT) / case / f'{case}_seg.nii.gz'))
            self.cache[case] = (ref, ref.get_fdata().astype(np.uint8))
        ref, seg = self.cache[case]
        target = wt_and_component(seg, point)
        if target is None or not target.any(): raise ValueError(f'empty target {case} p{pi}')
        stab_path = STAB_ROOT / case / f'p{pi:02d}.npz'
        stability = load_stability(str(stab_path), expected_bank_index=int(pi), expected_point=point)
        s1, s2 = build_inputs(cands, qualities, point, ref, stability)
        return s1, s2, target.astype(np.float32), point


def order_for_epoch(cases: list[str], dataset: Dataset, epoch: int):
    ans = []
    for oi in np.random.default_rng(SEED + epoch).permutation(len(cases)):
        case = cases[int(oi)]
        for pi in dataset.points(case): ans.append((case, int(pi)))
    return ans


def prefetched(dataset: Dataset, cases: list[str], epoch: int, workers: int):
    order = order_for_epoch(cases, dataset, epoch)
    if workers <= 1:
        for case, pi in order: yield dataset.load(case, pi)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='uniform10-prefetch') as pool:
        pending, source = deque(), iter(order)
        def submit():
            try: c, p = next(source)
            except StopIteration: return False
            pending.append(pool.submit(dataset.load, c, p)); return True
        for _ in range(min(workers, len(order))): submit()
        while pending:
            f = pending.popleft(); submit(); yield f.result()


def zero_output_heads(model: HierarchicalFusion) -> None:
    for head in (model.stage1.head, model.stage2.head):
        torch.nn.init.zeros_(head.weight)
        if head.bias is not None: torch.nn.init.zeros_(head.bias)


def configure(model: HierarchicalFusion, stage: int, lr: float, opt) -> float:
    for p in model.stage1.parameters(): p.requires_grad_(stage in (1, 3))
    for p in model.stage2.parameters(): p.requires_grad_(stage in (2, 3))
    actual = lr if stage < 3 else 0.3 * lr
    for group in opt.param_groups: group['lr'] = actual
    model.stage1.train(stage in (1, 3)); model.stage2.train(stage in (2, 3))
    return actual


def stage_of(epoch: int) -> int: return min(3, ((epoch - 1) * 3) // N_EPOCHS + 1)


def forward_for_stage(model, s1, s2, target, point, stage, lam_prompt, lam_smooth):
    """Same loss and freezing semantics as production Fusion, retaining weights."""
    if stage == 1:
        wv, probs_mod = model.fuse_views(s1)
        losses = []
        for i, m in enumerate(MODALITIES):
            loss, _ = fusion_loss(probs_mod[:, i:i+1], target, [point], [wv[m]], lam_prompt, lam_smooth)
            losses.append(loss)
        # Stage 2 is untouched and head-zeroed, so its exact output is uniform 1/4.
        wm = torch.full_like(probs_mod, 1.0 / len(MODALITIES))
        return torch.stack(losses).mean(), wv, wm
    if stage == 2:
        with torch.no_grad(): wv, probs_mod = model.fuse_views(s1)
        wm, final = model.fuse_modalities(probs_mod.detach(), s2)
        loss, _ = fusion_loss(final, target, [point], [wm], lam_prompt, lam_smooth)
        return loss, wv, wm
    out = model(s1, s2)
    weights = list(out['w_view'].values()) + [out['w_mod']]
    loss, _ = fusion_loss(out['prob_final'], target, [point], weights, lam_prompt, lam_smooth)
    return loss, out['w_view'], out['w_mod']


def zero_acc():
    return {'n_prompts': 0, 'effective12_sum_all': np.zeros(12), 'effective12_sum_target': np.zeros(12),
            'modality4_sum_all': np.zeros(4), 'modality4_sum_target': np.zeros(4),
            'view12_sum_all': np.zeros(12), 'view12_sum_target': np.zeros(12),
            'l1_all': 0., 'l1_target': 0., 'entropy_all': 0., 'entropy_target': 0.,
            'argmax_target_count': np.zeros(12), 'argmax_target_total': 0}


def add_stats(acc, wv, wm, target):
    eff = torch.stack([wm[0, mi] * wv[m][0, vi]
                       for mi, m in enumerate(MODALITIES) for vi in range(len(VIEWS))])
    view = torch.stack([wv[m][0] for m in MODALITIES])
    view12 = view.reshape(len(MODALITIES) * len(VIEWS), *view.shape[2:])
    tgt = torch.as_tensor(target[0, 0] > .5, device=eff.device)
    def av(x, mask=None):
        y = x if mask is None else x[:, mask]
        return y.mean(dim=tuple(range(1, y.ndim))).detach().float().cpu().numpy()
    acc['n_prompts'] += 1
    # eff and view have shape [C,D,H,W]; modality weights retain batch [1,4,D,H,W].
    wm0 = wm[0]
    acc['effective12_sum_all'] += av(eff); acc['effective12_sum_target'] += av(eff, tgt)
    acc['modality4_sum_all'] += av(wm0); acc['modality4_sum_target'] += av(wm0, tgt)
    acc['view12_sum_all'] += av(view12); acc['view12_sum_target'] += av(view12, tgt)
    for scope, mask in [('all', None), ('target', tgt)]:
        e = eff if mask is None else eff[:, mask]
        acc['l1_' + scope] += float((e - 1/12).abs().sum(dim=0).mean().detach().float().cpu())
        acc['entropy_' + scope] += float((-(e.clamp_min(1e-12) * e.clamp_min(1e-12).log()).sum(dim=0)).mean().detach().float().cpu())
    winners = eff[:, tgt].argmax(dim=0).detach().cpu().numpy()
    acc['argmax_target_count'] += np.bincount(winners, minlength=12)
    acc['argmax_target_total'] += int(winners.size)


def finish(acc):
    n = acc['n_prompts']; assert n > 0
    return {
        'n_prompts': n, 'candidate_order': ORDER,
        'effective12_prompt_mean': (acc['effective12_sum_target'] / n).tolist(),
        'effective12_all_voxel_prompt_mean': (acc['effective12_sum_all'] / n).tolist(),
        'modality4_prompt_mean': (acc['modality4_sum_target'] / n).tolist(),
        'view12_prompt_mean': (acc['view12_sum_target'] / n).tolist(),
        'l1_from_uniform_per_voxel_mean': {'target': acc['l1_target']/n, 'all': acc['l1_all']/n},
        'entropy_per_voxel_mean': {'target': acc['entropy_target']/n, 'all': acc['entropy_all']/n},
        'argmax_target_voxel_fraction': (acc['argmax_target_count']/max(1, acc['argmax_target_total'])).tolist(),
    }


@torch.inference_mode()
def probe(model, dataset, cases, device):
    was1, was2 = model.stage1.training, model.stage2.training
    model.eval(); acc = zero_acc()
    for case in cases:
        for pi in dataset.points(case):
            s1, s2, target_np, _ = dataset.load(case, pi)
            s1t, s2t = tensorize_inputs(s1, s2, device)
            target = torch.from_numpy(target_np)[None, None].to(device)
            out = model(s1t, s2t); add_stats(acc, out['w_view'], out['w_mod'], target)
            del s1t, s2t, target, out
    model.stage1.train(was1); model.stage2.train(was2)
    return finish(acc)


def selftest() -> None:
    torch.manual_seed(SEED)
    m = HierarchicalFusion(True)
    zero_output_heads(m)
    side = 8
    s1 = {mod: torch.randn(1, 3 * STAGE1_IN_PER_CAND, side, side, side) for mod in MODALITIES}
    s2 = torch.randn(1, len(MODALITIES) * (STAGE2_IN_PER_MOD_FULL - 1) + 1, side, side, side)
    out = m(s1, s2)
    eff = torch.stack([out['w_mod'][0, mi] * out['w_view'][mod][0, vi]
                       for mi, mod in enumerate(MODALITIES) for vi in range(len(VIEWS))])
    assert float((eff - 1/12).abs().max().detach()) < 1e-7
    assert float((out['w_mod'] - 1/4).abs().max().detach()) < 1e-7
    for mod in MODALITIES: assert float((out['w_view'][mod] - 1/3).abs().max().detach()) < 1e-7
    print('UNIFORM20 SELFTEST: PASS exact effective weights = 1/12')


def train(a) -> None:
    prepare()
    subset = json.loads(SUBSET.read_text())
    train_cases, probe_cases = subset['cases'], subset['probe_cases']
    bank = json.loads((Path(MANIFEST_DIR) / 'points_train.json').read_text())
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    model = HierarchicalFusion(use_stability=True).to(a.device)
    zero_output_heads(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    history = []
    if a.resume and AUTO.exists():
        ck = torch.load(AUTO, map_location=a.device, weights_only=False)
        if ck.get('kind') != VERSION: raise RuntimeError('incompatible resume checkpoint')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); history = ck['history']
        start = int(ck['epoch']) + 1
    else:
        if AUTO.exists() or FINAL.exists(): raise RuntimeError('existing output; use --resume or a new run directory')
        start = 1
    cfg = {'kind': VERSION, 'diagnostic_only': True, 'validation_used': False, 'test_used': False,
           'epochs': N_EPOCHS, 'seed': SEED, 'device': a.device, 'prefetch_workers': a.prefetch_workers,
           'lr': a.lr, 'weight_decay': a.weight_decay, 'lam_prompt': a.lam_prompt, 'lam_smooth': a.lam_smooth,
           'initialization': 'stage1.head and stage2.head weights/biases set to zero; softmax outputs exactly 1/3 and 1/4, effective 1/12',
           'subset_sha256': sha256(SUBSET), 'candidate_root': str(CAND_ROOT), 'stability_root': str(STAB_ROOT),
           'candidate_root_read_only': True, 'stability_root_read_only': True}
    atomic_json(CONFIG, cfg)
    dataset = Dataset(bank, True)
    if not history:
        p0 = probe(model, dataset, probe_cases, a.device)
        maxerr = max(abs(v - 1/12) for v in p0['effective12_prompt_mean'])
        if maxerr >= 1e-7: raise RuntimeError(f'epoch-0 uniform assertion failed: {maxerr}')
        history.append({'epoch': 0, 'stage': 0, 'kind': 'pre_optimization_probe', 'weight_probe': p0, 'max_abs_effective12_error': maxerr})
        atomic_json(TRAJ, {'kind': VERSION, 'config': cfg, 'history': history})
        print('[uniform10] epoch=0 exact-uniform probe PASS', flush=True)
    for epoch in range(start, N_EPOCHS + 1):
        stage = stage_of(epoch); lr = configure(model, stage, a.lr, opt)
        model.train(); losses=[]; begin=time.time()
        for s1, s2, target_np, point in prefetched(dataset, train_cases, epoch, a.prefetch_workers):
            s1t, s2t = tensorize_inputs(s1, s2, a.device)
            target = torch.from_numpy(target_np)[None, None].to(a.device)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = forward_for_stage(model, s1t, s2t, target, point, stage, a.lam_prompt, a.lam_smooth)
            if not torch.isfinite(loss): raise RuntimeError(f'non-finite loss at epoch {epoch}')
            loss.backward(); opt.step(); losses.append(float(loss.detach()))
            del s1t, s2t, target, loss
        p = probe(model, dataset, probe_cases, a.device)
        rec={'epoch':epoch, 'stage':stage, 'learning_rate':lr, 'train_loss':float(np.mean(losses)),
             'n_train_prompts':len(losses), 'elapsed_seconds':time.time()-begin, 'weight_probe':p}
        history.append(rec)
        atomic_json(TRAJ, {'kind': VERSION, 'config': cfg, 'history': history})
        atomic_torch(AUTO, {'kind':VERSION, 'epoch':epoch, 'model':model.state_dict(), 'optimizer':opt.state_dict(), 'history':history})
        flair_eff = sum(p['effective12_prompt_mean'][9:12])
        print(f'[uniform10] epoch={epoch}/{N_EPOCHS} stage={stage} loss={rec["train_loss"]:.5f} flair_effective={flair_eff:.5f} l1={p["l1_from_uniform_per_voxel_mean"]["target"]:.5f}', flush=True)
    atomic_torch(FINAL, {'kind':VERSION, 'epoch':N_EPOCHS, 'model':model.state_dict(), 'history':history})
    print(f'[uniform10] DONE trajectory={TRAJ}', flush=True)


def smoke(a) -> None:
    prepare()
    subset = json.loads(SUBSET.read_text())
    bank = json.loads((Path(MANIFEST_DIR) / 'points_train.json').read_text())
    data = Dataset(bank, True); case = subset['cases'][0]; pi = data.points(case)[0]
    s1, s2, target_np, _ = data.load(case, pi)
    model = HierarchicalFusion(True).to(a.device); zero_output_heads(model); model.eval()
    s1t, s2t = tensorize_inputs(s1, s2, a.device)
    with torch.inference_mode(): out = model(s1t, s2t)
    eff = torch.stack([out['w_mod'][0, mi] * out['w_view'][m][0, vi]
                       for mi, m in enumerate(MODALITIES) for vi in range(len(VIEWS))])
    err = float((eff - 1/12).abs().max().detach().cpu())
    target = torch.from_numpy(target_np)[None, None].to(a.device)
    acc = zero_acc(); add_stats(acc, out['w_view'], out['w_mod'], target)
    summary = finish(acc)
    assert err < 1e-7 and target_np.any() and len(summary['effective12_prompt_mean']) == 12
    print(f'[uniform10] SMOKE PASS case={case} p{pi} max_uniform_error={err:.3g}', flush=True)


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('prepare'); p.set_defaults(fn=lambda a: prepare())
    p=sub.add_parser('selftest'); p.set_defaults(fn=lambda a: selftest())
    p=sub.add_parser('smoke'); p.add_argument('--device',default='cuda:0'); p.set_defaults(fn=smoke)
    p=sub.add_parser('train'); p.add_argument('--device',default='cuda:0'); p.add_argument('--prefetch-workers',type=int,default=2); p.add_argument('--lr',type=float,default=1e-3); p.add_argument('--weight-decay',type=float,default=1e-2); p.add_argument('--lam-prompt',type=float,default=.1); p.add_argument('--lam-smooth',type=float,default=1e-3); p.add_argument('--resume',action='store_true'); p.set_defaults(fn=train)
    a=ap.parse_args(); a.fn(a)
if __name__=='__main__': main()
