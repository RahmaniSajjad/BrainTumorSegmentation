#!/usr/bin/env python3
"""Read-only validation diagnostics for the 12 saved SAM candidates.

It never invokes SAM, does not load checkpoints, and writes only under this
external run directory.  Candidate files and BraTS labels are read-only.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from paths import BRATS_ROOT, MANIFEST_DIR, MODALITIES, VIEWS
from sam21.core import postprocess, wt_and_component
from sam21.metrics import full_metrics
from sam21.fusion_inputs import load_candidate_npz, select_boundary_inner_indices

RUN = Path(__file__).resolve().parent
CAND_ROOT = ROOT / 'runs/candidates/prod_lora_val'
WEIGHT_AUDIT = ROOT / 'runs/production/fusion_weight_audit_val_v1/fusion_weight_audit_val_records.json'
VAL_RECORDS = ROOT / 'runs/metrics/prod_val_all_records.json'
ORDER = [f'{m}/{v}' for m in MODALITIES for v in VIEWS]
SCHEMA = 1


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def atomic(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default))
    os.replace(tmp, path)


def mean_defined(values):
    x = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None


def metric_summary(prompt_rows: list[dict]) -> dict:
    """Prompt and patient-level summaries; failures remain zero for overlap metrics."""
    names = ('dice', 'iou', 'sensitivity', 'precision', 'volume_rel_err', 'hd95', 'nsd')
    by_case = defaultdict(list)
    for row in prompt_rows:
        by_case[row['case_id']].append(row['metrics'])
    patient = {}
    for key in names:
        vals = [mean_defined([m.get(key) for m in rows]) for rows in by_case.values()]
        patient[key] = {'n_total': len(vals), 'n_defined': sum(v is not None for v in vals),
                        'mean': mean_defined(vals), 'median': (float(np.median([v for v in vals if v is not None])) if any(v is not None for v in vals) else None)}
    prompt = {}
    for key in names:
        vals = [r['metrics'].get(key) for r in prompt_rows]
        prompt[key] = {'n_total': len(vals), 'n_defined': sum(v is not None and np.isfinite(v) for v in vals), 'mean': mean_defined(vals)}
    failures = [bool(r['metrics']['failed']) for r in prompt_rows]
    return {'n_prompts': len(prompt_rows), 'n_patients': len(by_case),
            'failure_rate_prompt': float(np.mean(failures)) if failures else None,
            'n_failure_prompt': int(sum(failures)),
            'patient_mean': patient, 'prompt_mean': prompt}


def pick_best(rows: list[dict]) -> dict:
    # Stable order resolves rare exact Dice ties without looking at any later result.
    return sorted(rows, key=lambda r: (-float(r['metrics']['dice']), ORDER.index(r['candidate'])))[0]


def load_auxiliary():
    weights = json.loads(WEIGHT_AUDIT.read_text())
    weight_map = {(r['case_id'], int(r['point_index'])): r for r in weights}
    raw_validation = json.loads(VAL_RECORDS.read_text())
    validation = {(case, int(row['point_bank_index'])): row
                  for case, rows in raw_validation.items() for row in rows}
    return weight_map, validation


def candidate_metrics(cands, point, target, sampling):
    rows = []
    for modality in MODALITIES:
        for view in VIEWS:
            prob = cands[modality][view]
            mask, failed = postprocess(prob, point)
            rows.append({'candidate': f'{modality}/{view}', 'modality': modality, 'view': view,
                         'metrics': full_metrics(mask, target, bool(failed), sampling=sampling)})
    return rows


def selection_diagnostics(candidates, oracle, weight_row, validation_row):
    result = {}
    by_modality = {m: pick_best([r for r in candidates if r['modality'] == m]) for m in MODALITIES}
    result['oracle_flat'] = {'candidate': oracle['candidate'], 'metrics': oracle['metrics']}
    result['oracle_hierarchical'] = {
        'candidate': pick_best(list(by_modality.values()))['candidate'],
        'metrics': pick_best(list(by_modality.values()))['metrics'],
        'best_view_by_modality': {m: {'candidate': r['candidate'], 'metrics': r['metrics']} for m, r in by_modality.items()},
    }
    if result['oracle_flat']['candidate'] != result['oracle_hierarchical']['candidate']:
        raise RuntimeError('hierarchical Oracle must equal flat Oracle under deterministic ties')
    index = {r['candidate']: r for r in candidates}
    for state in ('state4', 'state5'):
        model = weight_row['models'][state]
        effective = np.asarray(model['target_effective12_mean'], dtype=float)
        views = np.asarray(model['target_view12_mean'], dtype=float).reshape(4, 3)
        modalities = np.asarray(model['target_modality4_mean'], dtype=float)
        if effective.shape != (12,) or views.shape != (4, 3) or modalities.shape != (4,):
            raise RuntimeError(f'weight shape mismatch at {state}')
        ci = int(np.argmax(effective)); selected = index[ORDER[ci]]
        view_rows = {}
        for mi, modality in enumerate(MODALITIES):
            vi = int(np.argmax(views[mi])); chosen = index[f'{modality}/{VIEWS[vi]}']; best = by_modality[modality]
            view_rows[modality] = {'selected_candidate': chosen['candidate'], 'oracle_candidate': best['candidate'],
                                   'correct': chosen['candidate'] == best['candidate'],
                                   'regret_dice': float(best['metrics']['dice'] - chosen['metrics']['dice'])}
        mi = int(np.argmax(modalities)); modality_choice = MODALITIES[mi]
        fused = validation_row[state]
        result[state] = {
            'argmax_effective_candidate': selected['candidate'],
            'argmax_effective_weight': float(effective[ci]),
            'argmax_candidate_metrics': selected['metrics'],
            'candidate_selection_correct': selected['candidate'] == oracle['candidate'],
            'candidate_regret_dice': float(oracle['metrics']['dice'] - selected['metrics']['dice']),
            'fusion_output_dice': float(fused['dice']),
            'fusion_output_regret_dice': float(oracle['metrics']['dice'] - float(fused['dice'])),
            'view_selection_by_modality': view_rows,
            'selected_modality': modality_choice,
            'oracle_modality': pick_best(list(by_modality.values()))['modality'],
            'modality_selection_correct': modality_choice == pick_best(list(by_modality.values()))['modality'],
            'modality_regret_dice': float(oracle['metrics']['dice'] - by_modality[modality_choice]['metrics']['dice']),
        }
    return result


def worker(args):
    cases = json.loads(Path(args.cases).read_text())
    out = Path(args.output)
    previous = json.loads(out.read_text()) if out.exists() else None
    if previous and (previous.get('schema_version') != SCHEMA or previous.get('kind') != 'validation_12candidate_diagnostics' or previous.get('part') != args.part):
        raise RuntimeError(f'incompatible resume artifact: {out}')
    records = list(previous.get('records', [])) if previous else []
    done = {(r['case_id'], int(r['point_index'])) for r in records}
    weights, validation = load_auxiliary()
    bank = json.loads((Path(MANIFEST_DIR) / 'points_val.json').read_text())
    for ci, case in enumerate(cases, 1):
        seg_nii = nib.load(str(Path(BRATS_ROOT) / case / f'{case}_seg.nii.gz'))
        seg = seg_nii.get_fdata().astype(np.uint8)
        sampling = tuple(float(v) for v in nib.affines.voxel_sizes(seg_nii.affine))
        for pi in select_boundary_inner_indices(bank[case]):
            key = (case, int(pi))
            if key in done:
                continue
            point = tuple(int(v) for v in bank[case]['points'][pi]['ijk'])
            target = wt_and_component(seg, point)
            if target is None or not target.any():
                raise RuntimeError(f'empty target: {case}, p{pi}')
            cands, _, stored_point = load_candidate_npz(str(CAND_ROOT / case / f'p{pi:02d}.npz'), expected_bank_index=int(pi))
            if tuple(stored_point) != point:
                raise RuntimeError(f'candidate point mismatch: {case}, p{pi}')
            if key not in weights or key not in validation:
                raise RuntimeError(f'missing weight/evaluation row: {case}, p{pi}')
            candidates = candidate_metrics(cands, point, target, sampling)
            oracle = pick_best(candidates)
            diag = selection_diagnostics(candidates, oracle, weights[key], validation[key])
            records.append({'case_id': case, 'point_index': int(pi), 'point_ijk': list(point),
                            'point_type': bank[case]['points'][pi]['type'],
                            'subregion': bank[case]['points'][pi]['subregion'],
                            'candidate_metrics': candidates, 'selection': diag})
            atomic(out, {'schema_version': SCHEMA, 'kind': 'validation_12candidate_diagnostics', 'part': args.part,
                         'n_cases_assigned': len(cases), 'n_records': len(records), 'candidate_root': str(CAND_ROOT),
                         'weight_audit': str(WEIGHT_AUDIT), 'validation_records': str(VAL_RECORDS), 'records': records})
            print(f'[candidate-diagnostics] part={args.part} {ci}/{len(cases)} {case} p{pi}', flush=True)
    print(f'[candidate-diagnostics] part={args.part} DONE records={len(records)}', flush=True)


def summarize_selection(records, state):
    vals = records
    cand_correct = np.asarray([r['selection'][state]['candidate_selection_correct'] for r in vals], dtype=float)
    cand_regret = np.asarray([r['selection'][state]['candidate_regret_dice'] for r in vals], dtype=float)
    out_regret = np.asarray([r['selection'][state]['fusion_output_regret_dice'] for r in vals], dtype=float)
    mod_correct = np.asarray([r['selection'][state]['modality_selection_correct'] for r in vals], dtype=float)
    mod_regret = np.asarray([r['selection'][state]['modality_regret_dice'] for r in vals], dtype=float)
    view = [x for r in vals for x in r['selection'][state]['view_selection_by_modality'].values()]
    view_correct = np.asarray([x['correct'] for x in view], dtype=float); view_regret = np.asarray([x['regret_dice'] for x in view], dtype=float)
    winners = Counter(r['selection'][state]['argmax_effective_candidate'] for r in vals)
    return {'n_prompts': len(vals), 'argmax_candidate_accuracy': float(cand_correct.mean()),
            'argmax_candidate_regret_dice_mean': float(cand_regret.mean()), 'argmax_candidate_regret_dice_median': float(np.median(cand_regret)),
            'fusion_output_regret_dice_mean': float(out_regret.mean()), 'fusion_output_regret_dice_median': float(np.median(out_regret)),
            'modality_accuracy': float(mod_correct.mean()), 'modality_regret_dice_mean': float(mod_regret.mean()),
            'view_accuracy': float(view_correct.mean()), 'view_regret_dice_mean': float(view_regret.mean()),
            'argmax_candidate_frequency': dict(sorted(winners.items()))}


def finalize(args):
    parts = [json.loads(Path(p).read_text()) for p in args.parts]
    records = [r for p in parts for r in p['records']]
    expected = 250
    keys = {(r['case_id'], int(r['point_index'])) for r in records}
    if len(records) != expected or len(keys) != expected:
        raise RuntimeError(f'expected {expected} unique validation prompts, got {len(records)} records / {len(keys)} unique')
    if any(len(r['candidate_metrics']) != 12 for r in records):
        raise RuntimeError('candidate coverage is not 12 per prompt')
    standalone = {}
    for name in ORDER:
        rows = [{'case_id': r['case_id'], 'metrics': next(x['metrics'] for x in r['candidate_metrics'] if x['candidate'] == name)} for r in records]
        standalone[name] = metric_summary(rows)
    oracle_flat = [{'case_id': r['case_id'], 'metrics': r['selection']['oracle_flat']['metrics']} for r in records]
    oracle_hier = [{'case_id': r['case_id'], 'metrics': r['selection']['oracle_hierarchical']['metrics']} for r in records]
    if any(a['metrics']['dice'] != b['metrics']['dice'] for a,b in zip(oracle_flat, oracle_hier)):
        raise RuntimeError('flat and hierarchical Oracle Dice differ')
    per_modality = {}
    for mod in MODALITIES:
        rows = [{'case_id': r['case_id'], 'metrics': r['selection']['oracle_hierarchical']['best_view_by_modality'][mod]['metrics']} for r in records]
        per_modality[mod] = metric_summary(rows)
    oracle_winners = Counter(r['selection']['oracle_flat']['candidate'] for r in records)
    summary = {'schema_version': SCHEMA, 'kind': 'validation_12candidate_diagnostics',
               'protocol': 'post-hoc, validation-only, saved candidates and GT; no SAM or fusion inference',
               'n_prompts': len(records), 'n_patients': len(set(r['case_id'] for r in records)),
               'candidate_order': ORDER, 'standalone_candidates': standalone,
               'oracle_best_of_12': metric_summary(oracle_flat),
               'oracle_hierarchical': {'same_as_flat_by_construction': True, 'metrics': metric_summary(oracle_hier),
                                       'best_view_per_modality': per_modality},
               'oracle_winner_frequency': dict(sorted(oracle_winners.items())),
               'fusion_selection_accuracy_and_regret': {s: summarize_selection(records,s) for s in ('state4','state5')},
               'notes': ['Oracle uses GT only after candidate generation and is diagnostic, not a deployable method.',
                         'Hierarchical Oracle has the same final candidate as flat best-of-12; it decomposes view and modality selection.',
                         'All scores are validation-only and must not alter the locked test method.']}
    out = Path(args.output); atomic(out, summary)
    atomic(out.with_name('candidate_diagnostics_val_records.json'), {'schema_version':SCHEMA, 'kind':'validation_12candidate_diagnostics_records', 'records':records})
    print(json.dumps({'n_prompts':summary['n_prompts'], 'n_patients':summary['n_patients'], 'oracle_dice_patient_mean':summary['oracle_best_of_12']['patient_mean']['dice']['mean']}, indent=2), flush=True)
    print(f'[candidate-diagnostics] FINALIZED {out}', flush=True)


def prepare(args):
    manifest = json.loads((Path(MANIFEST_DIR) / 'manifest_v1.json').read_text())
    cases = list(manifest['split']['val'])
    if len(cases) != 125 or len(set(cases)) != 125:
        raise RuntimeError('validation split must have exactly 125 unique cases')
    d = Path(args.outdir); chunks = d / 'chunks'; chunks.mkdir(parents=True, exist_ok=True)
    for i in range(args.workers):
        atomic(chunks / f'part{i}.json', cases[i::args.workers])
    atomic(d / 'run_contract.json', {'schema_version':SCHEMA, 'kind':'validation_12candidate_diagnostics', 'workers':args.workers,
                                     'n_cases':len(cases), 'n_prompts_expected':250, 'n_candidates_per_prompt':12,
                                     'candidate_root':str(CAND_ROOT), 'weight_audit':str(WEIGHT_AUDIT), 'validation_records':str(VAL_RECORDS),
                                     'read_only_inputs':True, 'no_sam_inference':True, 'no_gpu_required':True})
    print(f'[candidate-diagnostics] PREPARED cases={len(cases)} workers={args.workers}', flush=True)


def selftest(_args):
    # Contract checks that do not read dataset artifacts.
    target=np.zeros((7,7,7),bool);target[2:5,2:5,2:5]=1
    fail=full_metrics(None,target,True); assert fail['dice']==0 and fail['iou']==0 and fail['sensitivity']==0 and fail['hd95'] is None
    a={'candidate':'t1/axial','metrics':{'dice':.5}}; b={'candidate':'flair/axial','metrics':{'dice':.7}}
    assert pick_best([a,b]) is b
    print('CANDIDATE DIAGNOSTICS SELFTEST: PASS')


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('prepare');p.add_argument('--outdir',default=str(RUN));p.add_argument('--workers',type=int,default=4);p.set_defaults(fn=prepare)
    p=sub.add_parser('worker');p.add_argument('--cases',required=True);p.add_argument('--part',required=True);p.add_argument('--output',required=True);p.set_defaults(fn=worker)
    p=sub.add_parser('finalize');p.add_argument('--parts',nargs='+',required=True);p.add_argument('--output',required=True);p.set_defaults(fn=finalize)
    p=sub.add_parser('selftest');p.set_defaults(fn=selftest)
    a=ap.parse_args();a.fn(a)
if __name__=='__main__': main()
