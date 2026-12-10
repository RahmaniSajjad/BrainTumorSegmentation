from __future__ import annotations
import importlib.util
import json
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'binding', 'runs/production/hotfix_center_failed_v1/bind_stage05_selection.py')
b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
spec2 = importlib.util.spec_from_file_location(
    'fresh', 'runs/production/hotfix_center_failed_v1/guard_stage05_fresh.py')
g = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(g)
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp); metrics = root / 'metrics'; metrics.mkdir()
    assert g.existing_canonical_outputs(metrics) == []
    (metrics / 'prod_val_part0.json').write_text('{}')
    assert [p.name for p in g.existing_canonical_outputs(metrics)] == ['prod_val_part0.json']
    (metrics / 'prod_val_part0.json').unlink()
    expected_val = root / 'bundle' / 'val'; expected_val.mkdir(parents=True)
    for i in range(4):
        p = metrics / f'prod_val_part{i}_provenance.json'
        p.write_text(json.dumps({'candidate_roots': {'stability': str(expected_val)}}))
    provenances = b.verify_validation_provenance(metrics, expected_val)
    assert set(provenances) == {f'part{i}' for i in range(4)}
    config = root / 'fusion_run_config.json'
    copied = root / 'copied_lock.json'; external = root / 'external_lock.json'
    copied.write_text('{}'); external.write_text('{}')
    config.write_text(json.dumps({'source_sha256': 'source', 'use_stability': True,
                                  'args': {'train_stability': str(root/'bundle/train'),
                                           'val_stability': str(expected_val)}}))
    (root/'bundle/train').mkdir(parents=True)
    checked = b.verify_full_training(config, copied, root/'bundle/train', expected_val,
                                     'source', external)
    assert checked['sha256'] == b.sha256_file(config)
print('STAGE05 GUARD / BINDING UNIT TEST: PASS')
