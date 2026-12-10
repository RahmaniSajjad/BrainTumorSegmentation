#!/usr/bin/env python3
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
m=json.loads((ROOT/'runs/manifest/manifest_v1.json').read_text());cases=list(m['multiprompt_test'])
if len(cases)!=50 or len(set(cases))!=50:raise SystemExit('expected locked 50-case multiprompt_test')
out=Path(__file__).resolve().parent/'chunks';out.mkdir(exist_ok=True)
for i in range(4):(out/f'part{i}.json').write_text(json.dumps(cases[i::4],indent=1))
(out/'subset.json').write_text(json.dumps(cases,indent=1))
print('COMBINED-50 CHUNKS PASS', [len(cases[i::4]) for i in range(4)])
