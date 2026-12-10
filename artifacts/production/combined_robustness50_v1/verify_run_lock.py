#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parent
lock=json.loads((D/'RUN_LOCK.json').read_text())
for name,want in lock['external_files'].items():
 got=hashlib.sha256((D/name).read_bytes()).hexdigest()
 if got!=want:raise SystemExit(f'RUN_LOCK mismatch: {name}')
print('COMBINED-50 RUN LOCK PASS')
