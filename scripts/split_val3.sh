#!/usr/bin/env bash
# تقسیم کار ارزیابی frozen validation میان ۳ GPU (۱/۳ کیس‌ها هر GPU)
set -u
ROOT="${BTS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
SPLIT_JSON="${ROOT}/artifacts/manifest/manifest_v1.json"
OUT="${ROOT}/runs/manifest"
mkdir -p "${OUT}"
python3 - "$SPLIT_JSON" "$OUT" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
val = m["split"]["val"]
n = len(val)
# سه تکه‌ی پیوسته
out = sys.argv[2]
for i, name in enumerate(("a", "b", "c")):
    chunk = val[i*n//3:(i+1)*n//3]
    json.dump(chunk, open(f"{out}/val_chunk_{name}.json", "w"))
    print(name, len(chunk))
EOF
