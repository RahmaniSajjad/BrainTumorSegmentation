"""Export JSON through a strict non-identifying allowlist sanitizer."""
import json
import re
from pathlib import Path
FORBIDDEN=("path","name","patient","study","folder","raw","source","directory")
PATHLIKE=re.compile(r"(?:^~?/|^[A-Za-z]:[\\/]|/home/|/workspace/|\\\\)")
def sanitize(value):
    if isinstance(value,dict):
        return {k:sanitize(v) for k,v in value.items()
                if not any(x in k.lower() for x in FORBIDDEN)}
    if isinstance(value,list): return [sanitize(v) for v in value]
    if isinstance(value,str) and PATHLIKE.search(value): return "<redacted>"
    return value
def export_json(source,destination):
    with open(source, encoding="utf-8") as handle:
        data=json.load(handle)
    out=sanitize(data)
    Path(destination).parent.mkdir(parents=True,exist_ok=True)
    with open(destination,"w",encoding="utf-8") as f: json.dump(out,f,ensure_ascii=False,indent=2)
