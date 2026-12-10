import hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parent; ROOT=D.parents[2]
man=json.load(open(ROOT/'runs/manifest/manifest_v1.json')); test=list(man['split']['test'])
# Performance-independent deterministic selection from the already locked test split.
cases=sorted(test,key=lambda c:hashlib.sha256(f'test10_state_comparison_v1|{c}'.encode()).digest())[:10]
for i in range(3):(D/'chunks'/f'part{i}.json').write_text(json.dumps(cases[i::3],indent=2))
(D/'selection.json').write_text(json.dumps({'kind':'test10_state_comparison_v1','selection_rule':'10 smallest SHA256(test10_state_comparison_v1|case) from locked test split; independent of metrics','n_cases':10,'cases':cases,'states':['state3','state4','state5'],'gt':'WT connected component containing the locked main positive point'},indent=2))
print('TEST10 PREPARE PASS',cases)
