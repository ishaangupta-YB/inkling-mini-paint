import sys,json
sys.path.insert(0,'v2')
import paint
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
L=Path(sys.argv[1]);out=Path('runs_v2/check/painted.json');have=json.loads(out.read_text()) if out.exists() else {}
jobs=[(f"{u}|{r['id']}|{r['k']}",r['reply']) for u in(50,75,100,125) for r in map(json.loads,open(L/f'dev-u{u}.jsonl'))]
import asks;ids=set(sorted(r['id'] for r in asks.load('dev'))[1::3][:13]);jobs=[j for j in jobs if j[0] not in have and j[0].split('|')[1] in ids]
p=paint.Painter(Path('runs_v2/png').resolve(),lanes=4)
def one(j):
    g=p.paint(j[1]);return j[0],{'ok':g.ok,'png':str(g.png) if g.ok else None,'infra':g.infra}
with ThreadPoolExecutor(4) as pool:
    for n,(k,v) in enumerate(pool.map(one,jobs),1):
        if not v['infra']: have[k]=v
        if n%20==0: out.write_text(json.dumps(have))
out.write_text(json.dumps(have));p.close();print('painted',len(have),sum(v['ok'] for v in have.values()))
