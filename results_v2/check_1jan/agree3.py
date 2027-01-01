import json,sys
sys.path.insert(0,'v2');import agree
S='/tmp/claude-0/s/512282943023/scratchpad/'
v=json.load(open(S+'votes3.json'));key=json.load(open('results_v2/votes3_key.json'))
ver={r:json.load(open(f'results_v2/rehearsal/{r}/versus.json')) for r in('lr5e-5','lr1e-4')}
val=lambda x:x if isinstance(x,str) else x.get('v')
v={k:val(x) for k,x in v.items()}
for j in('ds','glm','kimi'):
    rows=[];both=0
    for p,q in key.items():
        s='L' if q['L']['model']!='untrained' else 'R';o='R' if s=='L' else 'L'
        if q[s]['k']!=q[o]['k'] or v[p]=='=':continue
        x=[ver[q['run']].get(f"{q['request']}|{q[s]['k']}|{j}|{t}") for t in(0,1)]
        if None in x:continue
        rows.append((q['request'],float((sum(x)>1)==(v[p]==s))))
    print(j,len(rows),agree.interval(rows))
