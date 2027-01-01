"""EXPLORATORY: what do the owner's round-four choices have in common? Features measured on the pictures and programs; intervals over requests."""
import json,sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
sys.path.insert(0,'v2');import agree
L=sys.argv[1];K=json.load(open('results_v2/votes4_key.json'));V=json.load(open('results_v2/votes4.json'))
T={(u,r['id'],r['k']):r['tokens'] for u in(50,75,100,150) for r in map(json.loads,open(f'{L}/dev-u{u}.jsonl'))}
def f(p):
    im=Image.open('runs_v2/png/'+p).convert('RGB');a=np.asarray(im).astype(float);g=a.mean(-1)
    d=np.abs(a-[247,242,231]).max(-1);h=np.asarray(im.convert('HSV')).astype(float)
    return p,{'painted share':(d>40).mean(),'brightness':g.mean(),'contrast':g.std(),'colour strength':h[...,1].mean(),'fine detail':np.abs(np.diff(g,axis=0)).mean()+np.abs(np.diff(g,axis=1)).mean(),'dark marks':(g<90).mean()}
if __name__=='__main__':
    names=sorted({q[s]['png'] for q in K.values() for s in'LR'})
    with ProcessPoolExecutor(4) as pool:F=dict(pool.map(f,names,chunksize=16))
    for q in K.values():
        for s in'LR':F[q[s]['png']]['program length']=T[q[s]['update'],q['request'],q[s]['k']]
    for n in F[names[0]]:
        rows=[];same=[]
        for p,q in K.items():
            v=V[p]['v']
            if v=='=':continue
            w,l=q[v],q['R' if v=='L' else 'L'];x=F[w['png']][n]-F[l['png']][n]
            rows.append((q['request'],1. if x>0 else .5 if x==0 else 0.))
            if 50 not in(w['update'],l['update']):same.append(rows[-1])
        by={u:round(float(np.mean([F[q[s]['png']][n] for q in K.values() for s in'LR' if q[s]['update']==u])),3) for u in(50,75,100,150)}
        print(f'{n:16} chosen one has more:',agree.interval(rows),'| pairs without update 50:',agree.interval(same),'| mean by update',by)
    # the training judge and the outside one on the same pairs, where the milestones already asked them
    for m,o,n in((100,50,100),(150,100,150)):
        A=json.load(open(f'{L}/milestone-{m}.json'))['answers']
        for j in('ds','kimi'):
            r=[]
            for p,q in K.items():
                if {q['L']['update'],q['R']['update']}=={o,n} and q['L']['k']==q['R']['k'] and V[p]['v']!='=':
                    x=[A.get(f"u{o}|{q['request']}|{q['L']['k']}|{j}|{t}") for t in(0,1)]
                    if None not in x:r.append((sum(x)>1)==(q[V[p]['v']]['update']==n))
            print(j,f'{n} v {o}',sum(r),'of',len(r))
