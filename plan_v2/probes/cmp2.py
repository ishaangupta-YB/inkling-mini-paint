import json,itertools,random,os
V=[json.loads(l) for l in open('../hf/data/stage3/round01.jsonl')]
def L(*f): 
    o={}
    for x in f: o.update({tuple(map(int,k.split('_'))):v for k,v in json.load(open(x)).items()})
    return o
def clip(f): R=json.load(open(f)); return {(int(k[4:6]),int(k[7:])):v['margin'] for k,v in R.items() if k.startswith('r01_') and v and v.get('margin') is not None}
S={'CLIP-B':clip('../rec_clipB.json'),'CLIP-L':clip('../rec_clipL.json'),'GLM':L('nex_glm-5p3-flash.json','nex_glm-5p3-flash1.json'),'DS':L('nex_deepseek-v4p1-flash-1214.json','nex_deepseek-v4p1-flash-12141.json')}
for w in('ink','glm'):
    f=f'out_{w}/abs.jsonl'
    if os.path.exists(f):
        d={(g,k):r['e'] for g,k,r in map(json.loads,open(f)) if r and r['e'] is not None}
        if len(d)>50: S['free-'+w]=d
def rk(s):
    o={}
    for g in range(80):
        x={k:s[g,k] for k in range(8) if (g,k) in s}
        if len(x)>1:
            m=sum(x.values())/len(x); sd=(sum((v-m)**2 for v in x.values())/len(x))**.5 or 1
            for k,v in x.items(): o[g,k]=(v-m)/sd
    return o
Z={n:rk(s) for n,s in S.items()}
def blend(*ns): ks=set.intersection(*(set(Z[n]) for n in ns)); return {k:sum(Z[n][k] for n in ns)/len(ns) for k in ks}
C=dict(Z)
for ns in (('CLIP-B','CLIP-L'),('GLM','DS'),('GLM','DS','CLIP-L'),('GLM','DS','CLIP-B','CLIP-L')): C['+'.join(ns)]=blend(*ns)
thing={}; [thing.setdefault(V[g]['thing'],[]).append(g) for g in range(80)]
def pp(z,ref):
    out={}
    for g in range(80):
        v=V[g]['meta']['given'];ok=n=0
        for a,b in itertools.combinations(range(8),2):
            if v[a]!=v[b] and all((g,x) in y for x in(a,b) for y in (z,ref)): x=z[g,a]-z[g,b]; n+=1; ok+=.5 if abs(x)<1e-12 else (x>0)==(v[a]>v[b])
        out[g]=(ok,n)
    return out
rng=random.Random(0); A=lambda p,T:sum(p[g][0] for t in T for g in thing[t])/max(1,sum(p[g][1] for t in T for g in thing[t]))
base=Z['CLIP-L']; T=list(thing)
for n,z in C.items():
    p=pp(z,base); q=pp(base,z); T1=[t for t in T if sum(p[g][1] for g in thing[t])]; b=[[rng.choice(T1) for _ in T1] for _ in range(2000)]
    s=sorted(A(p,x) for x in b); d=sorted(A(p,x)-A(q,x) for x in b)
    print(f"{n:26} {A(p,T1):.3f} [{s[50]:.3f},{s[1950]:.3f}]  vs CLIP-L on same pairs {A(p,T1)-A(q,T1):+.3f} [{d[50]:+.3f},{d[1950]:+.3f}]  pairs {sum(p[g][1] for g in p)}")
if os.path.exists('nexpair_glm-5p3-flash.json'):
    D={}; 
    for g,a,b,r in json.load(open('nexpair_glm-5p3-flash.json')): D.setdefault((g,a),[]).append(r)
    pw=rk({k:sum(v)/len(v) for k,v in D.items()}); p=pp(pw,Z['GLM']); q=pp(Z['GLM'],pw); print('GLM round-robin pairwise',round(A(p,T),3),'| GLM one absolute call, same groups',round(A(q,T),3),'pairs',sum(x[1] for x in p.values()))
