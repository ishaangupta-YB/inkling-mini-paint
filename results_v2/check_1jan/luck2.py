import json,sys,itertools,statistics as st,torch
E=torch.load('runs_v2/check/emb.pt');sys.path.insert(0,'v2');import asks
ids=sorted(r['id'] for r in asks.load('dev'))[1::3][:13]
P={tuple(k.split('|')):E.get(v['png']) for k,v in json.load(open('runs_v2/check/painted.json')).items() if v['ok'] and k.split('|')[1] in ids}
print('missing',sum(v is None for v in P.values()));W={};B={}
for i in ids:
    for a,b in itertools.combinations(sorted(k for k in P if k[1]==i),2):
        x=1-float(P[a]@P[b]); k=tuple(sorted({int(a[0]),int(b[0])}))
        (W if len(k)==1 else B).setdefault(k,[]).append(x)
print('within',{k[0]:round(st.mean(v),4) for k,v in sorted(W.items())},'all',round(st.mean(x for v in W.values() for x in v),4))
print('between',{k:round(st.mean(v),4) for k,v in sorted(B.items())})
