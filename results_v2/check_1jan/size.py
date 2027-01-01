import json,numpy as np,sys
sys.path.insert(0,'v2');import asks
from PIL import Image
P=json.load(open('runs_v2/check/painted.json'));ids=sorted(r['id'] for r in asks.load('dev'))[1::3][:13]
for n,name in((1,'weather vane'),(6,'clover'),(9,'kingfisher'),(4,'anteater'),(0,'cheese')):
    o=[]
    for u in('50','75','100','125'):
        s=[]
        for k in'0123':
            v=P.get(f'{u}|{ids[n]}|{k}')
            if v and v['ok']:
                a=np.asarray(Image.open(v['png']).convert('RGB')).astype(float);m=np.abs(a-[247,242,231]).max(-1)>40
                s.append(m.mean()*100)
        o.append((u,round(np.mean(s),1),[round(x,1) for x in s]))
    print(name,'% of sheet clearly painted',o)
for u in('50','75','100','125'):
    b=[np.asarray(Image.open(v['png']).convert('L')).mean() for k,v in P.items() if k.startswith(u+'|') and k.split('|')[1] in ids and v['ok']];print(u,len(b),'mean brightness',round(np.mean(b),1))
