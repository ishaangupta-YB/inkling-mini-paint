import json,sys,os,torch,numpy as np
sys.path.insert(0,'v2');import agree
S='/tmp/claude-0/s/512282943023/scratchpad/';R='/home/user/inkling-mini-paint/runs_v2/png/'
E=torch.load('runs_v2/check/emb.pt');rows=[]
for n,(v,k) in enumerate((('results_v2/votes.json','votes_key'),('results_v2/votes2.json','votes2_key'),(S+'votes3.json','votes3_key'))):
    V=json.load(open(v))
    for p,q in json.load(open(f'results_v2/{k}.json')).items():
        x=V.get(p);x=x if isinstance(x,str) else (x or {}).get('v')
        if x in('L','R') and not q.get('again'):
            e=[E[R+os.path.basename(q[s]['png'])].numpy() for s in'LR'];rows.append((n,q['request'],e[0]-e[1],1. if x=='L' else -1.))
X=np.array([r[2] for r in rows])*10;y=np.array([r[3] for r in rows]);g=np.array([r[1] for r in rows]);N=np.array([r[0] for r in rows]);print(len(rows))
req=sorted(set(g));rng=np.random.default_rng(0);K=X@X.T
for lam in(10,100,1000):
    acc=[]
    for rep in range(10):
        fold={r:i%10 for i,r in enumerate(rng.permutation(req))};F=np.array([fold[i] for i in g]);p=np.zeros(len(y))
        for k in range(10):
            a=F!=k;p[~a]=K[np.ix_(~a,a)]@np.linalg.solve(K[np.ix_(a,a)]+lam*np.eye(a.sum()),y[a])
        acc.append((p>0)==(y>0))
    m=np.mean(acc,0);print('lam',lam,'agreement, unseen requests',agree.interval(list(zip(g,m.tolist()))),'by round',[round(m[N==n].mean(),3) for n in range(3)])
