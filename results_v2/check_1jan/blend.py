import json,sys,os,math,torch,numpy as np
sys.path.insert(0,'v2');import agree
S='/tmp/claude-0/s/512282943023/scratchpad/';R='/home/user/inkling-mini-paint/runs_v2/png/'
E=torch.load('runs_v2/check/emb.pt');J=lambda f:json.load(open(f))
d=J('results_v2/pair_judge.json');G=J('results_v2/gate2.json')['sure'];ver={r:J(f'results_v2/rehearsal/{r}/versus.json') for r in('lr5e-5','lr1e-4')}
logit=lambda p:max(-4,min(4,math.log((p+1e-4)/(1-p+1e-4))));rows=[]
for n,(v,k) in enumerate((('results_v2/votes.json','votes_key'),('results_v2/votes2.json','votes2_key'),(S+'votes3.json','votes3_key'))):
    V=J(v)
    for p,q in J(f'results_v2/{k}.json').items():
        x=V.get(p);x=x if isinstance(x,str) else (x or {}).get('v')
        if x not in('L','R') or q.get('again'):continue
        w,l=(x,'R' if x=='L' else 'L');s=None;new=None
        if n==0 and f'{p}|ds|plain|0' in d and f'{p}|ds|plain|1' in d:s=(d[f'{p}|ds|plain|0']+d[f'{p}|ds|plain|1'])/2
        if n==1:s=G.get(p)
        if n==2:
            new=q[w]['model']!='untrained'
            if q['L']['k']==q['R']['k']:
                z=[ver[q['run']].get(f"{q['request']}|{q['L']['k']}|ds|{t}") for t in(0,1)]
                if None not in z:s=sum(z)/2;s=s if new else 1-s
        e=[E[R+os.path.basename(q[c]['png'])].numpy()*10 for c in(w,l)]
        rows.append((n,q['request'],e[0]-e[1],None if s is None else logit(s),new))
X=np.array([r[2] for r in rows]);N=np.array([r[0] for r in rows]);g=np.array([r[1] for r in rows]);has=np.array([r[3] is not None for r in rows]);ds=np.array([r[3] or 0 for r in rows],float)
K=X@X.T;lam=300;req=sorted(set(g));rng=np.random.default_rng(1);sg=rng.choice([-1,1],len(g))
def fit(a,b):return K[np.ix_(b,a)]@np.linalg.solve(K[np.ix_(a,a)]+lam*np.eye(a.sum()),np.ones(a.sum()))
T=np.zeros(len(g))
for rep in range(5):
    f={r:i%10 for i,r in enumerate(rng.permutation(req))};F=np.array([f[i] for i in g])
    for k in range(10):T[F==k]+=fit(F!=k,F==k)/5
iv=lambda s,m:(agree.interval([(a,1. if b>0 else .5 if b==0 else 0.) for a,b in zip(g[m],s[m])]),int(m.sum()))
z=T/T.std()+ds/ds[has].std()
for nm,m in(('all with a DeepSeek answer',has),('rounds 1+2',has&(N<2)),('round 3',has&(N==2))):
    print(nm,'| DeepSeek',*iv(ds,m),'| learned taste',*iv(T,m),'| both, equal',*iv(z,m))
H=np.zeros(len(g));H[N==2]=fit(N<2,N==2);print('learned on rounds 1+2 only, tested on round 3:',*iv(H,N==2))
print('round 3 share for trained among decided',np.mean([r[4] for r in rows if r[0]==2]))
