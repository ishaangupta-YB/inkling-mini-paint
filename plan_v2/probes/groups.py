# Which group size? Uses our own finished RL model's dev tries (40 things x 8, scored by the training-type reward not kept -> use stored reward) and RL logs.
import json,collections,statistics as st,random,math
def load(f):
    d=collections.defaultdict(list)
    for l in open('peek/runs/'+f):
        r=json.loads(l); d[r['thing']].append(r)
    return d
for f in('rl2-100-dev.jsonl','sft3-80-again-dev.jsonl'):
    d=load(f); W=[st.pvariance([r['reward'] for r in v])*len(v)/(len(v)-1) for v in d.values()]; B=st.variance([st.mean(r['reward'] for r in v) for v in d.values()])
    print(f,'within-group variance',round(st.mean(W),4),'between-request variance',round(B,4),'sd within',round(math.sqrt(st.mean(W)),3))
# simulate: how often does the group contain signal, and how good is the group-mean baseline, for a fixed 128 tries an update
rng=random.Random(0); d=load('rl2-100-dev.jsonl'); P=[[r['reward'] for r in v] for v in d.values()]
print('G  groups/128  usable=(G-1)/G  corr(advantage,true advantage)  hit&miss in group  pair comparisons per update')
R=[[r['read'] for r in v] for v in d.values()]
for G in(2,4,5,8,10,16,32):
    num=[];a=[];b=[];mix=0;N=20000
    for _ in range(N):
        p=rng.choice(P); mu=st.mean(p); g=[rng.choice(p) for _ in range(G)]; m=sum(g)/G; a.append(g[0]-m); b.append(g[0]-mu)
        q=st.mean(rng.choice(R)); h=sum(rng.random()<q for _ in range(G)); mix+=0<h<G
    c=sum(x*y for x,y in zip(a,b))/math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
    print(G,128//G,round((G-1)/G,3),round(c,3),round(mix/N,2),(128//G)*G*(G-1)//2)
