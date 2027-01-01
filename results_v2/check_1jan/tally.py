import json,sys,itertools,collections
sys.path.insert(0,'v2')
import asks,agree
L=S='/tmp/claude-0/s/512282943023/scratchpad/long/results_v2/long/'
ask={r['id']:r['ask'] for r in asks.load('dev')};ids=sorted(ask)[1::3][:13]
# owner's words, score: 3 best, 2 good, 1 okay, 0 rejected
names='cheese vane wheat musicbox anteater hippo clover turtle giant kingfisher bucket haystack ballerina'.split()
R={'cheese':{75:3,125:2},'vane':{50:3,75:2},'wheat':{50:3,100:2},'musicbox':{50:2,100:2},'anteater':{50:2,100:2},'hippo':{50:2,100:1},'clover':{75:3,50:2,100:2},'turtle':{75:2},
'giant':{50:3,75:2,100:1,125:1},'kingfisher':{100:3,75:2},'bucket':{75:3,125:3,100:2},'haystack':{100:2,125:1},'ballerina':{75:2,125:2}}
for i,n in zip(ids,names): print(n,'=',ask[i][:60])
U=(25,50,75,100,125)
print('named good or okay',{u:sum(R[n].get(u,0)>0 for n in names) for u in U})
print('named good        ',{u:sum(R[n].get(u,0)>1 for n in names) for u in U})
f=collections.Counter()
for n in names:
    m=max(R[n].values());t=[u for u in R[n] if R[n][u]==m]
    for u in t:f[u]+=1/len(t)
print('firsts, ties split',dict(f))
A={(100,50):('milestone-100','u50'),(125,100):('milestone-125','u100')}
for a,b in itertools.combinations((125,100,75,50),2):
    w=[R[n].get(a,0)-R[n].get(b,0) for n in names]
    print(f'owner {a} v {b}: {sum(x>0 for x in w)} better {sum(x<0 for x in w)} worse {sum(x==0 for x in w)} tie')
for (a,b),(file,o) in A.items():
    ans=json.load(open(L+file+'.json'))['answers']
    for j in('ds','kimi'):
        hit=[];
        for i,n in zip(ids,names):
            d=R[n].get(a,0)-R[n].get(b,0);x=[ans.get(f'{o}|{i}|0|{j}|{t}') for t in(0,1)]
            if d and None not in x: hit.append((n,(sum(x)>1)==(d>0)))
        print(a,b,j,sum(h for _,h in hit),'of',len(hit),'misses',[n for n,h in hit if not h])
# how often do the four tries of one request split in the judge's eyes
for m,o in(('milestone-100','u50'),('milestone-125','u100')):
    ans=json.load(open(L+m+'.json'))['answers'];c=collections.Counter()
    for i in ask:
        w=[sum(x)>1 for k in range(4) if None not in (x:=[ans.get(f'{o}|{i}|{k}|ds|{t}') for t in(0,1)])]
        if len(w)==4:c[sum(w)]+=1
    print(m,'wins of 4 tries, DeepSeek, by request',sorted(c.items()))
