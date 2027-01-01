import json,statistics as st,random
L='/tmp/claude-0/s/512282943023/scratchpad/long/results_v2/long/'
for m,o in(('milestone-100','u50'),('milestone-125','u100')):
    a=json.load(open(L+m+'.json'))['answers'];ids=sorted({k.split('|')[1] for k in a});same=n=0;agree=N=0
    for i in ids:
        w=[sum(x)>1 for k in range(4) if None not in(x:=[a.get(f'{o}|{i}|{k}|ds|{t}') for t in(0,1)])]
        for p in range(len(w)):
            for q in range(p):same+=w[p]==w[q];n+=1
        for k in(0,1):
            d=[a.get(f'{o}|{i}|{k}|ds|{t}') for t in(0,1)];c=[a.get(f'{o}|{i}|{k}|kimi|{t}') for t in(0,1)]
            if None not in d+c:agree+=(sum(d)>1)==(sum(c)>1);N+=1
    print(m,'two tries of a subject name the same winner',round(same/n,3),n,'| DeepSeek and Kimi agree on a pair',round(agree/N,3),N)
