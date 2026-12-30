# Nexus judges against the human votes: absolute grade, one call a painting, no thinking, letter probabilities where offered.
import os,json,base64,sys,math,time,itertools,urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor
model=sys.argv[1]; extra=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
V=[json.loads(l) for l in open('../hf/data/stage3/round01.jsonl')]
seen={}; 
G=list(range(int(os.environ.get("G0","0")),len(V),2))  # every second request
jobs=[(g,k) for g in G for k in range(8) if os.path.exists(f'../renders/r01_{g:02d}_{k}.png')]
LET={chr(65+i):1-i/19 for i in range(20)}
cost=0
def one(j):
    global cost
    g,k=j; a=V[g]['prompt'][-1]['content']; a=a if isinstance(a,str) else ' '.join(p.get('text','') for p in a)
    img='data:image/png;base64,'+base64.b64encode(open(f'../renders/r01_{g:02d}_{k}.png','rb').read()).decode()
    t=f'You are an expert reviewer of small watercolor paintings for a picture book. Request: "{a}"\nGrade this painting with one letter from A (outstanding: reads at once as the thing, well built, clean paint, charming) to T (complete failure), letters in between evenly spaced. Reply with the letter only.'
    d={'model':model,'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':img}},{'type':'text','text':t}]}],'max_tokens':extra.pop('_mt',8) if '_mt' in extra else 400,'temperature':0,'logprobs':True,'top_logprobs':5,**{k:v for k,v in extra.items()}}
    for w in(1,4,10,None):
        try:
            r=urllib.request.Request('https://api.fireworks.ai/inference/v1/chat/completions',data=json.dumps(d).encode(),headers={'Authorization':'Bearer '+os.environ['NEXUS_API_KEY'],'Content-Type':'application/json','User-Agent':'wcfw'})
            with urllib.request.urlopen(r,timeout=60) as x: b=json.load(x)
            cost+=b['usage'].get('cost',0); c=b['choices'][0]; txt=(c['message'].get('content') or '').strip()
            import re
            m=re.match(r'\W*([A-Ta-t])\b',txt); L0=m.group(1).upper() if m else None
            toks=(c.get('logprobs') or {}).get('content') or []
            for tk in reversed(toks):
                if L0 and tk['token'].strip().upper()==L0:
                    p={}
                    for u in tk.get('top_logprobs') or [tk]:
                        L=u['token'].strip().upper()
                        if L in LET: p[L]=p.get(L,0)+math.exp(u['logprob'])
                    return sum(LET[l]*v for l,v in p.items())/sum(p.values()) if p else LET[L0]
            return LET.get(L0) if L0 else ('ERR','noletter',txt[:60]+'|'+str(c.get('finish_reason')))
        except urllib.error.HTTPError as e:
            m=e.read()[:200].decode()
            if w is None or e.code<429: return ('ERR',e.code,m)
        except Exception as e:
            if w is None: return ('ERR',repr(e)[:100])
        time.sleep(w)
t=time.time()
with ThreadPoolExecutor(12) as p: R=list(p.map(one,jobs))
err=[r for r in R if isinstance(r,tuple)]; S={j:r for j,r in zip(jobs,R) if isinstance(r,float)}
ok=n=tie=0
for g in G:
    v=V[g]['meta']['given']
    for a,b in itertools.combinations(range(8),2):
        if v[a]!=v[b] and (g,a) in S and (g,b) in S:
            n+=1; x=S[g,a]-S[g,b]; tie+=abs(x)<1e-9; ok+=.5 if abs(x)<1e-9 else (x>0)==(v[a]>v[b])
print(model,json.dumps(extra),'agreement',round(ok/max(n,1),3),'pairs',n,'ties',tie,'scored',len(S),'of',len(jobs),'err',err[:1],'cost $',round(cost,4),round(time.time()-t),'s',flush=True)
json.dump({f'{g}_{k}':r for (g,k),r in S.items()},open('nex_'+model.split('/')[-1]+os.environ.get('G0','')+'.json','w'))
