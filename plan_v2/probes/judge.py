# three criteria, absolute, letter probabilities; judges by Nexus. usage: judge.py dir out.json names...
import os,json,base64,sys,math,re,time,urllib.request,urllib.error,glob
from concurrent.futures import ThreadPoolExecutor
asks=json.load(open('asks.json')); d=sys.argv[1]
LET={chr(65+i):1-i/19 for i in range(20)}
CR={'subject':'Is it at once recognisable as the thing that was asked for, built right, with its telling parts in place and in proportion?','paint':'Is it convincing, controlled watercolor: translucent washes, layered glazes, soft and crisp edges where they belong, no mud, no scribble, no flat digital shapes?','appeal':'Would a picture-book art director choose it: composition, focal point, colour harmony, charm, finish?'}
def one(j):
    f,m,c=j; i=int(f.rsplit('__',1)[1][:-4]) if '__' in f else 0
    im='data:image/png;base64,'+base64.b64encode(open(f,'rb').read()).decode()
    t=f'You are a strict expert reviewer of watercolor paintings. Request: "{asks[i]}"\nQuestion: {CR[c]}\nGrade the painting on this question only, with one letter from A (outstanding) to T (complete failure), letters in between evenly spaced; J is mediocre. Reply with the letter only.'
    b={'model':'accounts/fireworks/models/'+m,'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':im}},{'type':'text','text':t}]}],'max_tokens':400,'temperature':0,'logprobs':True,'top_logprobs':5,'reasoning_effort':'none'}
    for w in(1,4,10,None):
        try:
            r=urllib.request.Request('https://api.fireworks.ai/inference/v1/chat/completions',data=json.dumps(b).encode(),headers={'Authorization':'Bearer '+os.environ['NEXUS_API_KEY'],'Content-Type':'application/json','User-Agent':'wcfw'})
            with urllib.request.urlopen(r,timeout=50) as x: a=json.load(x)
            ch=a['choices'][0]; q=re.match(r'\W*([A-Ta-t])\b',ch['message'].get('content') or '')
            if not q: return None
            L=q.group(1).upper()
            for tk in reversed((ch.get('logprobs') or {}).get('content') or []):
                if tk['token'].strip().upper()==L:
                    p={}
                    for u in tk['top_logprobs']:
                        z=u['token'].strip().upper()
                        if z in LET: p[z]=p.get(z,0)+math.exp(u['logprob'])
                    return sum(LET[k]*v for k,v in p.items())/sum(p.values())
            return LET[L]
        except Exception as e:
            if w is None: return None
            time.sleep(w)
fs=sorted(glob.glob(d+'/*.png')); J=[(f,m,c) for f in fs for m in('glm-5p3-flash','deepseek-v4p1-flash-1214') for c in CR]
t=time.time()
with ThreadPoolExecutor(14) as p: R=list(p.map(one,J))
o={}
for (f,m,c),r in zip(J,R): o.setdefault(os.path.basename(f)[:-4],{})[m[:4]+'_'+c]=r
json.dump(o,open(sys.argv[2],'w'))
import collections
g=collections.defaultdict(list)
for n,v in o.items(): g[n.rsplit('__',1)[0]].append(v)
print(len(J),'calls',round(time.time()-t),'s; failed',sum(r is None for r in R))
av=lambda x:round(sum(x)/max(1,len(x)),3)
for n,v in sorted(g.items(),key=lambda z:-av([y for q in z[1] for y in q.values() if y is not None])):
    print(f'{n:26} n={len(v)}',{c:av([q[k] for q in v for k in q if k.endswith(c) and q[k] is not None]) for c in CR},'glm',av([q[k] for q in v for k in q if k[0]=='g' and q[k] is not None]),'ds',av([q[k] for q in v for k in q if k[0]=='d' and q[k] is not None]))
