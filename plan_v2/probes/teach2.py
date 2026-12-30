import os,json,re,sys,time,urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor
src=open('/home/user/openverify-ai/paint-rl/prompts.py').read(); sysm=re.search(r'SYSTEM_PROMPT_TEMPLATE = """(.*?)"""',src,re.S).group(1).replace('{size}','512').replace('{half}','256')
asks=json.loads(open('old/asks.json').read())
def one(j):
    m,x,i=j; d={'model':'accounts/fireworks/models/'+m,'messages':[{'role':'system','content':sysm},{'role':'user','content':asks[i]}],'max_tokens':16000,'temperature':1.0,**x}
    t=time.time()
    try:
        r=urllib.request.Request('https://api.fireworks.ai/inference/v1/chat/completions',data=json.dumps(d).encode(),headers={'Authorization':'Bearer '+os.environ['NEXUS_API_KEY'],'Content-Type':'application/json','User-Agent':'wcfw'})
        with urllib.request.urlopen(r,timeout=400) as a: b=json.load(a)
        return {'model':m,'i':i,'ask':asks[i],'text':b['choices'][0]['message'].get('content') or '','stop':b['choices'][0]['finish_reason'],'tokens':b['usage']['completion_tokens'],'cost':b['usage'].get('cost'),'secs':round(time.time()-t)}
    except urllib.error.HTTPError as e: return {'model':m,'i':i,'err':str(e.code)+e.read()[:200].decode()}
    except Exception as e: return {'model':m,'i':i,'err':repr(e)[:150]}
J=[('inkling-2-small',{'reasoning_effort':'none'},i) for i in range(len(asks))]
with ThreadPoolExecutor(20) as p: R=list(p.map(one,J))
o=[];c={}
for r in R: k=c.get(r['i'],0); c[r['i']]=k+1; o.append({'name':f"new{k}__{r['i']}",'text':r.get('text','')})
json.dump(o,open('new/in.json','w')); ok=[r for r in R if 'text' in r]; print(len(ok),'ok',[r.get('err') for r in R if 'err' in r][:2],'tokens',sorted(r['tokens'] for r in ok)[::6],'cost',round(sum(r['cost'] or 0 for r in ok),3))
