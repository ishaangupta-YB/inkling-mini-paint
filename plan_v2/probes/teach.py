import os,json,re,sys,time,urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor
src=open('/home/user/openverify-ai/paint-rl/prompts.py').read(); sysm=re.search(r'SYSTEM_PROMPT_TEMPLATE = """(.*?)"""',src,re.S).group(1).replace('{size}','512').replace('{half}','256')
asks=json.loads(open('asks.json').read())
def one(j):
    m,x,i=j; d={'model':'accounts/fireworks/models/'+m,'messages':[{'role':'system','content':sysm},{'role':'user','content':asks[i]}],'max_tokens':16000,'temperature':1.0,**x}
    t=time.time()
    try:
        r=urllib.request.Request('https://api.fireworks.ai/inference/v1/chat/completions',data=json.dumps(d).encode(),headers={'Authorization':'Bearer '+os.environ['NEXUS_API_KEY'],'Content-Type':'application/json','User-Agent':'wcfw'})
        with urllib.request.urlopen(r,timeout=165) as a: b=json.load(a)
        return {'model':m,'i':i,'ask':asks[i],'text':b['choices'][0]['message'].get('content') or '','stop':b['choices'][0]['finish_reason'],'tokens':b['usage']['completion_tokens'],'cost':b['usage'].get('cost'),'secs':round(time.time()-t)}
    except urllib.error.HTTPError as e: return {'model':m,'i':i,'err':str(e.code)+e.read()[:200].decode()}
    except Exception as e: return {'model':m,'i':i,'err':repr(e)[:150]}
M=[('kimi-k3p1-pro',{'reasoning_effort':'low'}),('glm-5p4',{'reasoning_effort':'low'}),('qwen4-max',{'reasoning_effort':'low'}),('glm-5p3-flash',{'reasoning_effort':'low'}),('inkling-2-small',{'reasoning_effort':'low'}),('minimax-m4',{'reasoning_effort':'low'})]
with ThreadPoolExecutor(24) as p: R=list(p.map(one,[(m,x,i) for m,x in M for i in range(len(asks))]))
json.dump(R,open('teach.json','w'))
import collections
for m,_ in M:
    r=[x for x in R if x['model']==m]; ok=[x for x in r if 'text' in x]; print(m,'ok',len(ok),'err',[x['err'] for x in r if 'err' in x][:1],'tokens',[x['tokens'] for x in ok],'secs',[x['secs'] for x in ok],'cost',round(sum(x['cost'] or 0 for x in ok),3))
