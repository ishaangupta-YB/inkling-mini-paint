import sys,os,json,asyncio,time,base64,collections,itertools,signal
sys.path.insert(0,'/home/user/inkling-mini-paint/replicate')
which=sys.argv[1]
from fireworks.training.sdk import FiretitanServiceClient, FreeTierError, types
from fireworks.training import sdk
from training.utils import load_tokenizer, build_renderer
from training.utils.rl.rollout.renderer import build_multimodal_completions_prompt_token_ids as project
from training.renderer import get_text_content
MODEL,TOK,THINK,PLAIN={'ink':('accounts/fireworks/models/inkling-2-small','thinkingmachines/Inkling-2-Small','inkling2','inkling2_disable_thinking'),
 'glm':('accounts/fireworks/models/glm-5p3-flash','zai-org/GLM-5.3-Flash','glm53_flash','glm53_flash')}[which]
OUT=f'out_{which}'; os.makedirs(OUT,exist_ok=True)
tok=load_tokenizer(TOK); plain=build_renderer(tok,TOK,PLAIN); think=build_renderer(tok,TOK,THINK)
def head():
    if which=='ink': return [tok.convert_tokens_to_ids(x) for x in('<|message_model|>','<|content_text|>')]
    return tok.encode('</think>',add_special_tokens=False)
HEAD=head()
def ids(mi): return [t for c in mi.chunks for t in c.tokens]
def stop(r): return r.get_stop_sequences()
if len(sys.argv)>2 and sys.argv[2]=='dry':
    m=plain.build_generation_prompt([{'role':'user','content':'hi'}]); print(repr(tok.decode(ids(m)))); print(HEAD, stop(plain)); print([tok.encode(x,add_special_tokens=False) for x in ('Grade: A','Grade: B',' A','A')]); sys.exit()
signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
svc=FiretitanServiceClient(api_key=os.environ['FIREWORKS_API_KEY'],base_url='https://api.fireworks.ai/training/v1/serverless')
T0=time.time()
try:
    c=svc.create_lora_training_client(base_model=MODEL,rank=32,alpha=32,training_tier='free'); print('open',svc.training_session_name,round(time.time()-T0),'s',flush=True)
    path=c.save_weights_for_sampler('probe').result().path; S=svc.create_sampling_client(model_path=path,tokenizer=tok); print('sampler',round(time.time()-T0),'s',flush=True)
    LET={chr(65+i):1-i/19 for i in range(20)}
    def url(p): return 'data:image/png;base64,'+base64.b64encode(open(p,'rb').read()).decode()
    async def grade(text,pics,tail,sem,n=16):
        msg=[{'role':'user','content':[*({'type':'image','image':url(p)} for p in pics),{'type':'text','text':text}]}]
        mi=plain.build_generation_prompt(msg); pid,imgs=project(msg,mi,tok,renderer=plain)
        pid=list(pid)+HEAD+tok.encode(tail,add_special_tokens=False)
        async with sem:
            for k in range(6):
                try:
                    r=await S.sample_async(types.ModelInput.from_ints(pid),num_samples=n,sampling_params=types.SamplingParams(max_tokens=1,temperature=1.0),images=imgs); break
                except Exception as e:
                    if k==0: print('retry',repr(e)[:200],flush=True)
                    await asyncio.sleep(3*2**k)
            else: return None
        d={}
        for s in r.sequences: d[tok.decode(list(s.tokens))]=float(list(s.logprobs)[0])
        import math
        p={k.strip().upper():0 for k in d}; bad=0
        for k,v in d.items():
            L=k.strip().upper()
            if L in LET: p[L]+=math.exp(v)
            else: bad+=math.exp(v)
        m=sum(p.get(L,0) for L in LET)
        return {'e':sum(p.get(L,0)*LET[L] for L in LET)/m if m else None,'mass':m,'bad':bad,'d':{k:round(v,3) for k,v in p.items()}}
    async def main():
        V=[json.loads(l) for l in open('../hf/data/stage3/round01.jsonl')]
        pic=lambda g,k:f'../renders/r01_{g:02d}_{k}.png'
        sem=asyncio.Semaphore(32)
        R=json.load(open(OUT+'/req.json')) if os.path.exists(OUT+'/req.json') else None
        ask=[r['prompt'][-1]['content'] if isinstance(r.get('prompt'),list) else str(r['meta'].get('ask') or r['meta'].get('request') or r['meta']) for r in V]
        ask=[a if isinstance(a,str) else ' '.join(p.get('text','') for p in a) for a in ask]
        print('ask0',ask[0][-200:],flush=True)
        abs_t=lambda a:f'You are an expert reviewer of small watercolor paintings for a picture book. Request: "{a}"\nGrade this painting with one letter from A (outstanding: reads at once as the thing, well built, clean paint, charming) to T (complete failure), letters in between evenly spaced. Reply with the letter only.'
        pair_t=lambda a:f'You are an expert reviewer of small watercolor paintings for a picture book. Request: "{a}"\nThe first image is painting 1, the second is painting 2. Grade painting 1 by comparing it with painting 2: A = clearly the better painting (reads at once as the thing, well built, clean paint, charming), T = clearly the worse, letters in between evenly spaced. Reply with the letter only.'
        sys.path.insert(0,'.'); import re
        src=open('/home/user/openverify-ai/paint-rl/prompts.py').read(); sysm=re.search(r'SYSTEM_PROMPT_TEMPLATE = """(.*?)"""',src,re.S).group(1).replace('{size}','512').replace('{half}','256')
        asks=['Paint a crimson tulip in wet-on-wet watercolor wash.','Paint a teal watering can in watercolor with soft ink outlines.','Paint a golden pear in layered watercolor glazes.','Paint a red fox sitting in autumn leaves, loose watercolor.','Paint a lighthouse on a cliff at dusk in watercolor.','Paint a green crocodile seen from the side in watercolor.','Paint a cottage with a garden path in soft watercolor.','Paint a pelican standing on a wooden post in watercolor.']
        async def sketch(i,a,mode):
            msg=[{'role':'system','content':sysm},{'role':'user','content':a}]; r=think if mode=='think' else plain
            pid=ids(r.build_generation_prompt(msg))+([] if mode=='think' else HEAD); t=time.time()
            try: q=await S.sample_async(types.ModelInput.from_ints(pid),num_samples=4,sampling_params=types.SamplingParams(max_tokens=8192,temperature=1.0,stop=stop(r)))
            except Exception as e: print('sketch',repr(e)[:200]); return []
            return [{'ask':a,'i':i,'k':k,'mode':mode,'tokens':len(s.tokens),'stop':str(s.stop_reason),'secs':round(time.time()-t),'text':tok.decode(list(s.tokens))} for k,s in enumerate(q.sequences)]
        t=time.time(); res=await asyncio.gather(*(sketch(i,a,m) for i,a in enumerate(asks) for m in('think','plain'))); json.dump([y for x in res for y in x],open(OUT+'/sketch.json','w')); print('sketches',round(time.time()-t),'s',flush=True)
        N=int(os.environ.get('CONC','8')); sem=asyncio.Semaphore(N)
        async def run(name,items,fn,limit):
            t=time.time(); f=open(f'{OUT}/{name}.jsonl','w'); done=0
            async def go(it):
                nonlocal done
                r=await fn(it)
                f.write(json.dumps([*it,r])+'\n'); f.flush(); done+=1
            tasks=[asyncio.create_task(go(i)) for i in items]
            await asyncio.wait(tasks,timeout=limit)
            for x in tasks: x.cancel()
            print(name,'done',done,'of',len(items),'in',round(time.time()-t),'s =',round(done/(time.time()-t),2),'calls/s at concurrency',N,flush=True)
        jobs=[(g,k) for g in range(0,80,2) for k in range(8) if os.path.exists(pic(g,k))]
        await run('abs',jobs,lambda j:grade(abs_t(ask[j[0]]),[pic(*j)],'Grade:',sem),420)
        have=set(jobs); P=[(g,a,b) for g in range(0,80,8) for a,b in itertools.permutations(range(8),2) if (g,a) in have and (g,b) in have and V[g]['meta']['given'][a]!=V[g]['meta']['given'][b]]
        await run('pair',P,lambda j:grade(pair_t(ask[j[0]]),[pic(j[0],j[1]),pic(j[0],j[2])],'Grade:',sem,8),420)
    asyncio.run(main())
except FreeTierError as e: print('FREE TIER REFUSED',e)
finally:
    for f in (svc.delete_training_session,svc.close):
        try: f()
        except Exception as e: print('cleanup',repr(e)[:150])
    print('closed',round(time.time()-T0),'s',flush=True)
