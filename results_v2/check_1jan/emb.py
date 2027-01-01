# CLIP-L picture embeddings, saved as they come; resumes
import torch,json,sys,time
from PIL import Image
from transformers import CLIPModel,CLIPImageProcessor
torch.set_num_threads(4)
f='runs_v2/check/emb.pt'
try:E=torch.load(f)
except Exception:E={}
want=[l.strip() for l in open(sys.argv[1])];want=[w for w in want if w not in E]
m=CLIPModel.from_pretrained('openai/clip-vit-large-patch14').eval();p=CLIPImageProcessor.from_pretrained('openai/clip-vit-large-patch14');t=time.time()
with torch.inference_mode():
    for i in range(0,len(want),8):
        b=want[i:i+8];e=m.get_image_features(**p(images=[Image.open(x).convert('RGB') for x in b],return_tensors='pt'));e=getattr(e,'pooler_output',e)
        for x,y in zip(b,torch.nn.functional.normalize(e,dim=-1)):E[x]=y.clone()
        if i%40==0:torch.save(E,f);print(len(E),round(time.time()-t),flush=True)
torch.save(E,f);print('done',len(E))
