"""LoRA training on a Mac GPU, learning only the label.
Usage: python train.py <work folder> <starting model folder>
Rows labeled 3 only teach "not Hate", because Normal or Offensive isn't known.
"""
import sys,json,random,time,math,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import LoraConfig,get_peft_model
S,base=sys.argv[1:3]; torch.mps.set_per_process_memory_fraction(0.6); random.seed(0); torch.manual_seed(0); dev='mps'
P=lambda t:f"Classify this post as Hate, Normal or Offensive.\nPost: {t}\nLabel:"
L=lambda n:[json.loads(l) for l in open(f'{S}/{n}.jsonl')]
tok=AutoTokenizer.from_pretrained(base)
b=tok(P('x'))['input_ids']; lab=[]
for w in('Hate','Normal','Offensive'):
    f=tok(P('x')+' '+w)['input_ids']; assert f[:len(b)]==b; lab.append(f[len(b)])
assert len(set(lab))==3
def enc(t):
    i=tok(P(t))['input_ids']
    while len(i)>160: t=t[:int(len(t)*.85)]; i=tok(P(t))['input_ids']
    return i
tr=[(enc(r['clean']),int(r['y'])) for r in L('train')]
ev={n:[(enc(r['clean']),int(r['y'])) for r in random.sample(L(n),400)] for n in('hx_val','dy_dev')}
m=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16).to(dev)
m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=["q_proj","k_proj","v_proj","o_proj"],task_type="CAUSAL_LM"),autocast_adapter_dtype=False)
B=16
def fwd(rows):
    k=max(len(i) for i,_ in rows); n=next(z for z in (48,64,96,160) if z>=k)
    x=torch.tensor([[2]*(n-len(i))+i for i,_ in rows],device=dev); a=torch.tensor([[0]*(n-len(i))+[1]*len(i) for i,_ in rows],device=dev)
    h=m.base_model.model.model(input_ids=x,attention_mask=a,use_cache=False).last_hidden_state[:,-1].float()
    return torch.log_softmax(h@m.base_model.model.lm_head.weight[lab].float().T,-1)
def lossf(lp,y):
    y=torch.tensor(y,device=dev); nh=torch.logsumexp(lp[:,1:],-1)
    return -torch.where(y==3,nh,lp.gather(1,y.clamp(max=2)[:,None])[:,0]).mean()
def evaluate():
    m.eval(); o={}
    with torch.no_grad():
        for n,R in ev.items():
            R=sorted(R,key=lambda r:len(r[0])); p=[]
            for i in range(0,len(R),8): p+=fwd(R[i:i+8]).argmax(-1).tolist()
            o[n]=round(sum((a==y) if n=='hx_val' else ((a==0)==(y==0)) for a,(_,y) in zip(p,R))/len(R),3)
    m.train(); return o
random.shuffle(tr); bs=[]
for i in range(0,len(tr),B*50):
    c=sorted(tr[i:i+B*50],key=lambda r:len(r[0])); q=[c[j:j+B] for j in range(0,len(c),B)]; random.shuffle(q); bs+=q
N=len(bs); ps=[p for p in m.parameters() if p.requires_grad]
for p in ps: p.data=p.data.to(torch.bfloat16)
master=[torch.nn.Parameter(p.detach().float().clone()) for p in ps]
opt=torch.optim.AdamW(master,lr=2e-4,weight_decay=.01); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/100)*(.05+.95*.5*(1+math.cos(math.pi*s/N))))
print('steps',N,'start',evaluate(),flush=True); m.train(); t=time.time(); run=0.
for s,rows in enumerate(bs,1):
    k=max(len(i) for i,_ in rows); mb=16 if k<=64 else 8 if k<=96 else 4
    for j in range(0,len(rows),mb):
        q=rows[j:j+mb]; l=lossf(fwd(q),[y for _,y in q])*len(q)/len(rows); l.backward(); run+=l.detach()
    for p,w in zip(ps,master): w.grad=p.grad.float(); p.grad=None
    torch.nn.utils.clip_grad_norm_(master,1.); opt.step(); sch.step()
    with torch.no_grad():
        for p,w in zip(ps,master): p.copy_(w)
    if s%10==0: torch.mps.empty_cache()
    if s in(10,30,60): print(s,'sec',round(time.time()-t),'GB',round(torch.mps.driver_allocated_memory()/1e9,1),flush=True)
    if s%100==0:
        v=run.item()/100; run=0.; assert math.isfinite(v)
        print(s,f'loss {v:.3f} min {(time.time()-t)/60:.1f} eta {(time.time()-t)/60*(N/s-1):.1f}',evaluate() if s%500==0 else '',flush=True)
    if s%1000==0: m.save_pretrained(S+'/adapter')
m.save_pretrained(S+'/adapter'); print('final',evaluate(),flush=True); print('DONE')
