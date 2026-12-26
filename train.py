"""Paired causal experiment on two synthetic next-token tasks."""
import torch, time, math, json, argparse, os, platform
from torch import nn
import torch.nn.functional as F
from data import corpus

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.out=nn.Linear(d,d,bias=False)
        self.gate=nn.Linear(d,6*d,bias=False)
        self.down=nn.Linear(3*d,d,bias=False)
        self.pre=nn.RMSNorm(d,eps=1e-5)
        self.post=nn.RMSNorm(d,eps=1e-5)
        angle=torch.arange(8)[:,None]*10000**(-torch.arange(0,64,2)/64)
        self.register_buffer('c',angle.cos())
        self.register_buffer('s',angle.sin())
    def rope(self,x):
        a,b=x.chunk(2,-1)
        c,s=self.c.to(x.dtype),self.s.to(x.dtype)
        return torch.cat([a*c-b*s,a*s+b*c],-1)
    def forward(self,h):
        n,t,d=h.shape
        q,k,v=self.qkv(self.pre(h)).view(n,t,3,d//64,64).permute(2,0,3,1,4).unbind()
        z=F.scaled_dot_product_attention(self.rope(q),self.rope(k),v,is_causal=True)
        h=h+self.out(z.transpose(1,2).reshape(n,t,d))
        a,b=self.gate(self.post(h)).chunk(2,-1)
        return h+self.down(F.silu(a)*b)

class Model(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.embed=nn.Embedding(102,d)
        self.front=nn.Sequential(*[Block(d) for _ in range(3)])
        self.back=nn.Sequential(*[Block(d) for _ in range(3)])
        self.head=nn.Sequential(nn.RMSNorm(d,eps=1e-5),nn.Linear(d,97,bias=False))
        self.router=nn.Linear(d,2)
        for p in self.parameters():
            if p.ndim>1: nn.init.normal_(p,std=.02)
    def encode(self,x):
        return self.front(self.embed(x))
    def decode(self,h):
        return self.head(self.back(h)[:,-1]).float()
    def forward(self,x,mode,sigma,noise,random_id):
        h=self.encode(x)
        dom=x[:,0]-97
        aux=h.new_zeros(())
        if mode!='plain':
            if mode=='router':
                logits=self.router(F.rms_norm(h.float(),(h.size(-1),),eps=1e-5)).float()
                aux=F.cross_entropy(logits.flatten(0,1),dom.repeat_interleave(h.size(1)))
                p=logits.softmax(-1)
            else:
                idx=random_id if mode=='shuffle' else (1-dom if mode=='reverse' else dom)
                p=torch.stack((1-idx,idx),-1)[:,None,:].float()
                if mode=='uniform': p=p*0+.5
            # A and B partition the entire stream. p indicates protection.
            scale=(.01+.98*(1-p)).sqrt()
            rms=h.detach().square().mean(-1,keepdim=True).sqrt()
            h=h+sigma*rms*(noise.unflatten(-1,(2,-1))*scale.unsqueeze(-1)).flatten(-2)
        return self.decode(h),aux

def get_data(dev):
    rows=list(corpus())
    return [torch.tensor([r['prompt']+[r['answer']] for r in rows if r['split']==k],device=dev)
            for k in ('lookup','sum_train','sum_test')]

@torch.no_grad()
def evaluate(m,data,seed,dev):
    m.eval()
    rng=torch.Generator(device=dev).manual_seed(seed+3000)
    result={}
    for name,rows in zip(('lookup','sum_train','sum_test'),data):
        z=rows[torch.randperm(len(rows),device=dev,generator=rng)[:min(896,len(rows))]]
        h=m.encode(z[:,:8])
        y=z[:,8]
        logits=m.decode(h)
        pred=logits.argmax(1)
        record={'accuracy':(pred==y).float().mean().item(),'loss':F.cross_entropy(logits,y).item()}
        record['route_A']=m.router(F.rms_norm(h,(h.size(-1),),eps=1e-5)).softmax(-1)[...,0].mean().item()
        with torch.enable_grad():
            u=h.detach().requires_grad_(True)
            v=m.decode(u)
            # MC Fisher trace, averaged over four score samples per prompt
            samples=torch.multinomial(v.softmax(-1),4,True,generator=rng)
            fisher=sum(torch.autograd.grad(F.cross_entropy(v,t,reduction='sum'),u,retain_graph=True)[0].square()
                       for t in samples.T)/4
        d=h.size(-1)
        center=h.mean(0,keepdim=True)
        mask=(pred==y)&(pred.roll(1)==y.roll(1))&(y!=y.roll(1))
        record['patch_pairs']=int(mask.sum())
        delta=h.roll(1,0)-h
        for side,s in [('A',slice(0,d//2)),('B',slice(d//2,d))]:
            x=h.clone()
            x[:,:,s]=center[:,:,s]
            a=m.decode(x)
            x[:,:,s]=h.roll(1,0)[:,:,s]
            patched=m.decode(x).argmax(1)
            record[side]=dict(ablated=(a.argmax(1)==y).float().mean().item(),
                ablated_loss=F.cross_entropy(a,y).item(),
                patch=float((patched[mask]==y.roll(1)[mask]).float().mean()) if mask.any() else None,
                variance=float(h[:,:,s].var(0).mean()),fisher=float(fisher[:,:,s].sum()/len(y)))
        result[name]=record
    return result

def run(args,mode,seed,data,dev):
    torch.manual_seed(seed)
    m=Model(args.width).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=args.lr,weight_decay=.1,betas=(.9,.95),fused=dev=='cuda')
    g=torch.Generator(device=dev).manual_seed(seed+400)
    # identical sampling order and Gaussian draws across all arms
    start=time.monotonic()
    curve=[]
    for step in range(args.steps):
        batch=torch.cat([a[torch.randint(len(a),(args.batch//2,),generator=g,device=dev)] for a in data[:2]])
        noise=torch.randn(args.batch,8,args.width,device=dev,generator=g)
        random_id=torch.randint(2,(args.batch,),generator=g,device=dev)
        frac=(step+1)/args.steps
        opt.param_groups[0]['lr']=args.lr*min(1,frac/.05)*(.1+.9*(1+math.cos(frac*math.pi))/2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev,dtype=torch.bfloat16,enabled=dev=='cuda'):
            out,aux=m(batch[:,:8],mode,args.sigma,noise,random_id)
            loss=F.cross_entropy(out,batch[:,8])+.05*aux
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        if step==0 or (step+1)%100==0 or step+1==args.steps:
            acc=(out.argmax(1)==batch[:,8]).float().view(2,-1).mean(1)
            curve.append([step+1,loss.item(),*acc.tolist(),aux.item()])
            if not math.isfinite(loss.item()): raise ArithmeticError('divergence')
    res=evaluate(m,data,seed,dev)
    rec=dict(mode=mode,seed=seed,config=vars(args),params=sum(p.numel() for p in m.parameters()),
             gpu=torch.cuda.get_device_name() if dev=='cuda' else 'cpu',torch=torch.__version__,
             cuda=torch.version.cuda,python=platform.python_version(),curve=curve,metrics=res,seconds=time.monotonic()-start)
    os.makedirs(args.out,exist_ok=True)
    path=f'{args.out}/{mode}_{seed}.json'
    with open(path+'.tmp','w') as f: json.dump(rec,f,allow_nan=False)
    os.replace(path+'.tmp',path)
    print(mode,seed,round(rec['seconds'],1),[[round(t,3) for t in (r['accuracy'],r['A']['ablated'],r['B']['ablated'])] for r in res.values()],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for flag,default in dict(width=512,batch=512,steps=1000,lr=.0007,sigma=.8,out='results').items():
        p.add_argument('--'+flag,type=type(default),default=default)
    p.add_argument('--seeds',type=int,nargs='+',default=[1,2,3])
    p.add_argument('--modes',nargs='+',choices='plain uniform shuffle oracle reverse router'.split(),
                   default='plain uniform shuffle oracle reverse router'.split())
    args=p.parse_args()
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda': assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
    else: torch.set_num_threads(4)
    data=get_data(dev)
    for seed in args.seeds:
        for mode in args.modes: run(args,mode,seed,data,dev)
