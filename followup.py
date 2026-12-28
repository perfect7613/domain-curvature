"""Paired localization, reassignment and finite-difference curvature experiments."""
import json, math, time
from pathlib import Path
import torch
import torch.nn.functional as F
from stage2 import train, gains, encode, evaluate, rotation
from torch.nn.attention import sdpa_kernel, SDPBackend

out=Path('followup/raw')
dev='cuda'
D=512
def loss(m,h,y):
    return F.cross_entropy(m.decode(h),y)

def localization(m,data,seed,rev):
    # Disjoint calibration/evaluation examples. Fit fact directions only.
    rng=torch.Generator(device=dev).manual_seed(seed+9000)
    def sample(t):
        z=t[torch.randperm(len(t),generator=rng,device=dev)[:768]]
        with torch.no_grad():
            return m.encode(z[:,:8]).float(),z[:,8]
    facts,y=sample(data[0])
    sums,t=sample(data[2])
    h=facts[:256].detach().requires_grad_()
    with sdpa_kernel(SDPBackend.MATH):
        logits=m.decode(h)
        g,=torch.autograd.grad(loss(m,h,y[:256]),h,create_graph=True)
        # direction covariance of Hessian-vector products (not signed eigenvectors)
        hv=[]
        for _ in range(6):
            v=torch.randn(h.shape,device=dev,generator=rng)
            hv.append(torch.autograd.grad((g*v).sum(),h,retain_graph=True)[0])
        fg=[]
        for draw in torch.multinomial(logits.softmax(-1),4,True,generator=rng).T:
            fg.append(torch.autograd.grad(F.cross_entropy(logits,draw),h,retain_graph=True)[0])
    def basis(x):
        a=x.detach().flatten(0,1).double()
        return torch.linalg.eigh(a.T@a).eigenvectors.flip(1).float()
    eye=torch.eye(D,device=dev)
    sl=slice(256,512) if rev else slice(0,256)
    bases=dict(random=rotation(D,seed,dev),assigned=eye[:,sl]@rotation(256,seed,dev),
               gradient=basis(g),fisher=basis(torch.cat(fg)),hvp=basis(torch.cat(hv)),
               pca=basis(h-h.mean(0)))
    # fact label regression, ranked by fitted weight singular vectors
    X=h.detach().mean(1)
    X=X-X.mean(0)
    W=X.T@torch.linalg.solve(X@X.T+0.01*torch.eye(len(X),device=dev),F.one_hot(y[:256],97).float())
    bases['ridge']=torch.linalg.svd(W,full_matrices=False).U
    rec={}
    with torch.no_grad():
        for name,z,target in [('facts',facts,y),('math',sums,t)]:
            center=z[:256].mean(0)
            z,target=z[256:],target[256:]
            def score(a):
                l=m.decode(a)
                return [F.cross_entropy(l,target).item(),(l.argmax(1)==target).float().mean().item()]
            r=rec[name]={'clean':score(z)}
            for key,q in bases.items():
                r[key]={}
                for k in [8,16,32,64,128,256]:
                    if k>q.size(1): continue
                    p=q[:,:k]
                    r[key][k]=score(z-((z-center)@p)@p.T)
    return rec

def penalty(m,x,gen,targets):
    # Paired central differences on a clean subset, one draw per example.
    z=x.view(2,-1,9)[:,:32].reshape(-1,9)
    h=m.encode(z[:,:8]).float()
    v=torch.randn(h.shape,device=dev,generator=gen)*h.detach().square().mean(-1,True).sqrt()
    def ce(a):
        return F.cross_entropy(m.decode(a),z[:,8],reduction='none').view(2,-1).mean(1)
    b=ce(h)
    vals=[]
    for j in range(2):
        u=v.clone()
        u[...,j*256:j*256+256]=0
        vals.append((ce(h+.05*u)+ce(h-.05*u)-2*b)/.05**2)
    # column 0 probes B, column 1 probes A
    return ((torch.stack(vals,1)-targets).square()/(targets.abs()+.1).square()).mean()

def run(data,seed,arm):
    path=out/f'{arm}-{seed}.json'
    if path.exists(): return
    start=time.time()
    torch.manual_seed(seed)
    m=train.Model(D).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=.1,betas=(.9,.95),fused=True)
    g,gn,gp=[torch.Generator(device=dev).manual_seed(seed+i) for i in (400,800,1200)]
    G={s:gains(.8,1.6,s,D,256,0).cuda() for s in ('uniform','oracle','reverse')}
    targets=None
    if arm in ('direct','mixed'):
        base=json.loads((out/f'plain-{seed}.json').read_text())['history']['500']
        c=torch.tensor([max(.1,(r['A']['hessian']+r['B']['hessian'])/2) for r in base.values()],device=dev)
        targets=c[:,None]*torch.tensor([[.5,1.5],[1.5,.5]],device=dev)
    hist={}
    for i in range(1000):
        mode={'direct':'plain','mixed':'oracle','flip':'oracle' if i<500 else 'reverse',
              'back':'reverse' if i<500 else 'oracle'}.get(arm,arm)
        x=torch.cat([a[torch.randint(len(a),(256,),generator=g,device=dev)] for a in data[:2]])
        f=(i+1)/1000
        opt.param_groups[0]['lr']=.0007*min(1,f/.05)*(.1+.9*(1+math.cos(f*math.pi))/2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            L=loss(m,encode(m,x[:,:8],[3],G.get(mode),None,gn),x[:,8])
        if targets is not None and i>=500 and i%4==0:
            L=L+.001*penalty(m,x,gp,targets)
        L.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i+1 in (100,250,500,750,1000):
            hist[i+1]=evaluate(m,data,seed,dev,None,256,probes=8)
            m.train()
    m.eval()
    loc=localization(m,data,seed,mode=='reverse')
    rec=dict(seed=seed,arm=arm,history=hist,localization=loc,targets=None if targets is None else targets.tolist(),
             seconds=time.time()-start,device=torch.cuda.get_device_name(),torch=torch.__version__)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec,allow_nan=False))
    tmp.rename(path)
    print(path,round(rec['seconds'],1),flush=True)

if __name__=='__main__':
    assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
    out.mkdir(exist_ok=True,parents=True)
    data=train.get_data(dev)
    for seed in range(31,36):
        for arm in ('plain','uniform','oracle','reverse','flip','back','direct','mixed'):
            run(data,seed,arm)
