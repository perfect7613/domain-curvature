"""H2/H3 only: 16 strengths, two assignments each, and an isotropic control."""
import json, math, time, argparse, itertools
from pathlib import Path
import torch
import torch.nn.functional as F
import train, grouped
train.corpus=grouped.grouped

def allocation(facts,maths,mode):
    lo,hi=.1,.99**.5
    if mode=='uniform': lo=hi=.5**.5
    scales=torch.tensor([[facts*lo,facts*hi],[maths*hi,maths*lo]],dtype=torch.float)
    if mode=='reverse': scales=scales.flip(1)
    assert torch.allclose(scales.square().sum(1),torch.tensor([facts**2,maths**2]))
    return scales

def arms():
    first=[(.8,1.6),(.8,.8),(1.6,1.6),(1.6,.8)]
    for f,a in first+[p for p in itertools.product([.4,.8,1.2,1.6],repeat=2) if p not in first]:
        for mode in (['oracle','reverse','uniform'] if (f,a)==first[0] else ['oracle','reverse']):
            yield f,a,mode

def main(smoke):
    dev='cpu' if smoke else 'cuda'
    if smoke: torch.set_num_threads(4)
    else: assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
    d,b,n=(64,32,4) if smoke else (512,512,1000)
    data=train.get_data(dev)
    out=Path('check' if smoke else 'factorial/raw')
    out.mkdir(parents=True,exist_ok=True)
    m=train.Model(d).to(dev)
    lr=torch.tensor(.0007,device=dev)
    opt=torch.optim.AdamW(m.parameters(),lr=lr if not smoke else .0007,betas=(.9,.95),weight_decay=.1,
                          fused=not smoke,capturable=not smoke)
    scales=torch.ones(2,2,device=dev)
    batch=torch.empty(b,9,dtype=torch.long,device=dev)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev,dtype=torch.bfloat16,enabled=not smoke,cache_enabled=False):
            h=m.encode(batch[:,:8])
            rms=h.detach().square().mean(-1,keepdim=True).sqrt()
            gains=scales[batch[:,0]-97][:,None,:,None]
            z=torch.randn(b,8,2,d//2,device=dev)
            logits=m.decode(h+rms*(z*gains).flatten(-2))
            loss=F.cross_entropy(logits,batch[:,8])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        acc=(logits.argmax(1)==batch[:,8]).float().view(2,-1).mean(1)
        return torch.cat((loss.detach().view(1),acc))
    def schedule(seed):
        g=torch.Generator(device=dev).manual_seed(seed+400)
        batches=torch.cat([a[torch.randint(len(a),(n,b//2),generator=g,device=dev)] for a in data[:2]],1)
        rates=torch.tensor([.0007*min(1,t/n/.05)*(.1+.9*(1+math.cos(t/n*math.pi))/2) for t in range(1,n+1)],device=dev)
        return batches,rates
    batch.copy_(schedule(0)[0][0])
    if not smoke:
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4): step()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            stats=step()
    seeds=[4] if smoke else [4,5,6]
    initial={}
    for seed in seeds:
        torch.manual_seed(seed)
        initial[seed]=train.Model(d).to(dev).state_dict(),schedule(seed)
    for f,a,mode in (list(arms())[:3] if smoke else arms()):
        for seed in seeds:
            dest=out/f'{f:.1f}_{a:.1f}_{mode}_{seed}.json'
            if dest.exists(): continue
            start=time.monotonic()
            weights,(batches,rates)=initial[seed]
            m.train()
            m.load_state_dict(weights)
            for state in opt.state.values():
                for v in state.values(): v.zero_()
            scales.copy_(allocation(f,a,mode))
            torch.manual_seed(seed+800)
            curve=[]
            for i in range(n):
                batch.copy_(batches[i])
                if smoke:
                    opt.param_groups[0]['lr']=rates[i].item()
                    stats=step()
                else:
                    lr.copy_(rates[i])
                    graph.replay()
                if i==0 or (i+1)%100==0 or i+1==n:
                    curve.append([i+1,*stats.tolist()])
                    assert math.isfinite(curve[-1][1])
            metrics=train.evaluate(m,data,seed,dev)
            run=dict(facts=f,math=a,mode=mode,seed=seed,steps=n,params=sum(p.numel() for p in m.parameters()),
                device='cpu' if smoke else torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                scales=scales.tolist(),curve=curve,metrics=metrics,seconds=time.monotonic()-start)
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(run,allow_nan=False))
            tmp.replace(dest)
            print(dest.name,round(run['seconds'],2),curve[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args().smoke)
