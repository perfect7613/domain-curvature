"""Run from repository root. Reuse the exact pilot optimizer, model and sampling."""
import train, grouped, torch
base_eval=train.evaluate
train.corpus=grouped.grouped

@torch.no_grad()
def extended(m,data,seed,dev):
    metrics=base_eval(m,data,seed,dev)
    rng=torch.Generator(device=dev).manual_seed(seed+3000)
    for task,rows in zip(('lookup','sum_train','sum_test'),data):
        z=rows[torch.randperm(len(rows),device=dev,generator=rng)[:896]]
        h=m.encode(z[:,:8])
        y=z[:,8]
        logits=m.decode(h)
        torch.multinomial(logits.softmax(-1),4,True,generator=rng)  # match pilot Fisher RNG
        pred=logits.argmax(1)
        donor=y.roll(1)
        good=(pred==y)&(pred.roll(1)==donor)&(y!=donor)
        r=metrics[task]
        assert int(good.sum())==r['patch_pairs']
        r['interventions']=[]
        if not good.any(): continue
        logp=logits.log_softmax(-1)
        for pos,loc in [('all',slice(None)),('last',slice(-1,None))]:
            for side,s in [('A',slice(0,h.size(-1)//2)),('B',slice(h.size(-1)//2,None))]:
                for fraction in (.25,.5,.75,1.):
                    u=h.clone()
                    a=h[:,loc,s]
                    u[:,loc,s]=a.roll(1,0) if fraction==1 else torch.lerp(a,a.roll(1,0),fraction)
                    l=m.decode(u).log_softmax(-1)
                    q=l.argmax(1)
                    hit=(q[good]==donor[good]).float().mean().item()
                    if pos=='all' and fraction==1: assert abs(hit-r[side]['patch'])<1e-6
                    def shift(t):
                        return (l-logp).gather(1,t[:,None])[good].mean().item()
                    r['interventions'].append(dict(position=pos,half=side,fraction=fraction,
                        donor_rate=hit,recipient_rate=(q[good]==y[good]).float().mean().item(),
                        donor_logp_change=shift(donor),recipient_logp_change=shift(y)))
    return metrics

if __name__=='__main__':
    import argparse,sys
    quick='--smoke' in sys.argv
    dev='cpu' if quick else 'cuda'
    if quick: torch.set_num_threads(4)
    else: assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
    train.evaluate=extended
    data=train.get_data(dev)
    for seed in ([1] if quick else [1,2,3]):
        for sigma in ([.4] if quick else [0.,.4,.8,1.6]):
            modes=['plain'] if sigma==0 else ['oracle','reverse']
            for mode in modes:
                args=argparse.Namespace(width=128 if quick else 512,steps=30 if quick else 1000,
                    batch=128 if quick else 512,lr=.0007,sigma=sigma,out='smoke' if quick else f'sweep/{sigma:.1f}')
                train.run(args,mode,seed,data,dev)
