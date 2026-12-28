"""SmolLM2 paired pilot, constant isotropic scale in a rotated basis."""
from smollm import (torch, F, json, random, time, math, Path, AutoTokenizer,
    AutoModelForCausalLM, MODEL,LAYER,corpus,general_text,batchify,gains,lm_loss,exact,probe)
from stage2 import rotation

class Rotated:
    mode=None
    def __init__(self,q):
        self.q=q
    def __call__(self,module,inputs,out):
        h=out[0] if isinstance(out,tuple) else out
        if self.mode=='noise':
            z=torch.randn(h.shape,device=h.device,generator=self.gen)
            h=h+(z*self.scale[:,None,:])@self.q.T
        elif self.mode=='capture':
            self.captured=h[:,-1]@self.q
        elif self.mode=='set':
            h=h.clone()
            h[:,-1]=self.value@self.q.T
        else:
            return out
        return (h,)+out[1:] if isinstance(out,tuple) else h

def run(seed=1,steps=3000):
    assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
    torch.manual_seed(seed)
    d=corpus()
    tok=AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token=tok.eos_token
    tok.padding_side='left'
    general,replay=general_text(),general_text('train',20000)
    assert general and replay
    m=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.float32,attn_implementation='sdpa').cuda()
    m.config.use_cache=False
    initial={k:v.detach().clone() for k,v in m.state_dict().items()}
    layer=m.model.layers[LAYER-1]
    acts=[]
    def grab(_,inp,o):
        acts.append((o[0] if isinstance(o,tuple) else o).detach()[mask.bool()])
    handle=layer.register_forward_hook(grab)
    with torch.no_grad():
        for texts in (d['bio_train'][:256],d['sum_train'][:256]):
            ids,mask,pos=batchify(tok,texts,'cuda')
            m(input_ids=ids,attention_mask=mask,position_ids=pos)
    handle.remove()
    spread=torch.cat(acts).std(0)
    s=spread.median().item()
    hook=Rotated(rotation(576,seed,'cuda'))
    layer.register_forward_hook(hook)
    idx=torch.tensor([0]*24+[1]*24+[2]*16,device='cuda')
    out=Path('followup/raw')
    out.mkdir(exist_ok=True,parents=True)
    # Compare clean and perturbed next-token distributions before training.
    hook.gen=torch.Generator(device='cuda').manual_seed(seed+1000)
    def scales(mode,f):
        return torch.cat([gains(f,f*4/3,mode,576).cuda()*s,torch.zeros(1,576,device='cuda')])[idx]
    screen={}
    with torch.no_grad():
        ids,mask,pos=batchify(tok,d['bio_train'][:24]+d['sum_train'][:24]+replay[:16],'cuda')
        def lp():
            return m(input_ids=ids,attention_mask=mask,position_ids=pos).logits[:48,-1].log_softmax(-1)
        ref=lp()
        for f in [.01,.025,.05,.1]:
            for mode in ['oracle','reverse','uniform']:
                hook.mode='noise'
                hook.scale=scales(mode,f)
                screen[f'{mode}-{f}']=torch.stack([F.kl_div(lp(),ref,log_target=True,reduction='none').sum(-1).view(2,24).mean(1) for _ in range(4)]).mean(0).tolist()
        hook.mode=None
    f=max([a for a in [.01,.025,.05,.1] if max(max(screen[f'{mode}-{a}']) for mode in ('oracle','reverse','uniform'))<.01] or [0])
    print('screen',s,screen,f,flush=True)
    (out/f'screen-{seed}.json').write_text(json.dumps(dict(scale=s,kl=screen,chosen=f)))
    if not f:return
    for mode in ('plain','oracle','reverse','uniform'):
        path=out/f'smol-{mode}-{seed}.json'
        if path.exists():continue
        start=time.time()
        m.load_state_dict(initial)
        m.train()
        hook.gen=torch.Generator(device='cuda').manual_seed(seed+800)
        hook.scale=scales(mode,f)
        hook.mode='noise' if mode!='plain' else None
        opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=0.,betas=(.9,.95))
        r=random.Random(seed+400)
        curve=[]
        for i in range(steps):
            texts=r.sample(d['bio_train'],24)+r.sample(d['sum_train'],24)+r.sample(replay,16)
            frac=(i+1)/steps
            opt.param_groups[0]['lr']=5e-5*min(1,frac/.05)*(.1+.9*(1+math.cos(frac*math.pi))/2)
            opt.zero_grad(set_to_none=True)
            l=lm_loss(m,tok,texts,'cuda')
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            if (i+1)%250==0:
                curve.append([i+1,l.item()])
                print(mode,curve[-1],time.time()-start,flush=True)
        hook.mode=None
        m.eval()
        rec=dict(mode=mode,seed=seed,curve=curve,steps=steps,f=f if mode!='plain' else 0,scale=s)
        with torch.no_grad():
            for key in ('bio_seen','bio_new','sum_test'):
                rec[key]=exact(m,tok,d[key],'cuda')
            rec['general_loss']=sum(lm_loss(m,tok,general[j:j+16],'cuda').item() for j in range(0,96,16))/6
        for key in ('bio_new','sum_test','bio_seen'):
            rec[key+'_probe']=probe(m,tok,hook,random.Random(seed).sample(d[key],256),'cuda',torch.Generator(device='cuda').manual_seed(seed+3000),torch.full_like(spread,s))
        rec['seconds']=time.time()-start
        path.write_text(json.dumps(rec,allow_nan=False))
        print(path,rec['bio_new'],rec['sum_test'],flush=True)
        if mode=='plain':base=rec
        elif mode=='oracle' and (rec['bio_new']<base['bio_new']-.05 or rec['sum_test']<base['sum_test']-.02 or rec['general_loss']>base['general_loss']*1.02):break

if __name__=='__main__':run()
