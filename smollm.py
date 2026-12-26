"""Domain-conditioned activation noise during continued pretraining of SmolLM2-135M.

Knowledge: 500 fictional people, each with a birth city drawn from 50 invented cities.
Computation: two-digit addition written as text, scored on held-out unordered operand pairs.
During training, the residual stream after layer 15 of 30 receives Gaussian noise. Coordinates
0-287 form half A and 288-575 half B. Each coordinate's noise is scaled by its standard deviation
in the base model, so the few very large coordinates do not dominate. Each batch also
replays 16 Wikitext-2 training passages without noise, as continued pretraining normally does.

Arms per seed: no noise, and at each strength: uniform, oracle (A quiet for knowledge, B quiet
for computation) and reverse. Computation gets 4/3 the knowledge multiplier, the ratio that worked
best in the toy grid. Evaluation switches noise off and intervenes at layer 15, last prompt token.
"""
import json, math, time, random, argparse, itertools
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = 'HuggingFaceTB/SmolLM2-135M'
LAYER = 15
LO, HI, UNI = .1, .99 ** .5, .5 ** .5
SYL = ['ka', 'vel', 'mor', 'tan', 'ri', 'sol', 'bra', 'den', 'lu', 'qua', 'zen', 'tor', 'mi', 'fas', 'gor',
       'nel', 'pra', 'shi', 'vo', 'dra', 'lin', 'ste', 'ux', 'ber', 'cal', 'eth', 'jor', 'wyn']
JOBS = ['teacher', 'baker', 'pilot', 'nurse', 'farmer', 'painter', 'engineer', 'tailor', 'judge', 'sailor']


def corpus():
    r = random.Random(2027)
    def word(n):
        return ''.join(r.choice(SYL) for _ in range(n)).capitalize()
    cities = []
    while len(cities) < 50:
        c = word(2) + r.choice(['ia', 'ford', 'mere', 'stad', 'on', 'ar'])
        if c not in cities:
            cities.append(c)
    people, seen = [], set()
    while len(people) < 500:
        n = word(2) + ' ' + word(2)
        if n not in seen:
            seen.add(n)
            people.append(dict(name=n, city=r.choice(cities), job=r.choice(JOBS)))
    train_t = ['{name} was born in {city}.', "{name}'s hometown is {city}.",
               '{name} grew up in {city} and later worked as a {job}.', 'The birthplace of {name} is {city}.']
    bio_train = [t.format(**p) for p in people for t in train_t]
    bio_seen = [('The birthplace of {name} is'.format(**p), ' ' + p['city']) for p in people]
    bio_new = [('{name} comes from the city of'.format(**p), ' ' + p['city']) for p in people]
    pairs = [(a, b) for a in range(100) for b in range(a, 100)]
    hold = set(r.sample(pairs, len(pairs) // 10))
    sums_train, sums_test = [], []
    for a, b in itertools.product(range(100), repeat=2):
        key = (min(a, b), max(a, b))
        (sums_test if key in hold else sums_train).append((f'{a} + {b} = ', f'{a + b}'))
    return dict(cities=cities, people=people, bio_train=bio_train, bio_seen=bio_seen, bio_new=bio_new,
                sum_train=[p + t for p, t in sums_train], sum_test=sums_test)


def gains(f, a, mode, d):
    g = torch.zeros(2, d)
    k = d // 2
    if mode == 'plain':
        return g
    for row, sig in enumerate((f, a)):
        own, other = (LO, HI) if mode in ('oracle', 'reverse') else (UNI, UNI)
        first, second = (own, other) if (row == 0) == (mode != 'reverse') else (other, own)
        g[row, :k], g[row, k:] = sig * first, sig * second
    return g


class Noise:
    """Forward hook on layer LAYER: adds noise in training, applies interventions in evaluation."""
    def __init__(self, layer):
        self.mode = None
        layer.register_forward_hook(self)

    def __call__(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.mode == 'noise':
            z = torch.randn(h.shape, device=h.device, generator=self.gen, dtype=torch.float32)
            h = h + (z * self.scale[:, None, :]).to(h.dtype)
        elif self.mode == 'capture':
            self.captured = h[:, -1].detach().float().clone()
        elif self.mode == 'set':
            h = h.clone()
            h[:, -1] = self.value.to(h.dtype)
        else:
            return out
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def batchify(tok, texts, dev):
    enc = tok(texts, return_tensors='pt', padding=True)
    ids, mask = enc.input_ids.to(dev), enc.attention_mask.to(dev)
    return ids, mask, (mask.cumsum(-1) - 1).clamp(min=0)


def lm_loss(model, tok, texts, dev):
    ids, mask, pos = batchify(tok, texts, dev)
    logits = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, :-1].float()
    target = ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))


@torch.no_grad()
def exact(model, tok, items, dev):
    """Teacher-forced exact match: every answer token must be the argmax."""
    hits = []
    for i in range(0, len(items), 128):
        chunk = items[i:i + 128]
        full = [p + t for p, t in chunk]
        ids, mask, pos = batchify(tok, full, dev)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits.float()
        for j, (p, t) in enumerate(chunk):
            n_ans = len(tok(p + t).input_ids) - len(tok(p).input_ids)
            L = int(mask[j].sum())
            off = ids.size(1) - L          # left padding
            span = range(off + L - n_ans, off + L)
            hits.append(all(logits[j, q - 1].argmax() == ids[j, q] for q in span))
    return sum(hits) / len(hits)


def probe(model, tok, hook, items, dev, rng, spread):
    """Interventions at layer LAYER, last prompt token, on the first answer token."""
    prompts = [p for p, _ in items]
    first = torch.tensor([tok(p + t).input_ids[len(tok(p).input_ids)] for p, t in items], device=dev)
    ids, mask, pos = batchify(tok, prompts, dev)
    run = lambda: model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, -1].float()
    with torch.no_grad():
        hook.mode = 'capture'; base = run(); h = hook.captured
    pred = base.argmax(1)
    donor = first.roll(1)
    good = (pred == first) & (pred.roll(1) == donor) & (first != donor)
    d = h.size(-1)
    halves = {'A': slice(0, d // 2), 'B': slice(d // 2, d)}
    rec = dict(first_token_acc=(pred == first).float().mean().item(), pairs=int(good.sum()))
    with torch.no_grad():
        for s, sl in halves.items():
            u = h.clone(); u[:, sl] = h.mean(0, keepdim=True)[:, sl]
            hook.mode, hook.value = 'set', u
            removed = run().argmax(1)
            u = h.clone(); u[:, sl] = h.roll(1, 0)[:, sl]
            hook.value = u
            swapped = run().argmax(1)
            rec[s] = dict(removed_acc=(removed == first).float().mean().item(),
                          donor=(swapped[good] == donor[good]).float().mean().item() if good.any() else None)
    # Fisher and Hessian with respect to the layer-LAYER vector at the last prompt token
    leaf = h.clone().requires_grad_(True)
    hook.mode, hook.value = 'set', leaf
    out = run()
    draws = torch.multinomial(out.softmax(-1).detach(), 4, True, generator=rng)
    fis = 0
    for t in draws.T:
        g, = torch.autograd.grad(F.cross_entropy(out, t, reduction='sum'), leaf, retain_graph=True)
        fis = fis + g.square()
    fis = fis / 4 / len(items)
    def grad_at(x):
        x = x.detach().requires_grad_(True)
        hook.value = x
        gx, = torch.autograd.grad(F.cross_entropy(run(), first), x)
        return gx
    # Hessian-vector products by central differences of gradients, so no double backward is needed
    eps = 1e-2
    for s, sl in halves.items():
        est = []
        for _ in range(16):
            v = torch.zeros_like(h)
            v[:, sl] = (torch.randint(0, 2, v[:, sl].shape, device=dev, generator=rng).float() * 2 - 1) * spread[sl]
            hv = (grad_at(h + eps * v) - grad_at(h - eps * v)) / (2 * eps)
            est.append((hv * v).sum().item())
        rec[s].update(fisher=fis[:, sl].sum().item(), hessian=sum(est) / 16)
    hook.mode = None
    return rec


def evaluate(model, tok, hook, data, dev, seed, spread, general):
    model.eval()
    rng = torch.Generator(device=dev).manual_seed(seed + 3000)
    r = random.Random(seed)
    res = dict(bio_seen=exact(model, tok, data['bio_seen'], dev),
               bio_new=exact(model, tok, data['bio_new'], dev),
               sum_test=exact(model, tok, data['sum_test'], dev))
    with torch.no_grad():
        res['general_loss'] = None if not general else sum(lm_loss(model, tok, general[i:i + 16], dev).item()
                                  for i in range(0, len(general), 16)) / math.ceil(len(general) / 16)
    for name in ('bio_seen', 'sum_test'):
        res[name + '_probe'] = probe(model, tok, hook, r.sample(data[name], 256), dev, rng, spread)
    return res


def general_text(split='test', n=96):
    try:
        from datasets import load_dataset
        rows = [t for t in load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split=split)['text'] if len(t) > 300]
        return [t[:300] for t in rows[:n]]
    except Exception as e:
        print('general text unavailable:', e, flush=True)
        return []


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    p.add_argument('--strengths', type=float, nargs='+', default=[.3, .6])
    p.add_argument('--only', default=None, help='run a single arm, e.g. plain')
    p.add_argument('--out', default='smollm/raw')
    p.add_argument('--lr', type=float, default=5e-5)
    args = p.parse_args()
    dev = 'cuda'
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name()
    data = corpus()
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    general = general_text()
    replay = general_text('train', 20000)   # ordinary text mixed in to stop collapse; never noised
    assert replay, 'replay text is required'
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    # per-coordinate spread at layer LAYER in the base model
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation='sdpa').to(dev)
    hook = Noise(base.model.layers[LAYER - 1])
    acts = []
    def grab(m, i, o): acts.append((o[0] if isinstance(o, tuple) else o).detach().float().flatten(0, 1))
    hnd = base.model.layers[LAYER - 1].register_forward_hook(grab)
    with torch.no_grad():
        for texts in (data['bio_train'][:256], data['sum_train'][:256]):
            ids, mask, pos = batchify(tok, texts, dev)
            base(input_ids=ids, attention_mask=mask, position_ids=pos)
    hnd.remove()
    spread = torch.cat(acts).std(0)
    torch.save(spread.cpu(), out / 'spread.pt')
    if not (out / 'base.json').exists():
        rec = evaluate(base, tok, hook, data, dev, 0, spread, general)
        (out / 'base.json').write_text(json.dumps(rec))
        print('base', json.dumps(rec)[:300], flush=True)
    init = {k: v.clone() for k, v in base.state_dict().items()}
    arms = [('plain', 0, 0)] + [(m, s, s * 4 / 3) for s in args.strengths for m in ('oracle', 'reverse', 'uniform')]
    if args.only:
        arms = [a for a in arms if a[0] == args.only][:1]
    for seed in args.seeds:
        for mode, f, a in arms:
            dest = out / f'{mode}_{f:.2f}_{a:.2f}_{seed}.json'
            if dest.exists():
                continue
            start = time.monotonic()
            base.load_state_dict(init)
            model = base
            model.train()
            G = torch.cat([gains(f, a, mode, spread.numel()).to(dev) * spread, torch.zeros(1, spread.numel(), device=dev)])
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0., betas=(.9, .95))
            r = random.Random(seed + 400)
            hook.gen = torch.Generator(device=dev).manual_seed(seed + 800)
            curve = []
            for i in range(args.steps):
                texts = r.sample(data['bio_train'], 24) + r.sample(data['sum_train'], 24) + r.sample(replay, 16)
                frac = (i + 1) / args.steps
                for gr in opt.param_groups:
                    gr['lr'] = args.lr * min(1, frac / .05) * (.1 + .9 * (1 + math.cos(frac * math.pi)) / 2)
                if mode != 'plain':
                    hook.mode, hook.scale = 'noise', G[torch.tensor([0] * 24 + [1] * 24 + [2] * 16, device=dev)]
                loss = lm_loss(model, tok, texts, dev)   # full fp32: bf16 autocast diverged
                hook.mode = None
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
                opt.step()
                if i % 250 == 0 or i + 1 == args.steps:
                    curve.append([i + 1, loss.item()])
                    assert math.isfinite(loss.item())
            res = evaluate(model, tok, hook, data, dev, seed, spread, general)
            rec = dict(lr=args.lr, mode=mode, knowledge_noise=f, computation_noise=a, seed=seed, steps=args.steps,
                       curve=curve, metrics=res, seconds=time.monotonic() - start, torch=torch.__version__)
            dest.write_text(json.dumps(rec, allow_nan=False))
            bp, sp = res['bio_seen_probe'], res['sum_test_probe']
            print(dest.name, round(rec['seconds']), 'bio', round(res['bio_seen'], 3), round(res['bio_new'], 3),
                  'sum', round(res['sum_test'], 3), 'gen', round(res['general_loss'], 3) if general else None,
                  'donorA/B bio', bp['A']['donor'], bp['B']['donor'], 'sum', sp['A']['donor'], sp['B']['donor'], flush=True)


if __name__ == '__main__':
    main()
