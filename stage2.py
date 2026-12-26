"""Next steps on the toy decoder.

1. Confirm the (0.8,1.2) and (1.2,1.6) cells, and the prespecified (0.8,1.6) cell, on five new seeds.
2. Controls: a random orthogonal basis in place of coordinate halves, a no-noise baseline,
   and same-size ablations of random coordinates.
3. Curvature measured directly: Hutchinson estimates of the activation-loss Hessian trace
   restricted to each subspace, checked against finite noise.
4. Necessity search: noise at several layers, narrow subspaces with a noisy shared rest,
   stronger noise and longer training.

Every run trains from scratch with the paired initialization, batches and noise draws of its seed.
Noise and routing are off during evaluation.
"""
import json, math, time, argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
import train, grouped
train.corpus = grouped.grouped

LO, HI = .1, .99 ** .5          # same energy split as factorial.py
UNI = .5 ** .5


def gains(f, a, mode, d, k, rest):
    """Per-coordinate noise multipliers, rows = (lookup, addition)."""
    g = torch.zeros(2, d)
    for row, sig in enumerate((f, a)):
        own, other = (LO, HI) if mode in ('oracle', 'reverse') else (UNI, UNI)
        first, second = (own, other) if (row == 0) == (mode != 'reverse') else (other, own)
        if mode == 'plain':
            continue
        g[row, :k] = sig * first
        g[row, k:2 * k] = sig * second
        g[row, 2 * k:] = sig * rest
    return g


def rotation(d, seed, dev):
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(10_000 + seed)))
    return q.to(dev)


def encode(m, x, layers, G=None, Q=None, gen=None):
    h = m.embed(x)
    for j, blk in enumerate(m.front, 1):
        h = blk(h)
        if G is not None and j in layers:
            rms = h.detach().float().square().mean(-1, keepdim=True).sqrt()
            z = torch.randn(h.shape, device=h.device, generator=gen) * G[x[:, 0] - 97][:, None, :]
            if Q is not None:
                z = z @ Q.T
            h = h + (rms * z).to(h.dtype)
    return h


def evaluate(m, data, seed, dev, Q, k, probes=16):
    m.eval()
    d = m.embed.embedding_dim
    rng = torch.Generator(device=dev).manual_seed(seed + 3000)
    sets = {'A': torch.arange(0, k), 'B': torch.arange(k, 2 * k)}
    if 2 * k < d:
        sets['R'] = torch.arange(2 * k, d)
        sets['AB'] = torch.arange(0, 2 * k)
    sets['ctrl'] = torch.randperm(2 * k, generator=torch.Generator().manual_seed(seed + 5000))[:k]
    sets = {s: i.to(dev) for s, i in sets.items()}
    to_c = (lambda h: h) if Q is None else (lambda h: h @ Q)
    to_h = (lambda c: c) if Q is None else (lambda c: c @ Q.T)
    out = {}
    for name, rows in zip(('lookup', 'sum_train', 'sum_test'), data):
        if name == 'sum_train':
            continue
        z = rows[torch.randperm(len(rows), device=dev, generator=rng)[:512]]
        x, y = z[:, :8], z[:, 8]
        with torch.no_grad():
            h = m.encode(x).float()
            c = to_c(h)
            logits = m.decode(h)
        pred = logits.argmax(1)
        donor = y.roll(1)
        good = (pred == y) & (pred.roll(1) == donor) & (y != donor)
        base = F.cross_entropy(logits, y)
        rec = dict(accuracy=(pred == y).float().mean().item(), loss=base.item(), pairs=int(good.sum()))
        center = c.mean(0, keepdim=True)
        rms = h.square().mean(-1, keepdim=True).sqrt()
        with torch.no_grad():
            for s, idx in sets.items():
                u = c.clone(); u[..., idx] = center[..., idx]
                la = m.decode(to_h(u))
                u = c.clone(); u[..., idx] = c.roll(1, 0)[..., idx]
                lp = m.decode(to_h(u)).argmax(1)
                rec[s] = dict(removed_acc=(la.argmax(1) == y).float().mean().item(),
                              removed_loss=F.cross_entropy(la, y).item(),
                              donor=(lp[good] == donor[good]).float().mean().item() if good.any() else None,
                              recipient=(lp[good] == y[good]).float().mean().item() if good.any() else None,
                              dims=len(idx))
        # predictive Fisher by subspace
        hh = h.detach().requires_grad_(True)
        v = m.decode(hh)
        draws = torch.multinomial(v.softmax(-1), 4, True, generator=rng)
        fis = 0
        for t in draws.T:
            g, = torch.autograd.grad(F.cross_entropy(v, t, reduction='sum'), hh, retain_graph=True)
            fis = fis + to_c(g).square()
        fis = fis / 4 / len(y)
        # Hessian of the true-label mean loss, probed in the directions training noise uses:
        # E[(rms v)^T H (rms v)] with v Rademacher on the subspace. Half of sigma^2 times this
        # is the second-order loss increase from that subspace's noise.
        hh = h.detach().requires_grad_(True)
        ctx = sdpa_kernel(SDPBackend.MATH)  # double backward needs the math kernel
        ctx.__enter__()
        L = F.cross_entropy(m.decode(hh), y)
        g, = torch.autograd.grad(L, hh, create_graph=True)
        for s, idx in sets.items():
            est = []
            for _ in range(probes):
                vc = torch.zeros_like(c)
                vc[..., idx] = torch.randint(0, 2, (*c.shape[:2], len(idx)), device=dev, generator=rng).float() * 2 - 1
                vh = to_h(vc) * rms
                hv, = torch.autograd.grad((g * vh).sum(), hh, retain_graph=True)
                est.append((hv * vh).sum().item())
            mean = sum(est) / probes
            se = (sum((e - mean) ** 2 for e in est) / (probes - 1) / probes) ** .5
            rec[s].update(fisher=fis[..., idx].sum().item(), hessian=mean, hessian_se=se)
            # finite noise check of the quadratic prediction
            rec[s]['finite'] = []
            with torch.no_grad():
                for sig in (.05, .3):
                    inc = []
                    for _ in range(8):
                        zc = torch.zeros_like(c)
                        zc[..., idx] = torch.randn((*c.shape[:2], len(idx)), device=dev, generator=rng) * sig
                        inc.append((F.cross_entropy(m.decode(h + rms * to_h(zc)), y) - L).item())
                    rec[s]['finite'].append(dict(sigma=sig, measured=sum(inc) / 8, predicted=.5 * sig ** 2 * mean))
        ctx.__exit__(None, None, None)
        out[name] = rec
    return out


def configs():
    cells = [(.8, 1.2), (1.2, 1.6), (.8, 1.6)]
    new = [7, 8, 9, 10, 11]
    base = dict(basis='coord', k=.5, layers=(3,), rest=HI, steps=1000)
    for s in new:
        yield dict(base, group='plain', f=0, a=0, mode='plain', seed=s)
    for f, a in cells:
        for mode in ('oracle', 'reverse', 'uniform'):
            for s in new:
                yield dict(base, group='confirm', f=f, a=a, mode=mode, seed=s)
    for mode in ('oracle', 'reverse', 'uniform'):
        for s in new:
            yield dict(base, group='rotated', basis='random', f=1.2, a=1.6, mode=mode, seed=s)
    variants = {'multilayer': dict(layers=(1, 2, 3)), 'narrow': dict(k=.125),
                'strong': dict(f=1.8, a=2.4), 'long': dict(steps=3000),
                'narrow_multilayer': dict(k=.125, layers=(1, 2, 3))}
    for group, change in variants.items():
        modes = ('oracle', 'reverse', 'uniform') if 'narrow' in group else ('oracle', 'reverse')
        for mode in modes:
            for s in (7, 8, 9):
                yield {**base, 'group': group, 'f': 1.2, 'a': 1.6, 'mode': mode, 'seed': s, **change}


def name(c):
    return f"{c['group']}_{c['f']}_{c['a']}_{c['mode']}_{c['seed']}"


def run(c, data, dev, d, batch, out):
    dest = out / (name(c) + '.json')
    if dest.exists():
        return
    start = time.monotonic()
    torch.manual_seed(c['seed'])
    m = train.Model(d).to(dev)
    k = int(d * c['k'])
    Q = rotation(d, c['seed'], dev) if c['basis'] == 'random' else None
    G = gains(c['f'], c['a'], c['mode'], d, k, c['rest']).to(dev) if c['mode'] != 'plain' else None
    opt = torch.optim.AdamW(m.parameters(), lr=.0007, weight_decay=.1, betas=(.9, .95), fused=dev == 'cuda')
    g = torch.Generator(device=dev).manual_seed(c['seed'] + 400)
    gn = torch.Generator(device=dev).manual_seed(c['seed'] + 800)
    n = c['steps']
    curve = []
    for i in range(n):
        x = torch.cat([a[torch.randint(len(a), (batch // 2,), generator=g, device=dev)] for a in data[:2]])
        frac = (i + 1) / n
        opt.param_groups[0]['lr'] = .0007 * min(1, frac / .05) * (.1 + .9 * (1 + math.cos(frac * math.pi)) / 2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
            logits = m.decode(encode(m, x[:, :8], c['layers'], G, Q, gn))
            loss = F.cross_entropy(logits, x[:, 8])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
        opt.step()
        if i == 0 or (i + 1) % 250 == 0:
            acc = (logits.argmax(1) == x[:, 8]).float().view(2, -1).mean(1)
            curve.append([i + 1, loss.item(), *acc.tolist()])
            assert math.isfinite(curve[-1][1])
    metrics = evaluate(m, data, c['seed'], dev, Q, k)
    rec = dict(config=c, params=sum(p.numel() for p in m.parameters()),
               device=torch.cuda.get_device_name() if dev == 'cuda' else 'cpu', torch=torch.__version__,
               curve=curve, metrics=metrics, seconds=time.monotonic() - start)
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec, allow_nan=False))
    tmp.replace(dest)
    lk, sm = metrics['lookup'], metrics['sum_test']
    print(dest.name, round(rec['seconds'], 1), 'acc', round(lk['accuracy'], 3), round(sm['accuracy'], 3),
          'donorA', lk['A']['donor'], sm['A']['donor'], 'removeA', lk['A']['removed_acc'], sm['A']['removed_acc'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    dev = 'cpu' if args.smoke else 'cuda'
    if args.smoke:
        torch.set_num_threads(4)
    else:
        assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name()
    data = train.get_data(dev)
    out = Path('smoke2' if args.smoke else 'stage2/raw')
    out.mkdir(parents=True, exist_ok=True)
    todo = list(configs())
    if args.smoke:
        picks = {'plain', 'rotated', 'narrow_multilayer'}
        todo = [dict(c, steps=3) for c in todo if c['group'] in picks and c['seed'] == 7][:4]
    print(len(todo), 'runs', flush=True)
    for c in todo:
        run(c, data, dev, 128 if args.smoke else 512, 32 if args.smoke else 512, out)
