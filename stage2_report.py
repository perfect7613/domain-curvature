"""Tables for stage2.py. Paired effects favour the half assigned to each task; seeds are the replicates."""
import json, csv, hashlib
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

root = Path('stage2')
T = {2: 4.303, 3: 3.182, 4: 2.776}          # t(.975, df)
TASKS = ('lookup', 'sum_test')


def load():
    runs = {}
    for f in sorted((root / 'raw').glob('*.json')):
        r = json.loads(f.read_text())
        c = r['config']
        runs[c['group'], c['f'], c['a'], c['mode'], c['seed']] = r
    return runs


def share(m, key):
    a, b = m['A'][key], m['B'][key]
    return 100 * (a - b) / (abs(a) + abs(b)) if (abs(a) + abs(b)) > 0 else 0.


def effects(m):
    """Physical A-minus-B preferences for one task."""
    d = (m['A']['donor'], m['B']['donor'])
    return dict(swap=100 * (d[0] - d[1]) if None not in d else None,
                removal=100 * (m['B']['removed_acc'] - m['A']['removed_acc']),
                fisher=share(m, 'fisher'), hessian=share(m, 'hessian'))


def ci(xs):
    if not xs:
        return float('nan'), float('nan'), float('nan')
    if len(xs) < 2:
        return xs[0], float('nan'), float('nan')
    h = T.get(len(xs) - 1, 2.0) * stdev(xs) / len(xs) ** .5
    return mean(xs), mean(xs) - h, mean(xs) + h


def paired(runs):
    out = defaultdict(lambda: defaultdict(list))
    flips = defaultdict(lambda: defaultdict(int))
    for (g, f, a, mode, s), r in runs.items():
        if mode != 'oracle' or (g, f, a, 'reverse', s) not in runs:
            continue
        rev = runs[g, f, a, 'reverse', s]
        both = True
        for t in TASKS:
            sign = 1 if t == 'lookup' else -1
            x, y = effects(r['metrics'][t]), effects(rev['metrics'][t])
            for k in x:
                if x[k] is not None and y[k] is not None:
                    out[g, f, a][t + '_' + k].append(sign * (x[k] - y[k]) / 2)
            both &= x['swap'] is not None and y['swap'] is not None and sign * x['swap'] > 0 and -sign * y['swap'] > 0
            out[g, f, a][t + '_clean'].append(50 * (r['metrics'][t]['accuracy'] + rev['metrics'][t]['accuracy']))
        flips[g, f, a]['both'] += both
        flips[g, f, a]['n'] += 1
    return out, flips


def main():
    runs = load()
    out, flips = paired(runs)
    rows, lines = [], ['# Stage 2: confirmation, controls, curvature and necessity', '',
        'Every value is a paired effect in percentage points, averaged over seeds, with a 95% t interval over seeds. '
        'Positive means the half assigned to that task wins (swap), is more needed (removal), or holds a larger share '
        'of predictive Fisher sensitivity or of the activation-loss Hessian trace. "Both flip" counts seeds where, for '
        'both tasks, the swap preference pointed to the assigned half in the original and in the reversed model.', '']
    lines += ['| Group | Noise (lookup/addition) | Seeds | Both flip | Task | Clean % | Swap | Removal | Fisher | Hessian |',
              '|---|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for (g, f, a), vals in sorted(out.items()):
        for t in TASKS:
            cells = []
            for k in ('swap', 'removal', 'fisher', 'hessian'):
                m, lo, hi = ci(vals[t + '_' + k])
                cells.append(f'{m:+.1f} [{lo:+.1f}, {hi:+.1f}]')
                rows.append(dict(group=g, lookup_noise=f, addition_noise=a, task=t, metric=k, mean=m, low=lo, high=hi,
                                 seeds=';'.join(f'{v:.3f}' for v in vals[t + '_' + k])))
            lines.append(f"| {g} | {f}/{a} | {flips[g, f, a]['n']} | {flips[g, f, a]['both']} | {t} | "
                         f"{mean(vals[t + '_clean']):.2f} | " + ' | '.join(cells) + ' |')
    # uniform controls: physical A minus B, no assigned half
    lines += ['', '## Uniform controls (physical A minus B)', '', '| Group | Noise | Task | Swap | Fisher | Hessian |', '|---|---|---|---:|---:|---:|']
    uni = defaultdict(lambda: defaultdict(list))
    for (g, f, a, mode, s), r in runs.items():
        if mode == 'uniform':
            for t in TASKS:
                for k, v in effects(r['metrics'][t]).items():
                    if v is not None:
                        uni[g, f, a, t][k].append(v)
    for (g, f, a, t), v in sorted(uni.items()):
        lines.append(f'| {g} | {f}/{a} | {t} | ' + ' | '.join(f'{ci(v[k])[0]:+.1f}' for k in ('swap', 'fisher', 'hessian')) + ' |')
    # ablation accuracies, including same-size random controls and the shared rest
    lines += ['', '## Accuracy after mean replacement (%)', '',
              'ctrl removes a random set of coordinates from A and B of the same size as A. R is the shared rest, present only in narrow runs.', '',
              '| Group | Noise | Mode | Task | A | B | ctrl | R | A+B |', '|---|---|---|---|---:|---:|---:|---:|---:|']
    abl = defaultdict(lambda: defaultdict(list))
    for (g, f, a, mode, s), r in runs.items():
        for t in TASKS:
            for k in ('A', 'B', 'ctrl', 'R', 'AB'):
                if k in r['metrics'][t]:
                    abl[g, f, a, mode, t][k].append(100 * r['metrics'][t][k]['removed_acc'])
    for key, v in sorted(abl.items()):
        lines.append('| ' + ' | '.join(map(str, key[:2])) + f' / {key[2]} | {key[3]} | {key[4]} | ' +
                     ' | '.join(f'{mean(v[k]):.1f}' if k in v else '-' for k in ('A', 'B', 'ctrl', 'R', 'AB')) + ' |')
    # quadratic check
    pts = [(fin['predicted'], fin['measured']) for r in runs.values() for t in TASKS for s, m in r['metrics'][t].items()
           if isinstance(m, dict) and 'finite' in m for fin in m['finite'] if fin['sigma'] == .05]
    if len(pts) > 2:
        px, py = zip(*pts)
        mx, my = mean(px), mean(py)
        cov = sum((x - mx) * (y - my) for x, y in pts)
        r_ = cov / (sum((x - mx) ** 2 for x in px) * sum((y - my) ** 2 for y in py)) ** .5
        slope = cov / sum((x - mx) ** 2 for x in px)
        lines += ['', '## Does the Hessian predict the effect of finite noise?', '',
                  f'Across {len(pts)} (run, task, subspace) cases with noise at 0.05 of the token RMS, the measured loss increase '
                  f'and half of sigma squared times the Hessian estimate correlate at r = {r_:.3f}, slope {slope:.3f}.']
    lines += ['', '[Per-seed effects](effects.csv) · [Raw records](raw/) · [Script](../stage2.py)']
    with (root / 'effects.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    (root / 'README.md').write_text('\n'.join(lines) + '\n')
    (root / 'sha256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n'
                                             for p in sorted((root / 'raw').glob('*.json'))))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
