"""Analysis of H2 and H3 from the paired estimates."""
from summarize_grid import read, summarize, save, tasks, seeds, levels, primary, root
from statistics import mean
from itertools import product

def analyze(data):
    def per(f,a,s,t,k='swap'): return data[f,a,s,t][k]
    def avg(f,a,t,k='swap'): return mean(per(f,a,s,t,k) for s in seeds)
    res=[]
    for s,t in product(seeds,tasks):
        for axis in ['lookup','addition','both']:
            for fixed in (levels if axis!='both' else [None]):
                def point(q):
                    return (q,fixed) if axis=='lookup' else (fixed,q) if axis=='addition' else (q,q)
                def diff(k): return per(*point(1.6),s,t,k)-per(*point(.8),s,t,k)
                res.append(dict(seed=s,task=t,axis=axis,fixed=fixed,swap=diff('swap'),fisher=diff('fisher'),clean=diff('clean')))
    save('effects.csv',res)
    lines=['# H2. What changes when the multiplier increases from 0.8 to 1.6?','',
           'Each entry is a change in the paired donor advantage, in percentage points. Single-axis rows hold the other multiplier fixed. Both changes the two together. The last two columns give the corresponding mean changes in Fisher share difference and clean accuracy.','',
           '| Task | Raised on | Other | Seed 4 | Seed 5 | Seed 6 | Mean | Fisher | Accuracy |','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for t in tasks:
        for axis in ['both','lookup','addition']:
            for fixed in (levels if axis!='both' else [None]):
                rows=[r for r in res if r['task']==t and r['axis']==axis and r['fixed']==fixed]
                vals=[r['swap'] for r in rows]+[mean(r[k] for r in rows) for k in ('swap','fisher','clean')]
                lines.append(f"| {t} | {axis} | {fixed or '-'} | "+' | '.join(f'{v:+.2f}' for v in vals)+' |')
    lines+=['','# H3. Do both tasks favor their assigned halves in the same models?','',
        'The nominated setting was 0.8 for lookup and 1.6 for addition. Both positive counts seeds where both paired preferences were positive. Both reversed requires positive effects for both tasks in each assignment separately. A mean can be positive even when the preferred side never changes.','',
        '| Lookup noise | Addition noise | Lookup (pp) | Addition (pp) | Smaller mean | Both positive / 3 | Both reversed / 3 |','|---:|---:|---:|---:|---:|---:|---:|']
    for f,a in product(levels,levels):
        vals=[avg(f,a,t) for t in tasks]
        counts=[sum(all(per(f,a,s,t,k)>0 for t in tasks for k in keys) for s in seeds)
                for keys in [['swap'],['oracle_preference','reverse_preference']]]
        lines.append(f'| {f} | {a} | {vals[0]:+.2f} | {vals[1]:+.2f} | {min(vals):+.2f} | {counts[0]} | {counts[1]} |')
    (root/'contrasts.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__': analyze(summarize(read()))
