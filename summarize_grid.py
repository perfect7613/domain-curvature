"""Standalone reproduction of the H2/H3 tables and seed-level comparisons."""
import csv, json, math, hashlib
from pathlib import Path
from statistics import mean
from itertools import product

root=Path('factorial')
levels=[.4,.8,1.2,1.6]
seeds=[4,5,6]
tasks=['lookup','sum_test']
primary=(.8,1.6)
def save(file,rows):
    with (root/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def read():
    runs={}
    for f in (root/'raw').glob('*.json'):
        r=json.loads(f.read_text())
        key=r['facts'],r['math'],r['seed'],r['mode']
        assert key not in runs and r['steps']==1000 and r['curve'][-1][0]==1000
        assert r['params']==20556802 and 'H100' in r['device']
        for v,scales in zip(key[:2],r['scales']):
            assert abs(sum(i*i for i in scales)-v**2)<1e-5
        runs[key]=r
    expected=set(product(levels,levels,seeds,['oracle','reverse']))|{(*primary,s,'uniform') for s in seeds}
    assert runs.keys()==expected,expected-runs.keys()
    for line in (root/'sha256.txt').read_text().splitlines():
        sha,file=line.split()
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==sha
    return runs

def delta(m):
    a,b=m['A'],m['B']
    assert m['patch_pairs']>0
    return dict(swap=100*(a['patch']-b['patch']),
                fisher=100*(a['fisher']-b['fisher'])/(a['fisher']+b['fisher']),
                removal=100*(b['ablated']-a['ablated']),
                loss=a['ablated_loss']-b['ablated_loss'],
                variance=a['variance']-b['variance'])
def summarize(runs):
    matched={}
    raw=[]
    for (f,a,s,m),r in sorted(runs.items()):
        for t,rec in r['metrics'].items():
            raw.append(dict(lookup_noise=f,addition_noise=a,seed=s,arm=m,task=t,clean=100*rec['accuracy'],
                       pairs=rec['patch_pairs'],**{'A_minus_B_'+k:v for k,v in delta(rec).items()}))
    save('physical.csv',raw)
    for f,a,s,t in product(levels,levels,seeds,tasks):
        x,y=[runs[f,a,s,m]['metrics'][t] for m in ('oracle','reverse')]
        sign=1 if t=='lookup' else -1
        left,right=delta(x),delta(y)
        d={k:sign*(left[k]-right[k])/2 for k in left}
        assert all(math.isfinite(v) for v in d.values())
        matched[f,a,s,t]=dict(lookup_noise=f,addition_noise=a,seed=s,task=t,clean=50*(x['accuracy']+y['accuracy']),
                               oracle_preference=sign*left['swap'],reverse_preference=-sign*right['swap'],**d)
    save('paired.csv',list(matched.values()))
    return matched
def tables(data):
    def val(f,a,t,k='swap'):
        return mean(data[f,a,s,t][k] for s in seeds)
    grid=[]
    for f,a in product(levels,levels):
        row=dict(lookup_noise=f,addition_noise=a)
        for t in tasks:
            for k in ('clean','swap','fisher','removal','loss','oracle_preference','reverse_preference'):
                row[t+'_'+k]=val(f,a,t,k)
        row['minimum_advantage']=min(val(f,a,t) for t in tasks)
        row['seeds_both_positive']=sum(all(data[f,a,s,t]['swap']>0 for t in tasks) for s in seeds)
        row['seeds_both_flip']=sum(all(data[f,a,s,t][k]>0 for t in tasks for k in ('oracle_preference','reverse_preference')) for s in seeds)
        grid.append(row)
    save('grid.csv',grid)
    doc=['# Noise strength by task','',
        'Rows set noise on lookup prompts and columns set noise on addition prompts. Each cell averages three fresh seeds and both assignments. The swap advantage is the donor answer rate after copying the quieter half minus the rate after copying the noisier half. A positive value favors the assigned half. All differences below use percentage points.','']
    for k,title in [('swap','Donor answer advantage'),('fisher','Predictive Fisher share difference'),('removal','Extra damage from removing the assigned half'),('clean','Clean accuracy (%)')]:
        for t,name in zip(tasks,['Lookup','Held-out addition']):
            doc.extend([f'## {title} for {name.lower()}','','| Lookup / addition | 0.4 | 0.8 | 1.2 | 1.6 |','|---|---:|---:|---:|---:|'])
            for f in levels:
                doc.append(f'| {f} | '+' | '.join(f'{val(f,a,t,k):.3f}' for a in levels)+' |')
            doc.append('')
    doc+=['## Prespecified pair (0.8, 1.6)','','The two assignment columns are already oriented so that a positive value favors the intended half. Both should be positive for the preferred coordinates to switch as predicted.','','| Seed | Task | Original | Reversed | Paired | Fisher | Removal | Clean % |','|---|---|---:|---:|---:|---:|---:|---:|']
    for s,t in product(seeds,tasks):
        r=data[primary+(s,t)]
        doc.append(f'| {s} | {t} | '+' | '.join(f'{r[k]:.3f}' for k in ('oracle_preference','reverse_preference','swap','fisher','removal','clean'))+' |')
    doc+=['','[Research questions](../H2H3.md) · [All cells](grid.csv) · [Seed-level effects](paired.csv) · [Physical A versus B, including uniform controls](physical.csv)']
    (root/'README.md').write_text('\n'.join(doc)+'\n')
    print('\n'.join(doc[:18]+doc[-10:]))
    print('Best minimum',max(grid,key=lambda r:r['minimum_advantage']))
    print('Consistent flips',[(r['lookup_noise'],r['addition_noise']) for r in grid if r['seeds_both_flip']==3])
if __name__=='__main__':
    tables(summarize(read()))
