"""Analyze the grouped experiment using standard Python. Positive effects favor the assigned half."""
import json, csv, statistics, math
from pathlib import Path

root=Path("sweep")
runs={}
for path in root.glob('*/*.json'):
    row=json.loads(path.read_text())
    key=(row['config']['sigma'],row['seed'],row['mode'])
    assert key not in runs and row['curve'][-1][0]==1000
    runs[key]=row
assert len(runs)==21
doses=[.4,.8,1.6]
seeds=[1,2,3]
tasks=['lookup','sum_test','sum_train']
mean=statistics.mean
def write(name,rows):
    with (root/name).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
raw=[]
summary=[]
for (sigma,seed,mode),run in sorted(runs.items()):
    for task in tasks:
        m=run['metrics'][task]
        assert len(m['interventions'])==16 and m['patch_pairs']>0
        for row in m['interventions']:
            raw.append(dict(sigma=sigma,seed=seed,mode=mode,task=task,clean=m['accuracy'],pairs=m['patch_pairs'],**row))
        summary.append(dict(sigma=sigma,seed=seed,mode=mode,task=task,accuracy=m['accuracy'],loss=m['loss'],
                       remove_A=m['A']['ablated'],remove_B=m['B']['ablated'],loss_A=m['A']['ablated_loss'],
                       loss_B=m['B']['ablated_loss'],fisher_A=m['A']['fisher'],fisher_B=m['B']['fisher']))
write('interventions.csv',raw)
write('accuracy.csv',summary)
def contrast(sigma,seed,task,pos,frac):
    rows=[x for x in raw if (x['sigma'],x['seed'],x['task'],x['position'],x['fraction'])==(sigma,seed,task,pos,frac)]
    assert len(rows)==4
    def sign(r):
        assigned_A=(r['mode']=='oracle')==(task=='lookup')
        return 1 if assigned_A==(r['half']=='A') else -1
    def diff(k):
        return sum(sign(x)*x[k] for x in rows)/2
    def remove(k):
        return sum(sign(x)*runs[sigma,seed,x['mode']]['metrics'][task][x['half']][k] for x in rows)/2
    return dict(sigma=sigma,seed=seed,task=task,position=pos,fraction=frac,
                clean_pct=100*mean(x['clean'] for x in rows),donor_pp=100*diff('donor_rate'),
                donor_logp=diff('donor_logp_change'),recipient_logp=diff('recipient_logp_change'),
                remove_damage_pp=-100*remove('ablated'),remove_loss=remove('ablated_loss'))
effects=[contrast(d,s,t,p,f) for d in doses for s in seeds for t in tasks
         for p in ['all','last'] for f in [.25,.5,.75,1.]]
write('paired.csv',effects)
def avg(d,t,k='donor_pp',p='all',f=1.):
    return mean(r[k] for r in effects if (r['sigma'],r['task'],r['position'],r['fraction'])==(d,t,p,f))
lines=['# Grouped addition and partial activation swaps','',
       'Each row averages three paired seeds. The final four swap columns show how often the donor answer won in the quieter half minus the noisier half, in percentage points. Positive numbers favor the assigned half. Last uses a full swap at the final prompt position only.','',
       '| Task | Noise | Clean % | Removal damage (pp) | All 25% | All 50% | All 75% | All 100% | Last |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
lines[2]=lines[2].replace('final four','final five')
for t in tasks:
    for d in doses:
        vals=[avg(d,t,'clean_pct'),avg(d,t,'remove_damage_pp')]+[avg(d,t,f=f) for f in [.25,.5,.75,1.]]+[avg(d,t,p='last')]
        lines.append(f'| {t} | {d} | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
lines+=['','## Change from 0.4 to 1.6 at full strength across all positions','',
        '| Task | Seed 1 | Seed 2 | Seed 3 | Mean change (pp) |','|---|---:|---:|---:|---:|']
for t in tasks:
    a=[contrast(1.6,s,t,'all',1.)['donor_pp']-contrast(.4,s,t,'all',1.)['donor_pp'] for s in seeds]
    lines.append('| '+t+' | '+' | '.join(f'{v:+.3f}' for v in a+[mean(a)])+' |')
lines+=['','## Confidence and removal','',
        'The log probability columns measure the difference between patching the quieter and noisier halves. A negative recipient value means the original answer lost more confidence when swapping the quieter half. Removal loss is the extra cross-entropy from replacing the quieter half with its mean compared with replacing the noisier one. All values are in nats.','',
        '| Task | Noise | Donor log probability | Recipient log probability | Removal loss |','|---|---:|---:|---:|---:|']
for t in tasks:
    for d in doses:
        lines.append(f'| {t} | {d} | '+' | '.join(f'{avg(d,t,k):+.5f}' for k in ['donor_logp','recipient_logp','remove_loss'])+' |')
lines+=['','## Clean accuracy without noise','']
for t in tasks:
    lines.append(f"* {t} scored {mean(runs[0,s,'plain']['metrics'][t]['accuracy'] for s in seeds)*100:.3f}%.")
lines+=['','[Protocol](../SWEEP.md) · [All swaps](interventions.csv) · [Accuracy and loss](accuracy.csv) · [Seed contrasts](paired.csv)']
(root/'README.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
print('total seconds',sum(r['seconds'] for r in runs.values()))
