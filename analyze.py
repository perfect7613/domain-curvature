"""Regenerate tables from the archived run records (standard library only)."""
import json,csv,statistics as st
from pathlib import Path

modes='plain uniform shuffle oracle reverse router'.split()
tasks='lookup sum_train sum_test'.split()
records=[json.loads(f.read_text()) for f in Path('results').glob('*.json')]
runs={(r['mode'],r['seed']):r for r in records}
assert len(records)==len(runs)==18
seeds=[1,2,3]
def summarize(r,t):
    m=r['metrics'][t]
    a,b=m['A'],m['B']
    return dict(mode=r['mode'],seed=r['seed'],task=t,clean=100*m['accuracy'],
        remove_A=100*a['ablated'],remove_B=100*b['ablated'],
        gap=100*(b['ablated']-a['ablated']),patch_A=100*a['patch'],patch_B=100*b['patch'],
        patch_gap=100*(a['patch']-b['patch']),pairs=m['patch_pairs'],
        fisher_A_share=100*a['fisher']/(a['fisher']+b['fisher']),
        variance_A=a['variance'],variance_B=b['variance'],
        router_A=100*m['route_A'] if r['mode']=='router' else None)
rows=[summarize(runs[m,s],t) for m in modes for s in seeds for t in tasks]
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
save('per_task',rows)
def val(m,s,t,k):
    return summarize(runs[m,s],t)[k]
def avg(m,t,k):
    return st.mean(val(m,s,t,k) for s in seeds)
contrasts=[]
for s in seeds:
    for t in tasks:
        def effect(k):
            return (val('oracle',s,t,k)-val('reverse',s,t,k))/2
        contrasts.append(dict(seed=s,task=t,ablation=effect('gap'),patch=effect('patch_gap'),
                    fisher_share_difference=effect('fisher_A_share')*2))
save('reversal',contrasts)
doc=['# Results','', 'All percentages are unweighted means over three training seeds. Each evaluation samples 896 prompts without replacement per task, paired across conditions for each seed. A and B refer to coordinates, even in the reversed condition.','']
for t in tasks:
    doc.extend(['## '+t,'','| Condition | Clean % | Remove A % | Remove B % | Patch A % | Patch B % | Fisher share A % |',
                '|---|---:|---:|---:|---:|---:|---:|'])
    for m in modes:
        doc.append('| '+m+' | '+' | '.join(f'{avg(m,t,k):.2f}' for k in ['clean','remove_A','remove_B','patch_A','patch_B','fisher_A_share'])+' |')
    doc.append('')
doc.extend(['## Paired assignment effects','','In percentage points. Positive means greater causal dependence on the assigned half. Each task effect is half the difference between the A-minus-B damage (or patch success) in the two assignments, sign flipped for sums. The primary score averages the lookup and unseen sum ablation columns.','',
 '| Seed | Lookup ablation | Unseen sum ablation | Primary score | Seen sum ablation | Lookup patch | Unseen sum patch |',
 '|---|---:|---:|---:|---:|---:|---:|'])
scores=[]
for seed in seeds:
    a,b,c=[r for r in contrasts if r['seed']==seed]
    scores.append([a['ablation'],-c['ablation'],(a['ablation']-c['ablation'])/2,-b['ablation'],a['patch'],-c['patch']])
for s,rr in zip(seeds+['Mean'],scores+[[st.mean(x) for x in zip(*scores)]]):
    doc.append('| '+str(s)+' | '+' | '.join(f'{v:+.3f}' for v in rr)+' |')
doc.extend(['','Raw signed A-preference contrasts are in reversal.csv. See per_task.csv for exact rates, patch denominators, routing and variance. Patch success is conditional on both original predictions being correct and the two answers differing. Clean inference bypasses the router.'])
Path('RESULTS.md').write_text('\n'.join(doc)+'\n')
print('\n'.join(doc))
print('Total run seconds',sum(r['seconds'] for r in records))
