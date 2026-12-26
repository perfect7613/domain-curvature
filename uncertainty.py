"""Secondary review checks. Replicates are paired training seeds, never prompt rows."""
from statistics import mean,stdev
from math import sqrt
from itertools import product
from summarize_grid import root,read,delta,tasks,seeds,primary,levels,save

def interval(xs):
    assert len(xs)==3
    avg=mean(xs)
    half=4.302652729696142*stdev(xs)/sqrt(3) # t(.975, 2)
    return dict(seed4=xs[0],seed5=xs[1],seed6=xs[2],mean=avg,low=avg-half,high=avg+half)

def audit(runs,pilot=False):
    records=[]
    for f,a in ([primary] if pilot else product(levels,levels)):
        for task in tasks:
            sign=1 if task=='lookup' else -1
            def pair(s):
                return [runs[f,a,s,k]['metrics'][task] for k in ['oracle','reverse']]
            for name in ['swap','removal','fisher','loss']:
                orig,rev=zip(*[[sign*delta(x)[name],-sign*delta(y)[name]] for x,y in map(pair,seeds)])
                records.append(dict(lookup=f,addition=a,task=task,metric=name,
                    **interval([(x+y)/2 for x,y in zip(orig,rev)]),
                    both_sign_count=sum(x>0 and y>0 for x,y in zip(orig,rev))))
    def add(t,m,v):
        records.append(dict(lookup=.8,addition=1.6,task=t,metric=m,**interval(v),both_sign_count=''))
    for t in tasks:
        def get(s,arm): return runs[primary+(s,arm)]['metrics'][t]
        for m in ['swap','removal','fisher']:
            add(t,'uniform_A_minus_B_'+m,[delta(get(s,'uniform'))[m] for s in seeds])
        add(t,'clean_minus_uniform',[100*(mean(get(s,k)['accuracy'] for k in ['oracle','reverse'])-get(s,'uniform')['accuracy']) for s in seeds])
        if not pilot:
            sign=1 if t=='lookup' else -1
            def d(s,v):
                return sign*(delta(runs[v,v,s,'oracle']['metrics'][t])['swap']-delta(runs[v,v,s,'reverse']['metrics'][t])['swap'])/2
            add(t,'diagonal_change',[d(s,1.6)-d(s,.8) for s in seeds])
    lines=['# Uncertainty across training seeds','',
           'These descriptive 95% t intervals use three paired seed estimates (2 degrees of freedom). They assume independent seeds and approximately normal seed effects, assumptions we cannot check reliably with three observations. They exclude uncertainty from choosing the split, task, architecture or evaluation method. Intervals are pointwise and do not correct for searching the grid.','',
           'The first four rows for each task use the prespecified 0.8 lookup and 1.6 addition condition. Positive effects favor the assigned half. The uniform control has no assigned half and reports physical A minus B. Diagonal change compares (1.6,1.6) against (0.8,0.8). Loss uses nats. Other measures use percentage points.','',
           '| Task | Measure | Seed 4 | Seed 5 | Seed 6 | Mean | 95% interval |','|---|---|---:|---:|---:|---:|---|']
    for r in records:
        if (r['lookup'],r['addition'])!=primary:continue
        n=5 if r['metric']=='loss' else 3
        lines.append('| '+r['task']+' | '+r['metric']+' | '+' | '.join(f'{r[k]:+.{n}f}' for k in ['seed4','seed5','seed6','mean'])+f" | [{r['low']:+.{n}f}, {r['high']:+.{n}f}] |")
    if not pilot:
        save('intervals.csv',records)
        (root/'uncertainty.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[8:]))
if __name__=='__main__': audit(read())
