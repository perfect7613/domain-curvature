"""Generate followup summary tables from metric snapshots, with seed as unit."""
import csv,json,statistics as st
from pathlib import Path

root=Path(__file__).parent
arms={}
for path in sorted((root/'raw').glob('*.json')):
    obj=json.loads(path.read_text())
    if 'history' in obj:
        arms.setdefault(obj['arm'],{})[obj['seed']]=obj

def write(name,header,rows):
    with (root/name).open('w') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)

def mean(x):
    return float(format(st.mean(x),".8g")) if x else None

def ci(x):
    if len(x)!=5: return [None,None]
    d=2.77645*st.stdev(x)/5**.5
    return [float(format(st.mean(x)-d,".8g")),float(format(st.mean(x)+d,".8g"))]

def contrast(r,k):
    if k=='swap':
        a,b=r['A']['donor'],r['B']['donor']
        return None if a is None or b is None else 100*(a-b)
    if k=='removal':return 100*(r['B']['removed_acc']-r['A']['removed_acc'])
    if k=='trace':return r['A']['hessian']-r['B']['hessian']
    return r['accuracy']*100

def dynamics():
    for arm,runs in arms.items():
        for step in ['100','250','500','750','1000']:
            for task in ('lookup','sum_test'):
                for metric in ('accuracy','swap','removal','trace'):
                    vals=[contrast(r['history'][step][task],metric) for r in runs.values()]
                    vals=[v for v in vals if v is not None]
                    yield [arm,step,task,metric,len(vals),mean(vals),*ci(vals)]
write('dynamics.csv',['arm','step','task','metric_A_minus_B_except_accuracy','n','mean','low','high'],dynamics())

def localization():
    for arm,runs in arms.items():
        for method in ('random','assigned','gradient','fisher','hvp','pca','ridge'):
            for k in ('8','16','32','64','128','256'):
                if method=='ridge' and int(k)>64: continue
                def delta(r,task,i):
                    t=r['localization'][task]
                    return (t[method][k][i]-t['clean'][i])*(1 if i==0 else -100)
                for i,name in enumerate(('loss_increase','accuracy_drop_pp')):
                    a,b=([delta(r,t,i) for r in runs.values()] for t in ('facts','math'))
                    diff=[x-y for x,y in zip(a,b)]
                    yield [arm,method,k,name,len(a),mean(a),mean(b),mean(diff),*ci(diff)]
write('localization.csv',['arm','method','rank','metric','n','facts','arithmetic','difference','low','high'],localization())

def paired():
    for a,b in [('oracle','reverse'),('flip','back'),('oracle','uniform'),('mixed','oracle'),('direct','plain')]:
        for step in ('500','750','1000'):
            for task in ('lookup','sum_test'):
                for key in ('swap','removal','trace','accuracy'):
                    diffs=[]
                    for seed in sorted(arms.get(a,{}).keys() & arms.get(b,{}).keys()):
                        x,y=[contrast(arms[mode][seed]['history'][step][task],key) for mode in (a,b)]
                        if x is None or y is None: continue
                        scale=(1 if task=='lookup' else -1) if key!='accuracy' else 1
                        if b in ('reverse','back') and key!='accuracy':scale*=.5
                        diffs.append(scale*(x-y))
                    if diffs:yield [a,b,step,task,key,len(diffs),mean(diffs),*ci(diffs),sum(v>0 for v in diffs)]
write('paired.csv',['arm','comparison','step','task','metric','n','mean','low','high','positive'],paired())
