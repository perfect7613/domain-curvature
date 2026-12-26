"""Offline audit of both experiments, the task splits and activation interventions."""
from pathlib import Path
import csv, json, hashlib, math
from grouped import grouped
from data import corpus
from export_pairs import render

def verify(manifest):
    for entry in Path(manifest).read_text().splitlines():
        sha,path=entry.split()
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha,path

def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

verify('SHA256SUMS')
verify('sweep/sha256.txt')
assert list(corpus())==read('dataset/examples.jsonl')
all_rows=list(grouped())
for s in ('lookup','sum_train','sum_test'):
    assert read('grouped/'+s+'.jsonl')==[r for r in all_rows if r['split']==s]
for s in ('train','test'):
    assert read('text_pairs/'+s+'.jsonl')==[render(r) for r in all_rows if (r['split']=='sum_test')==(s=='test')]
train_pairs={tuple(sorted((r['a'],r['b']))) for r in all_rows if r['split']=='sum_train'}
test_pairs={tuple(sorted((r['a'],r['b']))) for r in all_rows if r['split']=='sum_test'}
assert not train_pairs & test_pairs and len(test_pairs)==471
expected={(p,s,m) for p in (0.,.4,.8,1.6) for s in (1,2,3)
          for m in (['plain'] if p==0 else ['oracle','reverse'])}
for path in Path('sweep').glob('*/*.json'):
    u=json.loads(path.read_text())
    expected.remove((u['config']['sigma'],u['seed'],u['mode']))
    assert u['gpu']=='NVIDIA H100 NVL' and u['params']==20556802
    assert u['curve'][-1][0]==1000
    for t in u['metrics'].values():
        assert 0<t['patch_pairs']<=896 and 0<=t['accuracy']<=1
        combos={(p,s,f) for p in ['all','last'] for s in 'AB' for f in [.25,.5,.75,1]}
        for z in t['interventions']:
            combos.remove((z['position'],z['half'],z['fraction']))
            assert 0<=z['donor_rate']<=1 and 0<=z['recipient_rate']<=1
            assert z['donor_rate']+z['recipient_rate']<=1+1e-6
            assert math.isfinite(z['donor_logp_change']) and math.isfinite(z['recipient_logp_change'])
            if z['position']=='all' and z['fraction']==1:
                assert abs(z['donor_rate']-t[z['half']]['patch'])<1e-6
        assert not combos
assert not expected
for filename,n in [('accuracy',63),('paired',216),('interventions',1008)]:
    with open('sweep/'+filename+'.csv') as f:
        assert len(list(csv.DictReader(f)))==n
print('Verified pilot and sweep checksums, splits, 21 follow-up runs and 1,008 intervention summaries.')
