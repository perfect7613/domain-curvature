"""Derived split that withholds reverse addition pairs together."""
from data import corpus
import random, json, hashlib
from pathlib import Path

def grouped():
    rng=random.Random(3407)
    off=[(a,b) for a in range(97) for b in range(a+1,97)]
    hold=set(rng.sample(off,470))
    diag=rng.randrange(97)
    hold.add((diag,diag))
    for r in corpus():
        key=tuple(sorted((r['a'],r['b'])))
        if r['split']!='lookup':
            r['split']='sum_test' if key in hold else 'sum_train'
        yield r

if __name__=='__main__':
    rows=list(grouped())
    out=Path('grouped')
    out.mkdir(exist_ok=True)
    keys={}
    manifest={}
    for split,n in [('lookup',2000),('sum_train',8468),('sum_test',941)]:
        subset=[r for r in rows if r['split']==split]
        assert len(subset)==len({tuple(r['prompt']) for r in subset})==n
        for r in subset:
            a,b=r['a'],r['b']
            assert r['prompt']==[97+int(split!='lookup'),99,a//10,a%10,100,b//10,b%10,101]
            assert 0<=r['answer']<97
            if split!='lookup': assert r['answer']==(a+b)%97
        keys[split]={tuple(sorted((r['a'],r['b']))) for r in subset}
        path=out/(split+'.jsonl')
        path.write_text(''.join(json.dumps(r)+'\n' for r in subset))
        manifest[split]=dict(count=n,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert keys['sum_train'].isdisjoint(keys['sum_test'])
    assert len(keys['sum_train']|keys['sum_test'])==4753
    assert [r for r in rows if r['split']=='lookup']==[r for r in corpus() if r['split']=='lookup']
    seen={(r['a'],r['b']) for r in corpus() if r['split']=='sum_train'}
    manifest['original_test_with_reverse_seen']=sum((r['b'],r['a']) in seen for r in corpus() if r['split']=='sum_test')
    manifest['grouped_test_with_reverse_seen']=0
    (out/'audit.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest)
