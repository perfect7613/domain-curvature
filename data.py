"""Fixed synthetic corpus. Numbers below 97 are also the possible answer tokens."""
import random, json, pathlib

def corpus():
    r=random.Random(2027)
    facts=r.sample(range(97**2),2000)
    sums=list(range(97**2))
    r.shuffle(sums)
    for split,keys in [('lookup',facts),('sum_train',sums[941:]),('sum_test',sums[:941])]:
        for k in keys:
            a,b=divmod(k,97)
            d=int(split!='lookup')
            # matched format, different relation symbol. Each (a,b) is a person ID for lookup.
            prompt=[97+d,99,a//10,a%10,100,b//10,b%10,101]
            yield dict(split=split,a=a,b=b,prompt=prompt,answer=(a+b)%97 if d else r.randrange(97))

if __name__=='__main__':
    p=pathlib.Path('dataset')
    p.mkdir(exist_ok=True)
    with (p/'examples.jsonl').open('w') as f:
        for row in corpus():
            print(json.dumps(row),file=f)
