"""Render the paired effects with only Python's standard library."""
from pathlib import Path
from statistics import mean
import csv
root=Path('sweep')
rows=list(csv.DictReader((root/'paired.csv').open()))
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 420" role="img" aria-labelledby="title desc">',
     '<title id="title">Donor answer preference at each noise level</title>',
     '<desc id="desc">For lookup and addition, lines show mean differences between patching the assigned and opposite halves. Dots show individual training seeds.</desc>',
     '<rect width="900" height="420" rx="12" fill="#fbfaf7"/>']
def label(x,y,t,size=14,color='#243345',anchor='start',weight=400):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-family="Arial,sans-serif" font-weight="{weight}" text-anchor="{anchor}">{t}</text>')
def line(x,y,x2,y2,c,w=1):
    svg.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>')
label(30,35,'Which half determines the answer when the prompts disagree?',23,weight=600)
label(30,62,'Donor answer rate after a full swap, quieter half minus noisier half (percentage points)',16)
colors=['#087065','#a4411a']
for j,(title,task) in enumerate([('Lookup','lookup'),('Held-out addition','sum_test')]):
    x0=80+435*j
    label(x0,100,title,17,weight=600)
    def y(v): return 264-v*1.48
    for k in (100,50,0,-50):
        line(x0,y(k),x0+326,y(k),'#69717b' if k==0 else '#dededa')
        label(x0-10,y(k)+5,str(k),13,anchor='end')
    for idx,pos in enumerate(['all','last']):
        previous=None
        for i,noise in enumerate(['0.4','0.8','1.6']):
            x=x0+38+i*125
            a=[float(r['donor_pp']) for r in rows if r['task']==task and r['sigma']==noise and r['position']==pos and float(r['fraction'])==1]
            assert len(a)==3 and min(a)>=-58
            if previous: line(*previous,x,y(mean(a)),colors[idx],2.5)
            previous=(x,y(mean(a)))
            for s,v in enumerate(a):
                svg.append(f'<circle cx="{x+(s-1)*6}" cy="{y(v)}" r="3.5" fill="{colors[idx]}" opacity=".75"/>')
            if not idx: label(x,367,noise,14,anchor='middle')
label(30,399,'Noise multiplier on horizontal axis. Dots show three seeds. Lines show means.',13)
for i,t in enumerate(['All positions','Last position']):
    x=570+155*i
    line(x,395,x+22,395,colors[i],3)
    label(x+29,399,t,13)
svg.append('</svg>')
(root/'patches.svg').write_text('\n'.join(svg))
