"""Recreate the two-task maps from the aggregate grid using only Python."""
import csv
from pathlib import Path
root=Path('factorial')
grid={(float(r['lookup_noise']),float(r['addition_noise'])):r for r in csv.DictReader((root/'grid.csv').open())}
levels=[.4,.8,1.2,1.6]
def plot(field,title,scale,file):
    items=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 550" role="img" aria-labelledby="title">',
           f'<title id="title">{title}</title>','<rect width="960" height="550" rx="12" fill="#f8f8f4"/>']
    def text(x,y,content,size=15,fill='#182c38',anchor='start',weight=400):
        items.append(f'<text x="{x}" y="{y}" font-size="{size}" font-family="Arial, sans-serif" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}">{content}</text>')
    text(30,42,title,24,weight=600)
    text(30,71,'Rows set noise on lookup prompts. Columns set noise on addition prompts. Each cell averages three paired seeds.',15)
    for index,(task,label) in enumerate([('lookup','Lookup'),('sum_test','Held-out addition')]):
        x0=90+465*index
        text(x0,117,label,21,weight=600)
        for i,q in enumerate(levels):
            text(x0+43+i*88,153,str(q),16,anchor='middle')
            text(x0-15,205+i*75,str(q),16,anchor='end')
        for i,f in enumerate(levels):
            for j,a in enumerate(levels):
                val=float(grid[f,a][task+'_'+field])
                x,y=x0+88*j,163+75*i
                rgb=(0,93,99) if val>=0 else (151,58,34)
                amount=min(1,abs(val)/scale)**.7
                color='#'+''.join(f'{round(238*(1-amount)+v*amount):02x}' for v in rgb)
                edge='stroke="#0c1f36" stroke-width="3"' if (f,a)==(.8,1.6) else ''
                items.append(f'<rect x="{x}" y="{y}" width="84" height="71" rx="4" fill="{color}" {edge}/>')
                text(x+42,y+42,f'{val:+.1f}',18,'#ffffff' if amount>.62 else '#13242d','middle',600)
    text(30,497,'Positive values favor the half that received less noise for that task. The outline marks the prespecified pair (0.8, 1.6).',15)
    text(30,525,'Units: percentage points. The two panels use the same color scale.',14,'#48626b')
    items.append('</svg>')
    (root/file).write_text('\n'.join(items))
plot('swap','Which half wins when two prompts disagree?',100,'swaps.svg')
plot('fisher','How does predictive Fisher sensitivity differ between halves?',100,'fisher.svg')
