import csv
from pathlib import Path
d=Path(__file__).resolve().parent/'results'
with (d/'screen.csv').open() as f: r=list(csv.DictReader(f))
names=['true_over','nominal_missed','guard_missed','guard_false_alarm']; labs=['Actual overrun','Missed: nominal','Missed: guard','Excess guard flags']
cols=['#176778','#dd7e33']
s=['<svg xmlns="http://www.w3.org/2000/svg" width="580" height="245" viewBox="0 0 580 245"><rect width="580" height="245" fill="white"/><g font-family="sans-serif" fill="#18252b"><text x="12" y="22" font-size="17">Offline prefix screen, unchanged speech</text><text x="12" y="41" font-size="12">Before movement: 120 blocks per level (two tracks, 32 ms per block)</text>']
mx=max(sum(int(v[k]) for v in r if v['level']==l) for k in names for l in ('down','quiet'))
for i,k in enumerate(names):
    y=66+38*i;s.append(f'<text x="12" y="{y+11}" font-size="13">{labs[i]}</text>')
    for j,l in enumerate(('down','quiet')):
        n=sum(int(v[k]) for v in r if v['level']==l);w=n*320/max(mx,1)
        s.append(f'<rect x="150" y="{y+j*12}" width="{w}" height="10" fill="{cols[j]}"/><text x="{155+w}" y="{y+j*12+9}" font-size="11">{n}</text>')
s+=['<text x="12" y="229" font-size="13">Teal: normal   /   Orange: quiet     |     Horizontal scale: block count</text></g></svg>']
(d/'screen.svg').write_text(''.join(s)+'\n')
