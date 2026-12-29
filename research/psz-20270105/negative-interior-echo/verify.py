from pathlib import Path
import csv,gzip,statistics as st
from xml.sax.saxutils import escape
d=Path(__file__).resolve().parent/'results'
q=list(csv.DictReader((d/'quality.csv').open()))
with gzip.open(d/'blocks.csv.gz','rt') as fh: b=list(csv.DictReader(fh))
assert len(q)==24 and len(b)==2880
rows=[]
for lev in ('down','quiet'):
    for arm in ('direct','both','interval'):
        ix=[v for v in b if (v['level'],v['arm'])==(lev,arm)]
        assert len(ix)==480
        qq=[v for v in q if (v['level'],v['arm'],v['loc'])==(lev,arm,'held')]
        assert len(qq)==2
        rej=[min(int(v['block']) for v in ix if v['person']==str(j) and float(v['lo'])>-.25 and float(v['hi'])<.25) for j in (0,1)]
        rows.append(dict(level=lev,arm=arm,blocks=len(ix),overs=sum(float(v['true_remaining'])< -1e-13 for v in ix),scales=sum(float(v['scale'])<1-1e-12 for v in ix),both_signs_excluded_after_ms=32*(1+max(rej)),**{k:st.mean(float(v[k]) for v in qq) for k in ('pesq_nb','sdr','si','all_ac','all_dz','output','peak')}))
with (d/'summary.csv').open('w') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Only intervention counts use a common linear count axis; PESQ/SDR stay in the table.
a=['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="325" viewBox="0 0 820 325"><rect width="100%" height="100%" fill="white"/>','<g font-family="sans-serif" fill="#17212b"><text x="20" y="27" font-size="18">Extra drive suppression: 1 ms echo, actual -0.125, development speech</text>']
for i,r in enumerate(rows):
    y=62+36*i;n=r['scales'];a+= [f'<text x="18" y="{y}">{r["level"]} / {r["arm"]}</text><rect x="165" y="{y-13}" width="{n}" height="14" fill="#326879"/><text x="{173+n}" y="{y}">{n}</text>']
a+=['<path d="M165 265h480" stroke="black"/><text x="165" y="285">0</text><text x="618" y="285">480</text><text x="185" y="310">Number of 32 ms blocks with extra suppression, per 480</text></g></svg>']
(d/'comparison.svg').write_text('\n'.join(a))
print((d/'summary.csv').read_text())
for person in ('0','1'):
    v=[r for r in b if r['level']=='quiet' and r['arm']=='interval' and r['person']==person and float(r['true_remaining']) < -1e-13]
    print('quiet interval, person', person, 'overs',len(v),'zero current scale',sum(float(r['scale'])==0 for r in v),'post movement',sum(int(r['block'])>=60 for r in v))
