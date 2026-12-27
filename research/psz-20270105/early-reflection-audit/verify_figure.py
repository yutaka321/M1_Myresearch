"""Independently aggregate the archived series/blocks, render the observed misses."""
from pathlib import Path
import csv, math
D=Path(__file__).parent/'results'
def read(f):
    with (D/f).open() as h:return list(csv.DictReader(h))
rows,means,blocks,counts=map(read,('paired.csv','means.csv','budget.csv','counts.csv'))
assert len(rows)==32 and len(means)==8 and len(blocks)==1920 and len(counts)==4
for m in means:
    group=[v for v in rows if all(v[k]==m[k] for k in ('scenario','arm','loc'))]
    assert len(group)==4
    for k in m.keys()-{'scenario','arm','loc'}:
        assert math.isclose(sum(float(v[k]) for v in group)/4,float(m[k]),abs_tol=1e-13)
for c in counts:
    group=[v for v in blocks if v['scenario']==c['scenario'] and v['arm']==c['arm']]
    assert len(group)==480 and len({(v['person'],v['part'],v['block']) for v in group})==480
    t=[float(v['true_remaining'])<-1e-13 for v in group]; p=[float(v['pred_remaining'])<-1e-13 for v in group]
    assert (sum(p),sum(t),sum(x and not y for x,y in zip(t,p)))==tuple(int(c[k]) for k in ('estimated','truth','missed'))
    if c['arm']=='matched':assert all(x==y for x,y in zip(t,p))
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 260" role="img"><title>Physical dark-budget overruns missed by the controller</title><rect width="680" height="260" fill="white"/><g font-family="sans-serif" fill="#142c45"><text x="20" y="28" font-size="19">Missed cumulative dark-budget overruns</text><text x="20" y="52" font-size="13">2 development speakers × 2 sequences; 480 blocks per bar; simulated 1 ms / +0.25 reflection</text>']
for i,c in enumerate(counts):
    v=int(c['missed']);y=74+i*37
    svg.append(f'<text x="12" y="{y+16}" font-size="14">{c["scenario"]} / {c["arm"]}</text><rect x="170" y="{y}" width="{v*45}" height="21" fill="#28799c"/><text x="{178+45*v}" y="{y+16}" font-size="14">{v}</text>')
svg+=['<path d="M170 217h405" stroke="#415464"/>']
for i in range(0,9,2):svg.append(f'<text x="{170+45*i}" y="237" font-size="12">{i}</text>')
svg+=['<text x="370" y="254" font-size="12">missed blocks (count)</text></g></svg>']
(D/'misses.svg').write_text('\n'.join(svg)+'\n')
print('OK: 32 series-location-arm rows, 8 means, 4 count groups, 1920 unique arm/block rows')

