"""Independent aggregation of measured held points and balances."""
from pathlib import Path
import csv,statistics as st,gzip
D=Path(__file__).resolve().parent
read=lambda fp:list(csv.DictReader(fp))
with (D/'results/quality.csv').open() as fp:q=read(fp)
with (D/'results/points.csv').open() as fp:p=read(fp)
with (D/'results/blocks.csv').open() as fp:b=read(fp)
with gzip.open(D.parent/'arrival-frozen-speech/results/blocks.csv.gz','rt') as fp:
    c=[r for r in read(fp) if (r['person'],r['level'],r['arm'])==('0','down','reserve')]
assert len(b)==len(c)==240 and len(q)==4 and len(p)==16
assert max(float(r['check']) for r in b)<1e-9 and min(float(r['min_denominator']) for r in b)>0
held=[r for r in q if r['loc']=='held']
assert len(held)==2 and len({r['target_sha256'] for r in held})==len({r['source_sha256'] for r in held})==1
for k in ('pesq_nb','sdr','si'):
    assert abs(float(held[0][k])-st.mean(float(r[k]) for r in p if r['loc']=='held'))<1e-10
over=[sum(float(r[k])< -1e-13 for r in t) for t,k in ((b,'dark_remaining'),(c,'remaining'))]
rows=[dict(method=r['arm'],over=n,blocks=240,**{k:r[k] for k in ('pesq_nb','sdr','si','all_ac','all_dz','output','peak')}) for r,n in zip(held,over)]
with (D/'results/paired.csv').open('w') as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
plot=['<svg xmlns="http://www.w3.org/2000/svg" width="665" height="170"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#203248"><text x="12" y="25">True cumulative dark overruns: one normal-level development recording</text>']
for i,r in enumerate(rows):
 y=52+40*i; n=r['over'];plot.append(f'<text x="12" y="{y+12}">{r["method"]}</text><rect x="120" y="{y}" width="{2*n}" height="16" fill="#376484"/><text x="{125+2*n}" y="{y+12}">{n}</text>')
plot.append('<path d="M120 128h480" stroke="black"/><text x="120" y="151">0</text><text x="220" y="151">Count of 32 ms blocks (total 240)</text><text x="580" y="151">240</text></g></svg>')
(D/'results/comparison.svg').write_text('\n'.join(plot))
print(rows)
