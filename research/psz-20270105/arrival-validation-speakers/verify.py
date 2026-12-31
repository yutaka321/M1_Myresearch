from pathlib import Path
import csv,gzip,statistics as st
D=Path(__file__).resolve().parent/'results'
def rows(name):
 p=D/name
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(csv.DictReader(f))
b=rows('blocks.csv.gz');q=rows('quality.csv');s=rows('summary.csv')
assert len(b)==2880 and len(q)==24 and len(s)==6
plot=['<svg xmlns="http://www.w3.org/2000/svg" width="740" height="330"><rect width="100%" height="100%" fill="white"/><g fill="#193249" font-family="sans-serif"><text x="12" y="25">Preassigned validation speakers, 8 kHz, -0.125 echo at 1 ms</text><text x="12" y="47">Blue: true cumulative overruns; orange: scaled blocks (per 480)</text>']
for i,x in enumerate(s):
 lev=x['level'];arm=x['arm']; sub=[v for v in b if (v['level'],v['arm'])==(lev,arm)];quality=[v for v in q if (v['level'],v['arm'],v['loc'])==(lev,arm,'held')];assert len(sub)==480 and len(quality)==2
 assert sum(float(v['remaining']) < -1e-13 for v in sub)==int(x['over'])
 assert sum(float(v['scale'])<1-1e-12 for v in sub)==int(x['scaled'])
 assert all(abs(st.mean(float(v[k]) for v in quality)-float(x[k]))<1e-10 for k in ('pesq_nb','sdr','si','all_ac'))
 y=74+34*i;plot.append(f'<text x="12" y="{y+10}">{lev} / {arm}</text>')
 for j,(k,c) in enumerate([('over','#184a73'),('scaled','#da8227')]):
  n=int(x[k]);plot.append(f'<rect x="160" y="{y+12*j}" width="{n}" height="9" fill="{c}"/><text x="{166+n}" y="{y+8+12*j}" font-size="11">{n}</text>')
for lev in ('down','quiet'):
 for who in ('2','3'):
  ref,v=[next(x for x in q if (x['person'],x['level'],x['arm'],x['loc'])==(who,lev,a,'held')) for a in ('interval','reserve')]
  print(who,lev,'reserve minus interval PESQ / SDR',*[round(float(v[k])-float(ref[k]),7) for k in ('pesq_nb','sdr')])
plot.append('<path d="M160 290h480" stroke="black"/><text x="155" y="313">0</text><text x="330" y="313">Count of 32 ms blocks</text><text x="625" y="313">480</text></g></svg>');(D/'comparison.svg').write_text('\n'.join(plot))
