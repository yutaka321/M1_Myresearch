"""From a fresh paired short.csv + blocks.csv, collect time-resolved evidence."""
from pathlib import Path
import csv,itertools,sys,math
from xml.sax.saxutils import escape
D=Path(sys.argv[1]); rows=list(csv.DictReader((D/'blocks.csv').open()));summary=list(csv.DictReader((D/'short.csv').open()))
assert len(rows)==612 and len(summary)==4
assert all(math.isfinite(float(v)) for r in rows for k,v in r.items() if k!='arm')
result=[]
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 210"><rect width="700" height="210" fill="white"/><g font-family="sans-serif" fill="#172535"><text x="14" y="23">When does the arrival reserve change the loudspeaker drive?</text>']
for i,r in enumerate(summary):
    s=[z for z in rows if z['fs']==r['fs'] and z['arm']==r['arm']]
    assert [int(z['block']) for z in s]==list(range(153))
    assert sum(float(z['true_balance']) < -1e-13 for z in s)==int(r['over'])
    assert sum(float(z['scale']) < 1-1e-12 for z in s)==int(r['scaled'])
    y=52+32*i
    svg += [f'<text x="14" y="{y+5}">{r["fs"]} Hz {r["arm"]}</text>',f'<path d="M175 {y}h480" stroke="#d1dbe5" stroke-width="3"/>']
    for z in s:
        x=175+480*int(z['block'])/153
        if float(z['scale'])<1-1e-12:svg.append(f'<rect x="{x}" y="{y-3}" height="6" width="3" fill="#167452"/>')
        if float(z['true_balance'])< -1e-13:svg.append(f'<circle cx="{x}" cy="{y-7}" r="3" fill="#b54234"/>')
    for a,b in [(0,60),(60,65),(65,153)]:
        u=s[a:b];result.append([r['fs'],r['arm'],32*a,32*b,sum(float(z['scale'])<1-1e-12 for z in u),sum(float(z['true_balance'])< -1e-13 for z in u),sum(float(z['held_bright_mse']) for z in u)/len(u)])
svg+=['<text x="175" y="174">0</text><text x="350" y="174">move 1.92 s</text><text x="590" y="174">4.896 s</text><text x="14" y="201">Green: scaled drive. Red: actual budget overrun. One marker per 32-ms block.</text></g></svg>']
(D/'events.svg').write_text(''.join(svg))
with (D/'windows.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['fs','arm','start_ms','end_ms','scaled','over','held_bright_mse']);w.writerows(result)
