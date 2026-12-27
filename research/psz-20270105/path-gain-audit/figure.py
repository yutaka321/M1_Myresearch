"""Plot the paired budget readout in blocks per 480 tested; no external assets."""
import csv
from pathlib import Path
from html import escape
R=Path(__file__).resolve().parent/'results'
rows=list(csv.DictReader((R/'budget.csv').open()))
out=['<svg xmlns="http://www.w3.org/2000/svg" width="620" height="220" viewBox="0 0 620 220"><title>Cumulative dark-zone budget debt</title><rect width="620" height="220" fill="white"/><g font-family="sans-serif" fill="#172331"><text x="20" y="32" font-size="21">Negative cumulative dark-zone reserve</text><text x="20" y="57">Counts per 480 blocks; threshold: remaining &lt; -1e-13</text>']
for i,sc in enumerate(['down','quiet']):
    q=[t for t in rows if t['scenario']==sc]
    assert len(q)==480
    m=[float(t['predicted_remaining']) < -1e-13 for t in q]
    p=[float(t['physical_remaining']) < -1e-13 for t in q]
    n=sum(b and not a for a,b in zip(m,p))
    for j,(label,value) in enumerate([('Predicted',sum(m)),('True',sum(p)),('True only',n)]):
        x=136+145*j;y=105+62*i
        if i==0:out.append(f'<text x="{x}" y="86">{label}</text>')
        out.append(f'<rect x="{x}" y="{y}" width="{value*14}" height="15" fill="{["#587599","#247168","#a45630"][j]}"/><text x="{x+value*14+5}" y="{y+13}">{value}</text>')
    out.append(f'<text x="20" y="{118+62*i}">{["Normal","Quiet"][i]}</text>')
out.append('</g></svg>')
(R/'debt.svg').write_text(''.join(out))
