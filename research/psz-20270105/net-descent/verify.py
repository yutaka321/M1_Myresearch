"""Verify net objective changes and gather row-wise comparisons to the archived strict gate."""
import csv, json, sys
from pathlib import Path
from statistics import mean
d=Path(sys.argv[1]); prior=Path(__file__).resolve().parents[1]/'loss-gate/results'
def rows(path):
    with open(path) as f: return list(csv.DictReader(f))
b=rows(d/'blocks.csv'); s=rows(d/'series.csv'); sg=rows(prior/'series.csv')
assert len(b)==960 and len(s)==32 and len(sg)==32
def key(t): return t['scenario'], t['person'], t['part'], t['loc']
strict={key(t):t for t in sg if t['arm']=='gate'}
full={key(t):t for t in s if t['arm']=='full'}
c=[]
for t in s:
    if t['arm']!='net':continue
    k=key(t); v=[z for z in b if (z['scenario'],z['person'],z['part'])==k[:3]]
    assert len(v)==120
    actual=sum(float(z['after'])-float(z['before'])>1e-13 for z in v)
    assert actual==int(t['net_rises'])
    c.append(dict(zip(('scenario','person','part','loc'),k))|{'net_rises':actual,'base_rises':sum(float(z['inter'])-float(z['before'])>1e-13 for z in v)}|{f'{metric}_vs_{name}':float(t[metric])-float(ref[k][metric]) for metric in ['early','later','pesq_nb','sdr','si','all_ac'] for name,ref in [('strict',strict),('full',full)]})
with open(d/'paired.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=c[0]);w.writeheader();w.writerows(c)
for sc in ['down','quiet']:
    sub=[t for t in c if t['scenario']==sc and t['loc']=='held']
    print(sc,'net and base rises',sum(t['net_rises'] for t in sub),sum(t['base_rises'] for t in sub),'PESQ/SDR improvements over full',*[sum(t[k+'_vs_full']>0 for t in sub) for k in ['pesq_nb','sdr']])
