"""Independent checks: first difference from archival source, and running budget."""
from pathlib import Path
import csv,gzip,math,sys
from statistics import mean
d=Path(sys.argv[1]); prior=Path(__file__).resolve().parents[1]/'bright-tracking/results'
def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f: return list(csv.DictReader(f))
new=read(d/'blocks.csv'); rows=[]
for sc,ref in [('down','btG2'),('quiet','btQ')]:
    arc=read(prior/ref/'blocks.csv.gz')
    for p in ['0','1']:
        for j in ['20','21']:
            def keep(t):return t['person']==p and t['part']==j and t['scenario']==sc
            c=[t for t in new if keep(t)]
            a=[t for t in arc if keep(t) and t['method']=='source']
            b=[t for t in arc if keep(t) and t['method']=='base']
            assert len(a)==len(b)==len(c)==120 and all(int(t['block'])==i for i,t in enumerate(c))
            diff=[int(t['block']) for t,s in zip(c,a) if abs(float(t['output_power'])-float(s['output_power']))>1e-14]
            val=err=0
            for t,s in zip(c,b):
                val+=1.25*float(s['output_power'])-float(t['output_power'])
                err=max(err,abs(val-float(t['balance'])))
                assert val>=-1e-12 and err<1e-12
            rows.append(dict(scenario=sc,person=p,part=j,first_changed_output=diff[0] if diff else 'none',changed_count=len(diff),ledger_max_error=err,correction_limited=sum(t['limit']=='source_output' for t in c),baseline_correction_limited=sum(t['limit']=='source_output' for t in a)))
with open(d/'audit.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
