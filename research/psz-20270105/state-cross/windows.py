"""Energy-weighted regional NMSE; no resimulation; comparison at unseen microphones."""
from pathlib import Path
import csv,gzip,sys
from statistics import mean
d=Path(__file__).resolve().parent
r=Path(sys.argv[1]); br=d.parent/'bright-tracking/results'
def read(p):
 with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:return list(csv.DictReader(f))
trace=read(r/'trace.csv'); old=read(d.parent/'movement-ledger/results/trajectory.csv.gz')
vals=[]
for sc,ref in [('down','btG2'),('quiet','btQ')]:
 blocks=read(br/ref/'blocks.csv.gz')
 for arm in ('00','10','01','11'):
  for lo,hi in [(60,65),(65,120),(60,120)]:
   samples=[]
   for p in (0,1):
    for j in (20,21):
     ticks={int(t['block']):float(t['held_target']) for t in blocks if int(t['person'])==p and int(t['part'])==j and t['method']=='base'}
     rows=[t for t in (old if arm=='00' else trace) if t['scenario']==sc and int(t['person'])==p and int(t['part'])==j and t['arm']==('reduced' if arm=='00' else arm) and lo<=int(t['block'])<hi]
     assert len(rows)==hi-lo
     rows=[t for t in rows if ticks[int(t['block'])]>mean(ticks.values())*1.e-4];assert rows
     samples.append(sum(float(t['held_bz' if arm=='00' else 'held_nmse'])*ticks[int(t['block'])] for t in rows)/sum(ticks[int(t['block'])] for t in rows))
   vals.append(dict(scenario=sc,arm=arm,lo=lo,hi=hi,nmse=mean(samples)))
with open(r/'windows.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=vals[0]);w.writeheader();w.writerows(vals)
for v in vals:print(v)
