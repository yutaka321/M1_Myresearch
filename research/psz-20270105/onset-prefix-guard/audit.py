"""Prefix-energy audit. No playback, no additional credit, no use of future samples."""
from pathlib import Path
import csv, hashlib, math, sys
from datetime import datetime
D=Path(__file__).resolve().parent
src=D.parent/'onset-credit-cross/results/ledger.csv'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='d8e3d19d31704b41ded6c7342f0387f4fdf5e0910b4a0311ac1bd03e729a241c'
tol=1e-13; rho=.25; fac=(1+rho)**2
def write(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(out):
    print('start',datetime.now().astimezone().isoformat());out.mkdir()
    with src.open(newline='') as f: rows=list(csv.DictReader(f))
    assert len(rows)==1920
    decomp=[]; totals=[]; steps=[]
    for who in (0,1):
      for level in ('down','quiet'):
       for onset in ('original','ramp'):
        group=[r for r in rows if (int(r['person']),r['level'],r['onset'])==(who,level,onset)]
        assert [int(r['block']) for r in group]==list(range(240))
        prevT=prevP=C=0.;counts=[0]*5
        for k,r in enumerate(group[:60]):
            a,t,p=map(float,[r['allocation'],r['true_remaining'],r['est_remaining']]);C+=a
            e=C-p; actual=C-t
            q=C-fac*e
            assert actual<=fac*e+tol and min(actual,e)>=-tol
            truth=t < -tol; nominal=p < -tol; flag=q < -tol
            if onset=='original':
                steps.append(dict(track=who,level=level,block=k,allocation_cum=C,direct_energy=e,true_energy=actual,lower_remaining=q))
                for i,v in enumerate((truth,truth and not nominal,truth and not flag,flag and not truth,flag)):counts[i]+=int(v)
            if level=='quiet' and onset=='ramp' and truth and not nominal:
                decomp.append(dict(track=who,block=k,allocation=a,prev_true=prevT,prev_est=prevP,true_increment=a+prevT-t,est_increment=a+prevP-p,history_gap=prevP-prevT,current_gap=(p-t)-(prevP-prevT),total_gap=p-t,true_remaining=t,est_remaining=p))
            prevT,prevP=t,p
        if onset=='original':
            totals.append(dict(track=who,level=level,blocks=60,true_over=counts[0],nominal_missed=counts[1],guard_missed=counts[2],guard_false_alarm=counts[3],guard_flags=counts[4]))
    assert len(decomp)==1 and decomp[0]['block']==5 and len(steps)==240
    write(out/'event.csv',decomp);write(out/'screen.csv',totals);write(out/'prefix.csv',steps)
    print(decomp,totals);print('end',datetime.now().astimezone().isoformat())
if __name__=='__main__':run(Path(sys.argv[1]))
