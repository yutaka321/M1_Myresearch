"""Two-by-two conditioning diagnostic; only the input intervention changes playback."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from datetime import datetime
import sys,csv,numpy as np
D=Path(__file__).resolve().parent; P=D.parent/'long-onset-audit'
sp=spec_from_file_location('prior',P/'run.py');p=module_from_spec(sp);sp.loader.exec_module(p)
def read(f):
    with f.open(newline='') as a:return list(csv.DictReader(a))
def write(f,rows):
    with f.open('x',newline='') as a:
        w=csv.DictWriter(a,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main(data,out):
    print('begin',datetime.now().astimezone().isoformat(),flush=True)
    p.z.check(data);out.mkdir()
    old=read(P/'results/budget.csv'); oq=read(P/'results/quality.csv')
    ledger=[];quality=[];tot=[];K=p.K; n=p.N; f=5*n
    env=np.ones(K*n); env[:f]=np.linspace(0,1,f)
    for person in (0,1):
        raw,_,gain=p.widen(p.speech.source,T=p.T)(data/'recordings',person,32)
        raw*=.75+.25*np.cos(np.pi*np.clip((np.arange(p.T)-30*n)/39.,0,1))
        for level,rat in [('down',1.),('quiet',.5)]:
            x=raw*rat; _,sh,_=p.simulator('base')(x,'base')
            alloc=np.array([1.25*s['control_dz'] for s in sh])
            orig=[s for s in old if int(s['person'])==person and s['level']==level and s['arm']=='omitted']
            origq=[s for s in oq if int(s['person'])==person and s['scenario']==level and s['method']=='omitted']
            assert len(orig)==K and [int(s['block']) for s in orig]==list(range(K))
            for name in ('original','ramp'):
                if name=='original':
                    z=np.array([[float(t[k]) for k in ('true_remaining','est_remaining')] for t in orig]); qs=origq
                else:
                    xx=x*env; assert np.array_equal(xx[f:],x[f:])
                    rec,b,t=p.simulator('omitted')(xx,'source',sh,p.e.net.gated)
                    _,qs,_=p.z.summarize(xx,dict(person=person,part=32,scenario=level,method='ramp',scale=rat*gain),rec,b,t)
                    for q in qs:assert q['clip_samples']==0 and all(q[k+'_n']==8 for k in p.speech.METRICS)
                    z=np.cumsum(alloc)[:,None]-np.cumsum([[v['control_dz'],v['pred_dz']] for v in b],axis=0)
                    assert np.allclose(z[:,1],[v['dark_balance'] for v in b],rtol=0,atol=1e-12)
                assert np.isfinite(z).all()
                for q in qs:
                    quality.append(dict(person=person,level=level,onset=name,**{k:q[k] for k in ('loc','source_sha256','target_sha256','clip_samples','pesq_nb','sdr','si','stoi','all_ac','all_dz','all_bz','peak','output')}))
                credit=alloc[:5].mean()
                for i,(tr,pr) in enumerate(z):ledger.append(dict(person=person,level=level,onset=name,block=i,allocation=alloc[i],credit=credit,true_remaining=tr,est_remaining=pr))
                for tag,c in [('zero',0.),('one',credit)]:
                    exceed=z[:,0]+c< -1e-13;miss=exceed & (z[:,1]+c>=-1e-13)
                    for window,sl in [('first224',slice(0,7)),('later',slice(7,K)),('all',slice(None))]:
                        tot.append(dict(person=person,level=level,onset=name,reserve=tag,window=window,blocks=len(exceed[sl]),true_blocks=int(exceed[sl].sum()),missed_blocks=int(miss[sl].sum())))
    for fn,rr in [('ledger',ledger),('quality',quality),('counts',tot)]:write(out/(fn+'.csv'),rr)
    print('end',datetime.now().astimezone().isoformat(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
