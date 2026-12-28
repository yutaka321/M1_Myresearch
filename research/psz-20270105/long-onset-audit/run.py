"""Seven-second held-sequence diagnostic; no audio is written."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from types import FunctionType
from datetime import datetime,timezone
import sys, csv, json, inspect, hashlib
import numpy as np
D=Path(__file__).resolve().parent
sp=spec_from_file_location('echo',D.parent/'early-reflection-audit/run.py')
e=module_from_spec(sp);sp.loader.exec_module(e)
z,m=e.z,e.m
import speech
N=z.N; K=240; T=K*N
def widen(f,**g):
    return FunctionType(f.__code__,dict(f.__globals__,**g),f.__name__,f.__defaults__)
def params(x,method):
    return np.full(K,1.e-4) if method=='base' else z.parameters(x,method)
def simulator(arm):
    f=z.simulate if arm=='base' else e.sim(arm)
    # Legacy simulator has one literal range(120). Every other range stays unchanged.
    assert inspect.getsource(z.simulate).count('range(120)')==1
    return widen(f,T=T,parameters=params,range=lambda *a:range(K) if a==(120,) else range(*a))
def main(data,out):
    z.check(data);out.mkdir(); print('start',datetime.now(timezone.utc).isoformat(),flush=True)
    rows=[]; led=[]; clips=[]; src=[]; series=[]; pts=[]
    for p in (0,1):
        raw,items,gain=widen(speech.source,T=T)(data/'recordings',p,32)
        assert len(raw)==T and min(v['take'] for v in items)>=42
        # Positional fades and level envelope identical to the earlier round.
        raw*=.75+.25*np.cos(np.pi*np.clip((np.arange(T)-30*N)/39.,0.,1.))
        src.extend(items)
        for sc,ratio in [('down',1.),('quiet',.5)]:
            x=raw*ratio
            _,sh,_=simulator('base')(x,'base')
            assert len(sh)==K
            hashes=None
            for arm in ('matched','omitted'):
                rec,b,t=simulator(arm)(x,'source',sh,e.net.gated)
                assert len(b)==K
                _,qs,_=z.summarize(x,dict(person=p,part=32,scenario=sc,method=arm,scale=ratio*gain),rec,b,t)
                h=tuple(q['target_sha256'] for q in qs)
                if hashes is None:hashes=h
                else:assert h==hashes
                for q in qs:
                    assert q['clip_samples']==0 and all(q[k+'_n']==8 for k in speech.METRICS)
                    rows.append({k:q[k] for k in ('person','scenario','method','loc','source_sha256','target_sha256','seconds','clip_samples','pesq_nb','sdr','si','stoi','all_ac','all_dz','all_bz','max_l1','peak','output')})
                allow=est=tru=0.;prev=False; starts=0;tru0=tru1=miss0=miss1=0;last=-1
                for i,(v,base) in enumerate(zip(b,sh)):
                    allow+=1.25*base['control_dz'];est+=v['pred_dz'];tru+=v['control_dz']
                    tr=allow-tru; pr=allow-est
                    assert abs(pr-v['dark_balance'])<1.e-12 and np.isfinite([tr,pr]).all()
                    if arm=='matched':assert abs(pr-tr)<1.e-12
                    a=tr<-1.e-13; miss=a and pr>=-1.e-13
                    starts+=int(a and not prev);prev=a
                    if a:last=i
                    if i<5:tru0+=int(a);miss0+=int(miss)
                    else:tru1+=int(a);miss1+=int(miss)
                    led.append(dict(person=p,level=sc,arm=arm,block=i,true_remaining=tr,est_remaining=pr))
                if arm=='matched':assert miss0+miss1==0
                series.append(dict(person=p,level=sc,arm=arm,episodes=starts,early_true=tru0,late_true=tru1,early_misses=miss0,late_misses=miss1,last_true_end_ms=(last+1)*32))
                print(p,sc,arm,starts,tru0,tru1,miss0,miss1,flush=True)
    assert len(series)==8 and len(rows)==16 and len(led)==1920
    for name,data in [('sources',src),('quality',rows),('series',series),('budget',led)]:m.writecsv(out/(name+'.csv'),data)
    print('finish',datetime.now(timezone.utc).isoformat(),flush=True)
if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
