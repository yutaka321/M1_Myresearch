"""Fixed signed-reflection uncertainty, block-causal radial projection. No audio written."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from functools import lru_cache
import inspect,sys,csv
from datetime import datetime
import numpy as np
D=Path(__file__).resolve().parent
s=spec_from_file_location('prior',D.parent/'long-onset-audit/run.py');p=module_from_spec(s);s.loader.exec_module(p)
z=p.z; N=p.N; B=z.B
def rd(f):
    with f.open() as h:return list(csv.DictReader(h))
@lru_cache(None)
def endpoints(shift):
    # Construct both hypothetical plants directly from physical delay parameters.
    import speech
    src=inspect.getsource(z.operator);assert src.count('t=F*r/343')==1
    g=dict(speech.__dict__);exec(src.replace('t=F*r/343','t=F*r/343+8'),g)
    a=z.operator(shift,0.);b=g['operator'](shift,0.)
    return [tuple((x+f*y)[B:,:].tocsr() for x,y in zip(a,b)) for f in (-.25,.25)]
def project(ops,past,new,rem):
    vals=[];lo,hi=0.,1.;ok=True
    for (a,b),r in zip(ops,rem):
        y=a@new;off=b@past
        A=y@y/B;H=y@off/B;C=off@off/B
        vals.append((A,H,C))
        if A==0:
            if C>r:ok=False
        else:
            disc=H*H-A*(C-r)
            if disc<0:ok=False
            else:
                lo=max(lo,(-H-np.sqrt(disc))/A);hi=min(hi,(-H+np.sqrt(disc))/A)
    feasible=ok and lo<=hi;t=hi if feasible else 0.
    cost=lambda v:np.array([(a*v+2*h)*v+c for a,h,c in vals])
    return t,feasible,cost(t),cost(1.)
def make():
    src=inspect.getsource(z.simulate)
    edits=[
    ('balance=dark=0.','balance=dark=0.\n    rem=np.zeros(2)'),
    ('ctrl,test=[operator(.28 if i else 0.,theta) for theta in (0.,np.pi/M)]','(dry,ctrl),(testdry,test)=[paths(.28 if i else 0.,theta) for theta in (0.,np.pi/M)]\n            ops=endpoints(.28 if i else 0.)'),
    ('a,b=ctrl','a,b=dry'),('held_goal=test[0]@source+test[1]@history','held_goal=testdry[0]@source+testdry[1]@history'),
    ('correction(mode,pre,u,a,off,x[idx],direct,cap,dark,target)','correction(mode,pre,u,a,off,x[idx],direct,cap,dark,target,w,lam,r,eta,window)'),
    ('        power=un@un/N','        rem+=1.25*shadow[i]["control_dz"]\n        old=rem.copy()\n        scale,feasible,used,cand=project(ops,past,un,rem)\n        wn=wn*scale; un=un*scale; rem-=used\n        power=un@un/N'),
    ('abs(diff-pred)','0.'),(' and diff<=1.e-12',''),('assert d0 is None or dz<=max(available,d0)+1.e-12','assert not feasible or min(rem)>=-1e-13'),
    ('        for key,data,reference in (("control",out,goal)','        truth=ctrl[0]@un+ctrl[1]@past\n        row.update(drive_scale=scale,feasible=int(feasible),emin=rem[0],eplus=rem[1],pred_dz=dz,unscaled_plus=old[1]-cand[1],unscaled_minus=old[0]-cand[0])\n        for key,data,reference in (("control",truth,goal)')]
    for a,b in edits:assert src.count(a)==1,a;src=src.replace(a,b)
    g=dict(z.__dict__,paths=p.e.paths,endpoints=endpoints,project=project)
    exec(src,g);return p.widen(g['simulate'],T=p.T,parameters=p.params,range=lambda *a:range(p.K) if a==(120,) else range(*a))
def main(data,out):
    print(datetime.now().astimezone().isoformat(),flush=True);z.check(data);out.mkdir()
    old=rd(p.D/'results/quality.csv'); rows=[];ledger=[]
    for person in (0,1):
        raw,_,gain=p.widen(p.speech.source,T=p.T)(data/'recordings',person,32)
        raw*=.75+.25*np.cos(np.pi*np.clip((np.arange(p.T)-30*N)/39.,0,1))
        for level,ratio in [('down',1.),('quiet',.5)]:
            x=raw*ratio;_,sh,_=p.simulator('base')(x,'base')
            rec,b,t=make()(x,'source',sh,p.e.net.gated)
            _,qs,_=z.summarize(x,dict(person=person,part=32,scenario=level,method='signed',scale=gain*ratio),rec,b,t)
            alloc=tru=0.
            for i,(v,h) in enumerate(zip(b,sh)):
                alloc+=1.25*h['control_dz'];tru+=v['control_dz'];tr=alloc-tru
                assert abs(tr-v['eplus'])<1e-13
                ledger.append(dict(person=person,level=level,block=i,truth=tr,**{k:v[k] for k in ('drive_scale','feasible','emin','eplus','unscaled_plus','unscaled_minus','dark_balance','balance')}))
            for q in qs:
                o,=[j for j in old if (j['person'],j['scenario'],j['method'],j['loc'])==(str(person),level,'omitted',q['loc'])]
                assert q['target_sha256']==o['target_sha256'] and q['source_sha256']==o['source_sha256']
                assert q['clip_samples']==0 and min(q[k+'_n'] for k in p.speech.METRICS)==8
                for arm,j in [('direct',o),('signed',q)]:
                    rows.append(dict(person=person,level=level,arm=arm,**{k:j[k] for k in ('loc','pesq_nb','sdr','si','all_ac','all_dz','output','seconds','peak','source_sha256','target_sha256')}))
    p.m.writecsv(out/'quality.csv',rows);p.m.writecsv(out/'blocks.csv',ledger)
    print(datetime.now().astimezone().isoformat(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
