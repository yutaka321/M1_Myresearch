"""Isolate one omitted early reflection on a common physical plant/dry target."""
from pathlib import Path
import sys,inspect
from importlib.util import spec_from_file_location,module_from_spec
from functools import lru_cache
from datetime import datetime,timezone
import numpy as np
D=Path(__file__).resolve().parent
sp=spec_from_file_location('net',D.parent/'net-descent/run.py')
net=module_from_spec(sp);sp.loader.exec_module(net)
z,m=net.z,net.m
# Independently delay both current and past streams across block boundaries.
@lru_cache(maxsize=4)
def paths(shift,theta):
    dry=z.operator(shift,theta)
    # Same geometry, no wrap-around; recompute the two linear interpolation taps.
    import speech
    s=inspect.getsource(z.operator)
    assert s.count('t=F*r/343')==1
    src=s.replace('t=F*r/343','t=F*r/343+8')
    g=dict(speech.__dict__);exec(compile(src,'<delayed operator>','exec'),g)
    delayed=g['operator'](shift,theta)
    truth=tuple((a+.25*b).tocsr() for a,b in zip(dry,delayed))
    N=z.N; rng=np.random.default_rng(827)
    u=rng.normal(size=(z.S,3*N))
    def stream(op):
        return np.hstack([(op[0]@u[:,k*N:(k+1)*N].ravel()+op[1]@u[:,(k-1)*N:k*N].ravel()).reshape(2*z.M,N) for k in [1,2]])
    y=stream(dry); yd=stream(delayed)
    assert np.max(abs(yd[:,8:]-y[:,:-8]))<1.e-12
    return dry,truth
def sim(arm):
    assert m.sha((m.prior/'bright.py').read_bytes())=='18b7a569c4c449eba0625b48f4f5c5746b98a68f871d5b4aac25d4d0bd4ce495'
    s=inspect.getsource(z.simulate)
    for old,new in [
    ('ctrl,test=[operator(.28 if i else 0.,theta) for theta in (0.,np.pi/M)]','(dry,ctrl),(testdry,test)=[paths(.28 if i else 0.,theta) for theta in (0.,np.pi/M)]'),
    ('a,b=ctrl','a,b=ctrl if arm=="matched" else dry'),
    ('goal=direct+b@history','goal=dry[0]@source+dry[1]@history'),
    ('held_goal=test[0]@source+test[1]@history','held_goal=testdry[0]@source+testdry[1]@history'),
    ('correction(mode,pre,u,a,off,x[idx],direct,cap,dark,target)','correction(mode,pre,u,a,off,x[idx],direct,cap,dark,target,w,lam,r,eta,window)'),
    ('        for key,data,reference in (("control",out,goal)','        truth=ctrl[0]@un+ctrl[1]@past\n        row["pred_dz"]=dz\n        for key,data,reference in (("control",truth,goal)')]:
        assert s.count(old)==1,old
        s=s.replace(old,new)
    g=dict(z.__dict__,paths=paths,arm=arm);exec(compile(s,'<omitted reflection>','exec'),g)
    return g['simulate']
def main(data,out):
    z.check(data);out.mkdir();rows=[];budget=[];keys=[]
    print('start',datetime.now(timezone.utc).isoformat(),flush=True)
    for sc,ref,ratio in [('down','btG2',1.),('quiet','btQ',.5)]:
        base=m.prior/'results'/ref
        archive=m.readcsv(base/'blocks.csv.gz');original=m.readcsv(base/'summary.csv')
        for p in (0,1):
            for j in (20,21):
                raw,_,scale=z.signal(data,p,j,'down');x=raw*ratio
                sh=[{k:float(t[k]) for k in ('output_power','control_dz')} for t in m.subset(archive,p,j,'base')]
                assert len(sh)==120
                for arm in ('matched','omitted'):
                    rec,b,sec=sim(arm)(x,'source',sh,net.gated)
                    _,sums,_=z.summarize(x,dict(person=p,part=j,scenario=sc,method=arm,scale=scale*ratio),rec,b,sec)
                    z.add_metrics(sums,rec)
                    allow=used=pred=0.
                    for i,(t,shadow) in enumerate(zip(b,sh)):
                        allow+=1.25*shadow['control_dz'];used+=t['control_dz'];pred+=t['pred_dz']
                        assert abs((allow-pred)-t['dark_balance'])<1.e-12
                        if arm=='matched':assert abs(pred-used)<1.e-12
                        budget.append(dict(scenario=sc,person=p,part=j,arm=arm,block=i,pred_remaining=allow-pred,true_remaining=allow-used))
                    for q in sums:
                        loc=q['loc'];orig,=[v for v in m.subset(original,p,j,'source') if v['loc']==loc]
                        assert all(q[k]==orig[k] for k in ('source_sha256','target_sha256'))
                        assert q['clip_samples']==0 and min(q[k] for k in ('pesq_nb_n','sdr_n','si_n','stoi_n'))==8
                        stats=net.stats(b,q,loc)
                        rows.append(dict(scenario=sc,person=p,part=j,loc=loc,arm=arm,**{k:stats[k] for k in ('pesq_nb','sdr','si','stoi','all_ac','all_dz','early','later','output','seconds','max_l1','peak','clip_samples')}))
                print(sc,p,j,flush=True)
    assert len(rows)==32 and len(budget)==1920
    m.writecsv(out/'paired.csv',rows);m.writecsv(out/'budget.csv',budget)
    means=[];counts=[]
    for sc in ('down','quiet'):
        for arm in ('matched','omitted'):
            bs=[v for v in budget if (v['scenario'],v['arm'])==(sc,arm)]
            assert len(bs)==480
            counts.append(dict(scenario=sc,arm=arm,blocks=len(bs),estimated=sum(v['pred_remaining']<-1e-13 for v in bs),truth=sum(v['true_remaining']<-1e-13 for v in bs),missed=sum(v['true_remaining']<-1e-13 and v['pred_remaining']>=-1e-13 for v in bs),min_true=min(v['true_remaining'] for v in bs)))
            for loc in ('control','held'):
                q=[v for v in rows if (v['scenario'],v['loc'],v['arm'])==(sc,loc,arm)]
                assert len(q)==4
                means.append(dict(scenario=sc,loc=loc,arm=arm,**{k:np.mean([v[k] for v in q]) for k in list(q[0])[5:]}))
    m.writecsv(out/'means.csv',means);m.writecsv(out/'counts.csv',counts)
    print('finish',datetime.now(timezone.utc).isoformat(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))

