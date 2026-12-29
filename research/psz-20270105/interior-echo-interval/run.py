from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from functools import lru_cache
from datetime import datetime
import inspect,sys,gzip,csv
import numpy as np
D=Path(__file__).resolve().parent
s=spec_from_file_location('guard',D.parent/'signed-echo-guard/run.py');h=module_from_spec(s);s.loader.exec_module(h)
p,z,B,N=h.p,h.z,h.B,h.N
G=.125; EPS=1e-5
@lru_cache(None)
def paths(shift,theta):
    dry,pos=p.e.paths(shift,theta)
    return dry,tuple((a+G/.25*(b-a)).tocsr() for a,b in zip(dry,pos))
def fit(lo,hi,d,e,y):
    valid=abs(e)>1e-14
    if not valid.any():return lo,hi
    d,e,y=d[valid],e[valid],y[valid]
    a=(y-d-EPS-1e-13)/e;b=(y-d+EPS+1e-13)/e
    return max(lo,np.minimum(a,b).max()),min(hi,np.maximum(a,b).min())
def make(arm,seed):
    builder=inspect.getsource(h.make)
    # Add targeted edits to the established generator before applying its edit list.
    add=[
        ('rem=np.zeros(2)','rem=np.zeros(2); lo,hi=-.25,.25; P=Q=R=allow=0.; rng=np.random.default_rng(seed)'),
        ('scale,feasible,used,cand=project(ops,past,un,rem)', '''allow+=1.25*shadow[i]["control_dz"]
        bounds=(lo,hi) if arm=="interval" else (-.25,.25)
        weights=[(g+.25)/.5 for g in bounds]
        selected=[tuple((1-w)*u+w*v for u,v in zip(*ops)) for w in weights]
        available_g=[allow-(P+2*g*Q+g*g*R) for g in bounds]
        scale,feasible,_,_=project(selected,past,un,available_g)
        if arm=="direct":scale=1.
        cand=np.array([np.mean((a@un+b@past)**2) for a,b in ops])
        used=np.array([np.mean((a@(un*scale)+b@past)**2) for a,b in ops])'''),
        ('assert not feasible or min(rem)>=-1e-13','assert balance>=-1e-12'),
        ('row.update(drive_scale','''ym,yp=[a@un+b@past for a,b in ops]
        d=(ym+yp)/2; e=(yp-ym)/.5
        P+=np.mean(d*d); Q+=np.mean(d*e); R+=np.mean(e*e)
        measured=truth[B:]+rng.uniform(-EPS,EPS,B)
        oldlo,oldhi=lo,hi
        lo,hi=fit(lo,hi,d,e,measured)
        assert lo<=hi
        row.update(lo=oldlo,hi=oldhi,nextlo=lo,nexthi=hi,poly_true=allow-(P+2*ACTUAL*Q+ACTUAL*ACTUAL*R))
        row.update(drive_scale''')]
    token='    for a,b in edits:'
    assert builder.count(token)==1
    builder=builder.replace(token,'    edits += extra\n'+token).replace('paths=p.e.paths','paths=plant,arm=arm,seed=seed,fit=fit,EPS=EPS,ACTUAL=G')
    ns=dict(h.__dict__,extra=add,plant=paths,arm=arm,seed=seed,fit=fit,EPS=EPS,G=G)
    exec(builder,ns);return ns['make']()
def main(data,out):
    z.check(data);out.mkdir()
    print(datetime.now().astimezone().isoformat(),flush=True)
    quality=[];blocks=[];prior=h.rd(h.D/'results/quality.csv')
    for person in (0,1):
        raw,_,gain=p.widen(p.speech.source,T=p.T)(data/'recordings',person,32)
        raw*=.75+.25*np.cos(np.pi*np.clip((np.arange(p.T)-30*N)/39.,0,1))
        for level,ratio in [('down',1.),('quiet',.5)]:
            x=raw*ratio;_,sh,_=p.simulator('base')(x,'base')
            for arm in ('direct','both','interval'):
                rec,b,t=make(arm,827+person)(x,'source',sh,p.e.net.gated)
                _,qs,_=z.summarize(x,dict(person=person,part=32,scenario=level,method=arm,scale=gain*ratio),rec,b,t)
                total=0.; lo,hi=-.25,.25
                for i,(v,shv) in enumerate(zip(b,sh)):
                    total+=1.25*shv['control_dz']-v['control_dz']
                    assert abs(total-v['poly_true'])<1e-13 and (v['lo'],v['hi'])==(lo,hi)
                    lo,hi=v['nextlo'],v['nexthi'];assert lo<=G<=hi and v['balance']>=-1e-12
                    blocks.append(dict(person=person,level=level,arm=arm,block=i,scale=v['drive_scale'],true_remaining=total,lo=lo,hi=hi))
                for q in qs:
                    ref,=[r for r in prior if (r['person'],r['level'],r['arm'],r['loc'])==(str(person),level,'direct',q['loc'])]
                    assert all(q[k]==ref[k] for k in ('source_sha256','target_sha256')) and q['clip_samples']==0 and min(q[k+'_n'] for k in p.speech.METRICS)==8
                    quality.append(dict(person=person,level=level,arm=arm,**{k:q[k] for k in ('loc','pesq_nb','sdr','si','all_ac','all_dz','output','seconds','peak','source_sha256','target_sha256')}))
    assert len(blocks)==2880 and len(quality)==24
    p.m.writecsv(out/'quality.csv',quality)
    with gzip.open(out/'blocks.csv.gz','wt',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(blocks[0]));w.writeheader();w.writerows(blocks)
    for lev in ('down','quiet'):
        for arm in ('direct','both','interval'):
            b=[v for v in blocks if (v['level'],v['arm'])==(lev,arm)]
            q=[v for v in quality if (v['level'],v['arm'],v['loc'])==(lev,arm,'held')]
            print(lev,arm,sum(v['scale']<1.-1e-12 for v in b),sum(v['true_remaining']< -1e-13 for v in b),*[round(np.mean([v[k] for v in q]),6) for k in ('pesq_nb','sdr','si','all_ac')],[(v['lo'],v['hi']) for v in b if v['block']==0],flush=True)
    print(datetime.now().astimezone().isoformat(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
