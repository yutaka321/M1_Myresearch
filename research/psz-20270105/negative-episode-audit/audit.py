"""Replay two fixed development trajectories only for missing quadratic coefficients."""
from pathlib import Path
import csv,gzip,hashlib,sys
from importlib.util import spec_from_file_location,module_from_spec
from datetime import datetime
import numpy as np
D=Path(__file__).resolve().parent; parent=D.parent/'negative-interior-echo'
def main(data,out):
    print(datetime.now().astimezone().isoformat(),flush=True)
    src=parent/'results/blocks.csv.gz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='6f5bda8f5bafee4b74a01862643b3f4e98d90afa594566a90bf4bc577f79e17b'
    with gzip.open(src,'rt',newline='') as f: rows=[r for r in csv.DictReader(f) if (r['level'],r['arm'])==('quiet','interval')]
    assert len(rows)==480
    s=spec_from_file_location('prev',parent/'run.py'); m=module_from_spec(s); s.loader.exec_module(m)
    f=m.m;h=f.h;p=f.p;f.z.check(data);base=h.project;G=f.G;tol=1e-13
    audit=[];episodes=[];qcache={}
    for who in (0,1):
        diag=[]
        def observer(ops,past,new,rem):
            answer=base(ops,past,new,rem) # unchanged controller
            shift=.28 if len(diag)>=60 else 0.
            if shift not in qcache:
                end=h.endpoints(shift)
                mix=(G+.25)/.5;qcache[shift]=tuple((1-mix)*u+mix*v for u,v in zip(*end))
            a,b=qcache[shift]; y=a@new;off=b@past
            A,H,C=np.mean(y*y),np.mean(y*off),np.mean(off*off)
            t=np.clip(-H/A,0.,1.) if A>0 else 0.
            diag.append((A,H,C,t,max(0.,C+2*H*t+A*t*t)))
            return answer
        h.project=observer
        raw,_,_=p.widen(p.speech.source,T=p.T)(data/'recordings',who,32)
        x=raw*(.75+.25*np.cos(np.pi*np.clip((np.arange(p.T)-30*f.N)/39.,0,1)))*.5
        _,shadow,_=p.simulator('base')(x,'base')
        _,run,_=f.make('interval',827+who)(x,'source',shadow,p.e.net.gated)
        rr=[r for r in rows if int(r['person'])==who]
        assert len(diag)==len(rr)==len(run)==240
        prev=0.;group=None
        for i,(r,z,sh,(a,hc,c,t,mn)) in enumerate(zip(rr,run,shadow,diag)):
            scale=float(r['scale']);post=float(r['true_remaining']);inc=1.25*sh['control_dz'];avail=prev+inc
            assert int(r['block'])==i and abs(scale-z['drive_scale'])<1e-12 and abs(post-(avail-z['control_dz']))<1e-13 and abs(c+2*hc*scale+a*scale**2-z['control_dz'])<1e-13
            if post < -tol:
                assert scale==0.
                onset=group is None
                if onset:
                    group=dict(stream=who,start=i,stop=i+1,length=0);episodes.append(group)
                group.update(stop=i+1,length=group['length']+1)
                audit.append(dict(stream=who,block=i,kind='start' if onset else 'continuation',opening=prev,credit=inc,available=avail,zero_cost=c,end=post,optimal_true_scale=t,min_cost=mn,radial_shortfall=mn-avail))
            else:group=None
            prev=post
    assert len(audit)==54 and sum(r['block']>=60 for r in audit)==53
    out.mkdir()
    for name,rr in [('violations',audit),('episodes',episodes)]:
        with (out/(name+'.csv')).open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
    for label,rs in [('start',[r for r in audit if r['kind']=='start']),('continue',[r for r in audit if r['kind']!='start'])]:
        print(label,'n',len(rs),'negative_open',sum(r['opening']< -tol for r in rs),'negative_available',sum(r['available']< -tol for r in rs),'past_gt_credit',sum(r['zero_cost']>r['credit']+tol for r in rs),'radial_impossible',sum(r['radial_shortfall']>tol for r in rs),'positive_t',sum(r['optimal_true_scale']>0 for r in rs),'min_gap',min(r['radial_shortfall'] for r in rs))
    print(episodes,flush=True)
    print(datetime.now().astimezone().isoformat(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
