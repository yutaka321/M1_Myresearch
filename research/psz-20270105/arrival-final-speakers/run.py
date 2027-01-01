"""Frozen final-speaker test: new speech only, no parameter search."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from datetime import datetime
import csv,gzip,sys
from final_source import source as final_source
import numpy as np
from scipy.sparse import vstack
D=Path(__file__).resolve().parent
s=spec_from_file_location('reserve',D.parent/'arrival-reserve/run.py');m=module_from_spec(s);s.loader.exec_module(m)
h,f,p=m.h,m.f,m.p
def main(data,out):
    f.z.check(data); out.mkdir(); print(datetime.now().astimezone().isoformat(),flush=True)
    old=set()
    for name in D.parent.parent.rglob('sources.csv'):
        if D not in name.parents:
            old.update(r['sha256'] for r in csv.DictReader(name.open()) if 'sha256' in r)
    base=h.project; blocks=[]; qq=[]; src=[]
    for who in (4,5):
        raw,items,gain=final_source(data/'recordings',who,33)
        assert all(r['sha256'] not in old for r in items);src.extend(items)
        raw*=.75+.25*np.cos(np.pi*np.clip((np.arange(p.T)-30*f.N)/39.,0.,1.))
        for lev,ratio in [('down',1.),('quiet',.5)]:
            x=raw*ratio;_,sh,_=p.simulator('base')(x,'base'); hashes=None
            for arm in ('direct','interval','reserve'):
                # Same pairs of (current, prior) propagation matrices as the frozen implementation.
                def provision(ops,past,new,rem):
                    return base([(vstack((a,b),format='csr'),vstack((b,b*0.),format='csr')) for a,b in ops],past,new,rem)
                h.project=provision if arm=='reserve' else base
                rec,rr,t=f.make('interval' if arm=='reserve' else arm,827+who)(x,'source',sh,p.e.net.gated)
                _,qs,_=f.z.summarize(x,dict(person=who,part=33,scenario=lev,method=arm,scale=gain*ratio),rec,rr,t)
                assert len(rr)==len(sh)==240 and len(qs)==2
                hh=[(v['source_sha256'],v['target_sha256']) for v in qs]
                assert hashes is None or hh==hashes
                hashes=hh; total=0.
                for i,(v,sv) in enumerate(zip(rr,sh)):
                    total+=1.25*sv['control_dz']-v['control_dz']
                    assert abs(total-v['poly_true'])<1e-13 and v['lo']<=f.G<=v['hi'] and v['balance']>=-1e-12
                    blocks.append(dict(person=who,level=lev,arm=arm,block=i,scale=v['drive_scale'],remaining=total))
                for q in qs:
                    assert q['clip_samples']==0 and min(q[k+'_n'] for k in p.speech.METRICS)==8
                    qq.append(dict(person=who,level=lev,arm=arm,**{k:q[k] for k in ('loc','pesq_nb','sdr','si','all_ac','all_dz','peak','output','seconds','source_sha256','target_sha256')}))
    h.project=base
    for fname,rows in [('quality',qq),('sources',src)]:p.m.writecsv(out/(fname+'.csv'),rows)
    with gzip.open(out/'blocks.csv.gz','wt',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(blocks[0]));w.writeheader();w.writerows(blocks)
    summary=[]
    for lev in ('down','quiet'):
        for arm in ('direct','interval','reserve'):
            b=[v for v in blocks if (v['level'],v['arm'])==(lev,arm)]
            q=[v for v in qq if (v['level'],v['arm'],v['loc'])==(lev,arm,'held')]
            assert len(b)==480 and len(q)==2
            summary.append(dict(level=lev,arm=arm,over=sum(v['remaining']< -1e-13 for v in b),scaled=sum(v['scale']<1.-1e-12 for v in b),**{k:np.mean([v[k] for v in q]) for k in ('pesq_nb','sdr','si','all_ac')}))
    p.m.writecsv(out/'summary.csv',summary);print((out/'summary.csv').read_text());print(datetime.now().astimezone().isoformat(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
