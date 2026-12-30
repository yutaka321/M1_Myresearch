"""Provision for next-block arrival from the present drive at current geometry."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import sys,csv,gzip
from datetime import datetime
import numpy as np
from scipy.sparse import vstack
D=Path(__file__).resolve().parent
s=spec_from_file_location('neg',D.parent/'negative-interior-echo/run.py');m=module_from_spec(s);s.loader.exec_module(m)
f=m.m;p=f.p;h=f.h
def main(data,out):
    print(datetime.now().astimezone().isoformat(),flush=True)
    f.z.check(data);out.mkdir();blocks=[];quality=[]
    parent=h.rd(D.parent/'negative-interior-echo/results/quality.csv')
    base=h.project
    for who in (0,1):
        raw,_,gain=p.widen(p.speech.source,T=p.T)(data/'recordings',who,32)
        raw*=.75+.25*np.cos(np.pi*np.clip((np.arange(p.T)-30*f.N)/39.,0,1))
        for lev,ratio in [('down',1.),('quiet',.5)]:
            audit=[]
            def provision(ops,past,new,rem):
                # ||A new*t + B past||^2 + ||B new*t||^2 ; normalization is per original block.
                aug=[(vstack((a,b),format='csr'),vstack((b,b*0.),format='csr')) for a,b in ops]
                plain=base(ops,past,new,rem)[0]
                ret=base(aug,past,new,rem)
                t=ret[0]
                if ret[1]:
                    assert all((np.sum((a@(t*new)+b@past)**2)+np.sum((b@(t*new))**2))/f.B<=r+1e-13 for (a,b),r in zip(ops,rem))
                audit.append((plain,t,ret[1]))
                return ret
            h.project=provision
            x=raw*ratio;_,sh,_=p.simulator('base')(x,'base')
            rec,rr,t=f.make('interval',827+who)(x,'source',sh,p.e.net.gated)
            _,qs,_=f.z.summarize(x,dict(person=who,part=32,scenario=lev,method='reserve',scale=gain*ratio),rec,rr,t)
            assert len(rr)==len(audit)==240
            total=0.
            for i,(v,sv,(plain,sc,ok)) in enumerate(zip(rr,sh,audit)):
                total+=1.25*sv['control_dz']-v['control_dz']
                assert abs(total-v['poly_true'])<1e-13 and v['lo']<=f.G<=v['hi'] and v['drive_scale']==sc and v['balance']>=-1e-12
                blocks.append(dict(person=who,level=lev,block=i,scale=sc,available_without_reserve_scale=plain,feasible=int(ok),true_remaining=total))
            for q in qs:
                ref,=[o for o in parent if (int(o['person']),o['level'],o['arm'],o['loc'])==(who,lev,'interval',q['loc'])]
                assert all(q[k]==ref[k] for k in ('source_sha256','target_sha256')) and q['clip_samples']==0 and min(q[k+'_n'] for k in p.speech.METRICS)==8
                quality.append(dict(person=who,level=lev,arm='reserve',**{k:q[k] for k in ('loc','pesq_nb','sdr','si','all_ac','all_dz','output','peak','seconds','source_sha256','target_sha256')}))
    p.m.writecsv(out/'quality.csv',quality)
    with gzip.open(out/'blocks.csv.gz','wt',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(blocks[0]));w.writeheader();w.writerows(blocks)
    with gzip.open(D.parent/'negative-interior-echo/results/blocks.csv.gz','rt') as fp: prev=list(csv.DictReader(fp))
    summary=[]
    for lev in ('down','quiet'):
        for arm in ('direct','both','interval','reserve'):
            b=[v for v in (blocks if arm=='reserve' else prev) if v['level']==lev and v.get('arm',arm)==arm]
            q=[v for v in (quality if arm=='reserve' else parent) if (v['level'],v['loc'],v['arm'])==(lev,'held',arm)]
            assert len(b)==480 and len(q)==2
            summary.append(dict(level=lev,arm=arm,over=sum(float(v['true_remaining'])< -1e-13 for v in b),scaled=sum(float(v['scale'])<1.-1e-12 for v in b),**{k:np.mean([float(v[k]) for v in q]) for k in ('pesq_nb','sdr','si','all_ac')}))
    p.m.writecsv(out/'summary.csv',summary)
    print((out/'summary.csv').read_text(),flush=True);print(datetime.now().astimezone().isoformat(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
