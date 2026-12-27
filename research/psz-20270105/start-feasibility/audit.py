"""Audit archived net-descent trajectories, without changing the controller."""
import csv, math, sys
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import numpy as np
D=Path(__file__).resolve().parent
sp=spec_from_file_location('net',D.parent/'net-descent/run.py')
net=module_from_spec(sp); sp.loader.exec_module(net)
m,z=net.m,net.z
def main(data,out):
    z.check(data); out.mkdir()
    saved=m.readcsv(D.parent/'net-descent/results/blocks.csv')
    ref=m.readcsv(D.parent/'bright-tracking/results/btQ/blocks.csv.gz')
    sim=net.instrument(); events=[]; cohort=[]
    for p in (0,1):
        for j in (20,21):
            archive=[q for q in saved if q['scenario']=='quiet' and int(q['person'])==p and int(q['part'])==j]
            base=m.subset(ref,p,j,'base'); assert len(base)==len(archive)==120
            shadow=[{k:float(q[k]) for k in ('output_power','control_dz')} for q in base]
            x=z.signal(data,p,j,'down')[0]*.5
            rows=[]
            def probe(mode,pre,u,a,off,frame,direct,cap,dark,target,old,lam,r,eta,window):
                ans=net.gated(mode,pre,u,a,off,frame,direct,cap,dark,target,old,lam,r,eta,window)
                sig=(old@window.T).ravel(); power=sig@sig/z.N
                scale=min(1.,math.sqrt(cap/power)) if power else 1.
                def loss(w):
                    v=(w@window.T).ravel()
                    e=a@v+off
                    return .5*((z.W*e)@e+lam*(r*np.sum(w*w)+(1-r)*np.sum((w-old)**2))+eta/z.N*(v@v))
                start=loss(old); scaled=loss(old*scale); end=loss(ans[0])
                rows.append(dict(person=p,part=j,block=len(rows),start_power=power,allowed=cap,scale=scale,scaled_power=scale*scale*power,start_loss=start,used_loss=end,scaled_loss=scaled,extra=ans[2]))
                return ans
            _,trace,_=sim(x,'source',shadow,probe)
            assert len(trace)==len(rows)==120
            for i,(q,row,arc) in enumerate(zip(trace,rows,archive)):
                assert int(arc['block'])==i
                for k in ('before','after','inter','t','output_power','balance','held_bz'):
                    if arc[k]=='':
                        assert q[k] is None and k=='held_bz'
                        continue
                    assert abs(q[k]-float(arc[k]))<1.e-12
                assert q['kind']==arc['kind'] and q['limit']==arc['limit']
                assert abs(q['after']-row['used_loss'])<1.e-13 and abs(q['before']-row['start_loss'])<1.e-13
                assert row['scaled_power']<=row['allowed']+1e-13
                if q['after']>q['before']+1e-13:
                    assert q['t']==0
                    events.append(row)
                cohort.append(row)
    assert len(cohort)==480 and len(events)==25
    m.writecsv(out/'events.csv',events)
    for label,rows in [('all',events),('before movement',[q for q in events if q['block']<60]),('after movement',[q for q in events if q['block']>=60])]:
        print(label, 'n',len(rows),'old feasible',sum(q['start_power']<=q['allowed']+1e-13 for q in rows),'scaled nonrise',sum(q['scaled_loss']<=q['start_loss']+1e-13 for q in rows),'scaled improves on used',sum(q['scaled_loss']<q['used_loss']-1e-13 for q in rows),'range scale',min(q['scale'] for q in rows),max(q['scale'] for q in rows),'min excess',min(q['start_power']-q['allowed'] for q in rows),flush=True)
if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
