"""Evaluate dark-power feasibility at the archived matched states, not new trajectories."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import math, sys
import numpy as np
D=Path(__file__).resolve().parent
spec=spec_from_file_location('net',D.parent/'net-descent/run.py')
net=module_from_spec(spec); spec.loader.exec_module(net)
m,z=net.m,net.z
TOL=1e-13
def main(data,out):
    z.check(data);out.mkdir()
    ref=m.readcsv(D.parent/'bright-tracking/results/btQ/blocks.csv.gz')
    archived=m.readcsv(D.parent/'start-feasibility/events.csv')
    selected={(int(q['person']),int(q['part']),int(q['block'])):q for q in archived}
    sim=net.instrument(); cases=[]
    for p in (0,1):
        for j in (20,21):
            idx=0
            base=m.subset(ref,p,j,'base'); assert len(base)==120
            shadow=[{k:float(q[k]) for k in ('output_power','control_dz')} for q in base]
            def probe(mode,pre,u,a,off,frame,direct,cap,dark,target,old,lam,r,eta,window):
                nonlocal idx
                i=idx;idx+=1
                ans=net.gated(mode,pre,u,a,off,frame,direct,cap,dark,target,old,lam,r,eta,window)
                q=selected.get((p,j,i))
                if q is not None:
                    assert ans[2]==0 and np.all(target[z.B:]==0)
                    y=(old@window.T).ravel()
                    scale=min(1.,math.sqrt(cap/(y@y/z.N)))
                    assert abs(scale-float(q['scale']))<1e-11
                    def measure(w):
                        v=(w@window.T).ravel(); err=a@v+off
                        loss=.5*((z.W*err)@err+lam*(r*np.sum(w*w)+(1-r)*np.sum((w-old)**2))+eta/z.N*(v@v))
                        dz=err[z.B:]@err[z.B:]/z.B
                        return loss,dz,v@v/z.N
                    lr,dr,pr=measure(scale*old); la,da,pa=measure(ans[0]); l0,_,_=measure(old)
                    for k,v in [('used_loss',la),('start_loss',l0),('scaled_loss',lr),('allowed',cap)]:
                        assert abs(v-float(q[k]))<TOL
                    assert pr<=cap+TOL and pa<=cap+TOL
                    cases.append(dict(person=p,part=j,block=i,dark_budget=dark,radial_dark=dr,used_dark=da,radial_margin=dark-dr,used_margin=dark-da,power_cap=cap,radial_power=pr,loss_difference=lr-la,lower=int(lr<la-TOL),radial_feasible=int(dr<=dark+TOL),used_feasible=int(da<=dark+TOL)))
                return ans
            x=z.signal(data,p,j,'down')[0]*.5
            _,trace,_=sim(x,'source',shadow,probe); assert idx==len(trace)==120
            for case in [v for v in cases if v['person']==p and v['part']==j]:
                tr=trace[case['block']]
                assert abs(tr['control_dz']-case['used_dark'])<TOL
                assert abs(tr['dark_balance']-case['used_margin'])<TOL
    assert len(cases)==25 and sum(v['lower'] for v in cases)==10
    m.writecsv(out/'cases.csv',cases)
    for label,subset in [('all',cases),('lower',[v for v in cases if v['lower']]),('pre lower',[v for v in cases if v['lower'] and v['block']<60]),('post lower',[v for v in cases if v['lower'] and v['block']>=60])]:
        print(label,len(subset),'radial and used feasible',sum(v['radial_feasible'] for v in subset),sum(v['used_feasible'] for v in subset),'min margin',min(v['radial_margin'] for v in subset),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
