"""Bounded-noise set membership on strictly past dark control-point waveforms."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import inspect,sys,csv
import numpy as np
from datetime import datetime
D=Path(__file__).resolve().parent
s=spec_from_file_location('signed',D.parent/'signed-echo-guard/run.py'); h=module_from_spec(s);s.loader.exec_module(h)
p,z,N,B=h.p,h.z,h.N,h.B
EPS=1.e-5
def infer(mask, predictions,measurement):
    return mask & (np.max(abs(predictions-measurement),axis=1)<=EPS+1.e-13)
def make(arm,seed):
    # Inherit the locked noon implementation; replace only which endpoint bounds apply.
    src=inspect.getsource(h.make)
    src=src.replace("    for a,b in edits:",'''    edits += [
      ('rem=np.zeros(2)','rem=np.zeros(2); mask=np.array([arm!="oracle",True]); rng=np.random.default_rng(seed)'),
      ('scale,feasible,used,cand=project(ops,past,un,rem)','active=np.flatnonzero(mask); beforemask=int(mask[0])+2*int(mask[1]); scale,feasible,_,_=project([ops[k] for k in active],past,un,rem[active]); used=np.array([np.mean((op[0]@(un*scale)+op[1]@past)**2) for op in ops]); cand=np.array([np.mean((op[0]@un+op[1]@past)**2) for op in ops])'),
      ('min(rem)>=-1e-13','min(rem[active])>=-1e-13'),
      ('row.update(drive_scale','obs=truth[B:]+rng.uniform(-EPS,EPS,B); predictions=np.array([op[0]@un+op[1]@past for op in ops]); mask=infer(mask,predictions,obs); assert mask.any(); row.update(beforemask=beforemask,aftermask=int(mask[0])+2*int(mask[1])); row.update(drive_scale')
    ]
    for a,b in edits:''')
    # Make the parameters local to this factory, never passed the simulator's actual sign (except oracle).
    g=dict(h.__dict__,arm=arm,seed=seed,EPS=EPS,infer=infer)
    exec(src,g)
    # h.make builds its own namespace from z: pass only public experiment parameters and estimator.
    g['z']=type('Ctx',(),{})();g['z'].__dict__.update(z.__dict__,arm=arm,seed=seed,EPS=EPS,infer=infer)
    return g['make']()
def main(data,out):
    z.check(data);out.mkdir()
    print(datetime.now().astimezone().isoformat(),flush=True)
    quality=[];blocks=[]
    old=h.rd(h.D/'results/quality.csv')
    for person in (0,1):
        raw,_,gain=p.widen(p.speech.source,T=p.T)(data/'recordings',person,32)
        raw*=.75+.25*np.cos(np.pi*np.clip((np.arange(p.T)-30*N)/39.,0,1))
        for level,ratio in [('down',1.),('quiet',.5)]:
            x=raw*ratio;_,sh,_=p.simulator('base')(x,'base')
            for arm in ('past','oracle'):
                rec,b,t=make(arm,827+person)(x,'source',sh,p.e.net.gated)
                _,qs,_=z.summarize(x,dict(person=person,part=32,scenario=level,method=arm,scale=gain*ratio),rec,b,t)
                alloc=tru=0.; prev=3 if arm=='past' else 2
                for i,(v,shadow) in enumerate(zip(b,sh)):
                    alloc+=1.25*shadow['control_dz'];tru+=v['control_dz'];tr=alloc-tru
                    assert abs(tr-v['eplus'])<1e-13 and v['balance']>=-1e-12 and prev==v['beforemask'] and v['aftermask']&2
                    prev=v['aftermask']
                    blocks.append(dict(person=person,level=level,arm=arm,block=i,mask=v['beforemask'],nextmask=prev,scale=v['drive_scale'],truth=tr))
                for q in qs:
                    ref,=[r for r in old if (r['person'],r['level'],r['arm'],r['loc'])==(str(person),level,'direct',q['loc'])]
                    assert all(q[k]==ref[k] for k in ('source_sha256','target_sha256')) and q['clip_samples']==0 and min(q[k+'_n'] for k in p.speech.METRICS)==8
                    quality.append(dict(person=person,level=level,arm=arm,**{k:q[k] for k in ('loc','pesq_nb','sdr','si','all_ac','all_dz','output','seconds','peak','source_sha256','target_sha256')}))
    p.m.writecsv(out/'quality.csv',old+quality);p.m.writecsv(out/'blocks.csv',blocks)
    print(datetime.now().astimezone().isoformat(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
