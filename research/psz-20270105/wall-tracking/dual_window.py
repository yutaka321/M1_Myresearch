"""Predeclared one- and eight-block test for noisy changes, blind to the change time."""
from pathlib import Path
import sys
import numpy as np
from stress import Detector, config
from engine import geometry, simulate, save


class Dual(Detector):
    def observe(self,z,e):
        if self.mode!="dual":
            return super().observe(z,e)
        c,d=float(z@e),float(z@z)
        if d<=1e-24:
            self.events.append((0.,0.,0))
            return
        r=e-(c/d)*z
        self.history.append(np.array([c,d,float(r@r)*d/(len(z)-1)]))
        total=np.array([*self.stats,self.variance_sum])+self.history[-1]
        def score(k):
            if len(self.history)<=k:
                return 0.
            a,b,v=np.sum(self.history[-k:],axis=0)
            A,B,V=total-[a,b,v]
            if B<=1e-24:
                return 0.
            se=np.sqrt(v/b**2+max(0.,V)/B**2)
            return float(abs(a/b-A/B)/max(se,1e-15))
        one,eight=score(1),score(8)
        keep=1 if one>5. else (8 if eight>5. else 0)
        self.events.append((one,eight,keep))
        if keep:
            self.history=self.history[-keep:]
            total=np.sum(self.history,axis=0)
        self.stats[:]=total[:2]
        self.variance_sum=total[2]


def main(out):
    geometry()
    out.mkdir()
    events,times=[],[]
    for seed in range(261721,261727):
        rows=[]
        for label in ("steady","fall"):
            for snr in (0,20):
                name=label+str(snr)
                options=config(label)
                options["snr"]=snr
                detectors=[]
                def build(mode):
                    est=Dual(mode)
                    if mode in ("switch","dual"):
                        detectors.append(est)
                    return est
                trace,t=simulate(seed,name,caps=(2.,),modes=("all","last4","switch","dual"),
                                 factory=build,**options)
                rows.extend(trace)
                times.extend(t)
                assert len(detectors)==2
                for est in detectors:
                    assert len(est.events)==120
                    for i,event in enumerate(est.events):
                        one,eight,keep=event if est.mode=="dual" else (event[0],None,int(event[1]))
                        events.append(dict(seed=seed,scenario=name,mode=est.mode,block_observed=i,
                                      score=one,score8=eight,reset=int(keep>0),kept=keep))
        save(out/f"seed_{seed}.csv",rows)
        print("validated",seed,len(rows))
    save(out/"events.csv",events)
    save(out/"timing.csv",times)


if __name__=="__main__":
    main(Path(sys.argv[1]))
