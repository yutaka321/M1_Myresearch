"""Blind residual-based path reset. Only diagnostic labels use the movement time."""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import online as z
from engine import save,geometry


def run(seed,arm):
    original=z.plant
    events=[]

    class Guard(z.Online):
        def __init__(self,size,outputs):
            super().__init__(size,outputs)
            self.age=self.index=0

        def learn(self,u,error):
            if arm!="base" and self.age>=256:
                measured=self.h@u+error
                power=measured@measured
                if power>1e-12 and (error@error)>.25*power:
                    events.append((self.index,float(error@error/power)))
                    self.P=np.eye(len(u),order="F")/z.DELTA
                    self.weight=1.
                    self.h.fill(0.)
                    self.age=0
                    error=measured
            super().learn(u,error)
            self.index+=1
            self.age+=1

    def plant(shift,offset):
        return original(0. if arm=="stationary" else shift,offset)
    with patch.object(z,"Online",Guard),patch.object(z,"plant",plant):
        tr,perf=z.fxlms(seed,"opm",.5,1.)
    return tr,perf,events


def main(out,seed):
    geometry()
    out.mkdir()
    records=[]
    for arm in ("base","blind","stationary"):
        tr,perf,events=run(seed,arm)
        save(out/(arm+".csv"),tr)
        record=dict(seed=seed,arm=arm,**z.summary(tr),**perf,resets=len(events),
                    samples=" ".join(str(n) for n,_ in events),
                    energy_ratios=" ".join(str(e) for _,e in events))
        records.append(record)
        save(out/"summary.csv",records)
        print(seed,arm,record["tail_holdout_bz_nmse"],record["peak"],len(events),events[:5])


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
