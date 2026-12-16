"""Test a lagged change detector and expose its response to a missing wall."""
from functools import partial
from pathlib import Path
import sys
import numpy as np
from engine import (geometry,simulate,save,propagation,Estimator,
                    ref,S,M,wall_plant,H)


class Detector(Estimator):
    def __init__(self,mode):
        super().__init__(mode)
        self.variance_sum=0.
        self.events=[]

    def observe(self,z,e):
        if self.mode!="switch":
            super().observe(z,e)
            return
        c,d=float(z@e),float(z@z)
        if d<=1e-24:
            self.events.append((0.,False))
            return
        residual=e-(c/d)*z
        var=float(residual@residual)/(len(z)-1)
        # Under independent noise, Var(sum(z'e)) is the sum of var*energy.
        C,D=self.stats
        score=0.
        if D>0:
            se=np.sqrt(var/d+self.variance_sum/(D*D))
            score=abs(c/d-C/D)/max(se,1e-15)
        trigger=bool(score>5.)
        self.events.append((float(score),trigger))
        if trigger:
            self.stats[:]=0.
            self.variance_sum=0.
        self.stats+=np.array([c,d])
        self.variance_sum+=var*d


def bounce(shift,angle,ys,gain):
    a=2*np.pi*np.arange(S)/S
    images=np.column_stack((5+2*np.cos(a),ys))
    phi=2*np.pi*np.arange(M)/M+angle
    ring=.2*np.column_stack((np.cos(phi),np.sin(phi)))
    mics=np.vstack([ring+[x,4.5+shift] for x in (4.6,5.4)])
    distance=np.linalg.norm(mics[:,None]-images[None],axis=2)
    samples=ref.FS*distance/343.
    delay=samples.astype(int)
    h=gain/(4*np.pi*distance)
    assert delay.max()+1<=H
    return ((delay,h*(1-(samples-delay))),(delay+1,h*(samples-delay)))


def mixed_room(shift,angle,beta,kind):
    d=ref.plant(shift,angle)
    y=4+2*np.sin(2*np.pi*np.arange(S)/S)
    truth=wall_plant(shift,angle,coefficient=beta)
    image=wall_plant(shift,angle,coefficient=1.)[2:]
    if kind=="offset":
        image=bounce(shift,angle,.06-y,1.)
    if kind in ("second","third"):
        a=.45
        truth+=bounce(shift,angle,16-y,a)
        if kind=="third":
            for loc,g in ((16+y,a*beta),(y-16,a*beta),
                          (-16-y,a*beta*beta),(32-y,a*a*beta)):
                truth+=bounce(shift,angle,loc,g)
    return propagation(d),propagation(image),propagation(truth)


SCENARIOS=("steady","fall","rise","loud_noise","quiet","offset","second","third")
MODES=("truth","all","last4","switch")


def config(name):
    options=dict(betas={"steady":(.8,.8),"rise":(.35,.8)}.get(name,(.8,.35)),
                 snr=0. if name=="loud_noise" else 20.,scale=.25 if name=="quiet" else 1.)
    if name in ("offset","second","third"):
        options["make_room"]=partial(mixed_room,kind=name)
    return options


def main(out,group):
    out.mkdir()
    geometry()
    times,events=[],[]
    for seed in {"A":range(261701,261704),"B":range(261704,261707),
                 "repeat":[261701]}[group]:
        rows=[]
        for name in SCENARIOS:
            detectors=[]
            def build(mode):
                est=Detector(mode)
                if mode=="switch":
                    detectors.append(est)
                return est
            r,t=simulate(seed,name,caps=(2.,),modes=MODES,factory=build,**config(name))
            assert len(detectors)==1 and len(detectors[0].events)==120
            for i,(score,trigger) in enumerate(detectors[0].events):
                events.append(dict(seed=seed,scenario=name,block_observed=i,
                                  score=score,reset=int(trigger)))
            rows.extend(r)
            times.extend(t)
        save(out/f"seed_{seed}.csv",rows)
        print("validated",seed,len(rows),"max gap",max(r["gap"] for r in rows))
    save(out/"events.csv",events)
    save(out/"timing.csv",times)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
