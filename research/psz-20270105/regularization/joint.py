"""Local VSS step with simultaneous global L2 and per-channel L1 budgets."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from dual import S,K,ref,save,CAPS
from dynamic import run_seed,METRICS

FRESH=(261631,261632,261633,261634)
BUDGET={"unregularized":None,"ball10":.10,"ball20":.20}


def project(y,cap,B):
    ball=lambda s:ref.project(y*s,cap)
    u=ball(1.)
    s=1.
    z=u
    if B is not None and u@u>B:
        def mismatch(x):
            v=ball(x)
            return v@v-B
        s=brentq(mismatch,0.,1.,xtol=2e-15,rtol=1e-14)
        z=ball(s)
    eta=1/s-1
    # Recover one L1 multiplier per channel from independent stationarity conditions.
    Z=z.reshape(S,K)
    residual=(y-(1+eta)*z).reshape(S,K)
    nu=np.max(abs(residual),axis=1)
    positive=np.abs(Z)>1e-13
    stationarity=np.where(positive,abs(residual-np.sign(Z)*nu[:,None]),
                          np.maximum(0,abs(residual)-nu[:,None]))
    size=np.sum(abs(Z),axis=1)
    stat=stationarity.max()
    comp=np.max(np.abs(nu*(size-cap)))
    if B is not None:
        comp=max(comp,abs(eta*(z@z-B)))
        assert z@z<=B+1e-12
    assert stat<=1e-8 and comp<=1e-8 and eta>=0 and size.max()<=cap+1e-12
    # Naive composition is feasible but in general is not the Euclidean projection.
    sequential=u if B is None or u@u<=B else np.sqrt(B/(u@u))*u
    improvement=.5*(np.sum((sequential-y)**2)-np.sum((z-y)**2))
    assert improvement>=-1e-12
    return z,eta,stat,comp,improvement


class Local:
    def __init__(self,seed):
        self.seed=seed
        self.rows=[]
        self.counts={}

    def __call__(self,mode,w,A,b,cap):
        B=BUDGET[mode]
        if B is not None:
            assert w@w<=B+1e-12
        r=A@w-b
        g=A.T@r
        ag=A@g
        assert ag@ag>0
        mu=(g@g)/(ag@ag)
        before=.5*(r@r)
        for count in range(41):
            v,eta,stat,comp,improvement=project(w-mu*g,cap,B)
            e=A@v-b
            after=.5*(e@e)
            gap=after-before+.25*np.sum((v-w)**2)/mu
            if gap<=1e-14:
                break
            mu*=.5
        else:
            raise ArithmeticError("joint line search failed")
        i=self.counts.get((mode,cap),0)
        self.counts[mode,cap]=i+1
        self.rows.append(dict(seed=self.seed,cap=cap,policy=mode,block=i,
              eta=eta,lam_local=eta/mu,stationarity_inf=stat,complementarity=comp,
              norm2=v@v,gap=gap,euclidean_saving=improvement))
        return v,dict(mu=mu,backtracks=count,gap=gap,before=before,after=after),eta/mu


def main(out):
    out.mkdir(exist_ok=False)
    summaries,blocks,times,audit=[],[],[],[]
    for seed in FRESH:
        callback=Local(seed)
        s,b,t=run_seed(seed,1.,None,policies=("fixed",*BUDGET),custom=callback,amps=(1.,))
        assert len(callback.rows)==720
        audit.extend(callback.rows)
        summaries.extend(s)
        blocks.extend(b)
        times.extend(t)
        print("verified",seed,flush=True)
    save(out/"joint.csv",summaries)
    save(out/"steps.csv",blocks)
    save(out/"kkt.csv",audit)
    save(out/"joint_time.csv",times)
    for cap in CAPS:
        for mode in ("fixed",*BUDGET):
            sel=[r for r in summaries if (r["phase"],r["policy"],r["cap"])==("tail",mode,cap)]
            rows=[r for r in audit if r["cap"]==cap and r["policy"]==mode]
            print(cap,mode,"tail",*[f"{np.mean([r[k] for r in sel]):.7g}" for k in METRICS[3:]],
                  "active",sum(r["eta"]>1e-12 for r in rows),
                  "composition worse",sum(r["euclidean_saving"]>1e-12 for r in rows))
    print("max",*[f"{k} {max(r[k] for r in audit):.6g}" for k in ("stationarity_inf","complementarity","gap")])


if __name__=="__main__":
    main(Path(sys.argv[1]))
