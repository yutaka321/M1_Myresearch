"""Check simultaneous projection and re-measure scaled curvature without amplitude labels."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from dual import L0,S,K,save,ref
from joint import project
from dynamic import run_seed,step


def small():
    rng=np.random.default_rng(261643)
    rows=[]
    for j in range(12):
        y=rng.normal(size=(2,3))*.6
        cap=.4
        budget=(.10,.20,.40)[j%3]
        padded=np.zeros((S,K))
        padded[:2,:3]=y
        z,eta,stat,comp,gain=project(padded.ravel(),cap,budget)
        target=abs(y).ravel()
        # For each coordinate the minimizer has the input sign or is zero.
        C=np.kron(np.eye(2),np.ones((1,3)))
        constraints=[dict(type="ineq",fun=lambda x:cap-C@x,jac=lambda x:-C),
                     dict(type="ineq",fun=lambda x:budget-x@x,jac=lambda x:-2*x)]
        sol=minimize(lambda x:.5*np.sum((x-target)**2),np.zeros(6),jac=lambda x:x-target,
                     constraints=constraints,method="SLSQP",bounds=[(0,None)]*6,
                     options={"maxiter":500,"ftol":1e-12})
        err=np.max(abs(z.reshape(S,K)[:2,:3]-np.sign(y)*sol.x.reshape(2,3)))
        assert sol.success and err<=1e-6, (j,sol.message,err)
        rows.append(dict(example=j,cap=cap,budget=budget,eta=eta,error=err,
                         stationarity=stat,comp=comp,sequential_cost_gap=gain))
    return rows


def main(out,caldir):
    out.mkdir(exist_ok=False)
    rows=small()
    print("SLSQP max error",max(r["error"] for r in rows),flush=True)
    save(out/"independent.csv",rows)
    cal=float((caldir/"calibration.txt").read_text())

    def direct(mode,w,A,b,cap):
        lam=L0*np.sum(A*A)/(A.shape[1]*cal)
        v,meta=step(w,A,b,cap,lam)
        return v,meta,lam

    checks=[]
    for seed in (261641,261642):
        phases,blocks,times=run_seed(seed,cal,None,policies=("direct",),custom=direct,amps=(.3,1.,1.7))
        checks.extend(r for r in phases if r["phase"]=="tail")
        worst=max(r["coeff_diff"] for r in phases)
        print("direct power",seed,"max delta",worst,flush=True)
        assert worst<=1e-8
    save(out/"direct.csv",checks)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
