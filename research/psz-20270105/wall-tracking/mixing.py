"""Separate model mixing from numerical error on a fixed-step FxLMS + RLS trial."""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np

import online as z
from engine import save,read,geometry,S

J=z.J
N=z.N
CUT=60*N
NVAR=S*J


def independent_fit(design,targets,learned):
    n=len(design)
    u=np.asarray(design)
    p=np.asarray(targets)
    decay=z.RHO**np.arange(n-1,-1,-1)
    weighted=u*np.sqrt(decay[:,None])
    gram=weighted.T@weighted
    gram.flat[::NVAR+1]+=z.DELTA*z.RHO**n
    rhs=u.T@(p*decay[:,None])
    batch=np.linalg.solve(gram,rhs)
    eig=np.linalg.eigvalsh(gram)
    rel=np.linalg.norm(batch-learned.T)/np.linalg.norm(batch)
    print("batch check",n,"cond",eig[-1]/eig[0],"relative error",rel)
    return dict(samples=n,condition=eig[-1]/eig[0],min_eigen=eig[0],relative_error=rel,
                rank_unregularized=int(sum((eig-z.DELTA*z.RHO**n)>eig[-1]*1.e-12)))


def run_case(seed,arm,checks):
    original=z.plant
    class Diagnostic(z.Online):
        def __init__(self,size,outputs):
            super().__init__(size,outputs,delta=.01 if arm=="delta" else z.DELTA)
            self.i=0
            self.design=[]
            self.target=[]
            self.truth=[original(0.,0.),original(.28,0.)]

        def learn(self,u,error):
            if arm=="base" and seed==261711 and self.i<CUT+N:
                p=self.truth[int(self.i>=CUT)]@u
                assert np.max(abs(self.h@u+error-p))<1e-9
                self.design.append(u.copy())
                self.target.append(p)
            super().learn(u,error)
            self.i+=1
            if arm=="base" and seed==261711 and self.i in (CUT,CUT+N):
                checks.append(independent_fit(self.design,self.target,self.h))
            if arm=="reset" and self.i==CUT:
                # Before sample CUT, keep controller and emitted history unchanged.
                self.P=np.eye(NVAR,order="F")/z.DELTA
                self.weight=1.
                self.h.fill(0.)

    def geometry_at(shift,offset):
        return original(0. if arm=="stationary" else shift,offset)
    with patch.object(z,"Online",Diagnostic),patch.object(z,"plant",geometry_at):
        return z.fxlms(seed,"opm",.5,1.)


def main(out,seed,source):
    geometry()
    out.mkdir()
    checks,table=[],[]
    for arm in ("base","stationary","reset","delta"):
        tr,perf=run_case(seed,arm,checks)
        save(out/(arm+".csv"),tr)
        result=z.summary(tr)
        if seed==261711 and arm=="base":
            ref=read(source/"opm_5.csv")
            assert len(ref)==len(tr)
            err=max(abs(float(r[k])-v) for r,m in zip(ref,tr) for k,v in m.items())
            print("maximum replay difference",err)
            assert err<1e-8
        table.append(dict(seed=seed,arm=arm,**result,**perf))
        print(seed,arm,"tail BZ",result["tail_holdout_bz_nmse"],"peak",result["peak"])
    save(out/"summary.csv",table)
    if checks:
        save(out/"checks.csv",checks)
        assert max(x["relative_error"] for x in checks)<1e-3


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
