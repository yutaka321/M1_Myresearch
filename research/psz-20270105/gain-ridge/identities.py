"""One-step examples with 128-tap padding and unit-design Hessian."""
from pathlib import Path
import sys
import numpy as np
from factorial import S,K,step,save


def main(out):
    out.mkdir()
    w=np.zeros(S*K)
    A=np.eye(S*K)
    result=[]
    for x in [(1.,1.), (2.,1.)]:
        b=w.copy()
        b[:2]=x
        lam=sum(x)-1.
        cap,_=step(w,A,b,1.,0.)
        ridge,_=step(w,A,b,10.,lam)
        np.testing.assert_allclose(ridge,b/(1+lam),atol=1e-15)
        np.testing.assert_allclose(cap[:2],(.5,.5) if x[0]==1 else (1.,0.),atol=1e-15)
        result.append(dict(b1=x[0],b2=x[1],ridge=lam,p1=cap[0],p2=cap[1],
                           r1=ridge[0],r2=ridge[1],distance=np.linalg.norm(cap-ridge)))
    save(out/"identity.csv",result)
    rng=np.random.default_rng(261669)
    errors=[]
    for _ in range(100):
        x=rng.normal(size=(1,S*K))
        w=rng.normal(size=S*K)*.001
        b=rng.normal(size=1)
        v,meta=step(w,x,b,2.,0.)
        expected=w+x.ravel()*(b-x@w)/np.sum(x*x)
        assert meta["backtracks"]==0
        errors.append(np.max(abs(v-expected)))
    print("rank one NLMS max error",max(errors))
    assert max(errors)<1e-12


if __name__=="__main__":
    main(Path(sys.argv[1]))
