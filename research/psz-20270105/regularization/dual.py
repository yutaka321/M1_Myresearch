"""L2 budgets on frozen full-scale FIR blocks. The l1 cap is diagnostic here."""
from pathlib import Path
import csv
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "vss-fir"))
import compare as ref

S, K, M, N = ref.SPEAKERS, ref.TAPS, ref.MICS, ref.BLOCK
SEEDS = (261621, 261622, 261623, 261624)
AMPS = (.25, 1., 4.)
CAPS = (2., .25)
BUDGETS = (.05, .1, .2)
PROBES = (0, 59, 60, 119)
L0 = ref.RIDGE
assert (S,K,M,N,ref.FS,ref.CHANGE,ref.BLOCKS,ref.ALPHA,L0)==(10,128,8,128,4000,60,120,2.5,1e-4)


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def solve(d, c, B):
    """d are squared singular values and c=V.T@A.T@b. Minimum-norm solution at zero."""
    if B<=0:
        raise ValueError("positive squared-norm budget required")
    cutoff = max(d.max()*len(d)*np.finfo(float).eps,0.)
    y0 = np.divide(c,d,out=np.zeros_like(c),where=d>cutoff)
    if y0@y0<=B:
        return 0., y0
    def mismatch(lam):
        if lam==0.:
            return y0@y0-B
        y=c/(d+lam)
        return y@y-B
    upper = 2*np.linalg.norm(c)/np.sqrt(B)
    lam=brentq(mismatch,0.,upper,xtol=1e-20,rtol=1e-13)
    return lam,c/(d+lam)


def toy():
    # Same operator, spectrum and budget. Changing the target activates the constraint.
    d=np.array([1.,0.])
    cases=[]
    for target in (.1,1.,2.):
        lam, y=solve(d,np.array([target,0.]),.25)
        np.testing.assert_allclose([lam,y[0],y[1]],[max(0.,2*target-1),min(.5,target),0.],atol=1e-13)
        cases.append(dict(target=target,B=.25,lam=lam,w1=y[0],w2=y[1]))
    return cases


class Snapshots:
    preserve_loss=True

    def __init__(self,seed):
        self.i=-1
        self.seed=seed
        self.rows=[]
        self.trace=[]

    def __call__(self,w,candidate,A,b,matrix,offset,cap):
        self.i+=1
        self.trace.append(candidate.copy())
        if self.i not in PROBES:
            return candidate,{}
        H=A.T@A
        h=A.T@b
        d,V=eigh(H,driver="evd",check_finite=True)
        assert d.min()>-1e-12
        d=np.maximum(d,0)
        c=V.T@h
        for B in BUDGETS:
            lam0,z0=solve(d,c,B)
            assert lam0>0  # the tested snapshots all require the constraint
            for a in AMPS:
                # Re-solve with scaled eigenvalues and right hand side; check original residuals.
                lam,z=solve(d*a*a,c*a*a,B)
                v=V@z
                vi=v.reshape(S,K)
                err=A@v-b
                stat=np.linalg.norm(a*a*(A.T@err)+lam*v)/(a*a*np.linalg.norm(h))
                rel_B=abs(v@v-B)/B
                rel_lambda=abs(lam/(a*a*lam0)-1)
                fixed=V@((a*a*c)/(a*a*d+L0))
                l1=np.max(np.sum(abs(vi),axis=1))
                self.rows.append(dict(seed=self.seed,block=self.i,budget=B,amp=a,lam=lam,
                    norm2=v@v,fixed_norm2=fixed@fixed,stationarity=stat,relative_budget=rel_B,
                    relative_scaling=rel_lambda,delta_coeff=np.max(abs(z-z0)),max_l1=l1,
                    maximum_fft_gain=np.max(abs(np.fft.rfft(vi,4096,axis=1))),
                    half_mse=.5*a*a*(err@err)))
                assert max(stat,rel_B,rel_lambda)<1e-7
        return candidate,{}


def main(out):
    out.mkdir(exist_ok=False)
    save(out/"toy.csv",toy())
    all_rows=[]
    for seed in SEEDS:
        check=Snapshots(seed)
        runs=ref.run(2.,16,seed=seed,initial_gain=.1,base_methods=("theoretical",),
            theoretical_refiners={"audit":check},precomputed_fixed_step=1.,evaluate_holdout=True)
        assert runs["blocks"]["theoretical"]==runs["blocks"]["audit"]
        assert len(check.rows)==len(PROBES)*len(AMPS)*len(BUDGETS)
        all_rows.extend(check.rows)
        # Scratch traces allow an independent coefficient-by-coefficient control check.
        np.save(out/f"baseline_{seed}.npy",np.array(check.trace),allow_pickle=False)
        save(out/f"control_{seed}.csv",runs["blocks"]["theoretical"])
        print(seed,len(check.rows),"roots, max residual",max(r["stationarity"] for r in check.rows),flush=True)
    save(out/"dual.csv",all_rows)
    for B in BUDGETS:
        rows=[r for r in all_rows if r["budget"]==B and r["amp"]==1.]
        print("B",B,"lambda min/median/max",np.quantile([r["lam"] for r in rows],[0,.5,1]),
              "l1 violations",*[sum(r["max_l1"]>cap+1e-12 for r in rows) for cap in CAPS])
    print("max", {key:float(max(r[key] for r in all_rows)) for key in
                  ("stationarity","relative_budget","relative_scaling","delta_coeff")})


if __name__=="__main__":
    main(Path(sys.argv[1]))
