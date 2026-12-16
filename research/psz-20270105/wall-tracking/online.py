"""Short common-geometry benchmark, following Zhao & Burnett (ICA 2022), Table 1."""
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from scipy.linalg.blas import dsymv, dsyr
from engine import (S, M, N, K, ref, geometry, save, excitation, metrics,
                    simulate, arrival, si_sdr)

RHO, DELTA, MU = .99995, 1e-5, .001
J=128
IDX=np.arange(K)[None,:]+np.arange(J)[:,None]


class Online:
    """P(n) = rho**n Q(n). Only the lower triangle of P is stored and read."""
    def __init__(self,size,outputs,delta=DELTA,rho=RHO):
        self.P=np.eye(size,order="F")/delta
        self.h=np.zeros((outputs,size))
        self.weight=1.
        self.rho=rho
        self.min_denom=np.inf

    def learn(self,u,error):
        self.weight*=self.rho
        v=dsymv(1.,self.P,u,lower=1)
        denom=self.weight+u@v
        if not np.isfinite(denom) or denom<=0:
            raise ArithmeticError("RLS denominator")
        self.min_denom=min(self.min_denom,denom)
        gain=v/denom
        self.h+=error[:,None]*gain
        self.P=dsyr(-1./denom,v,lower=1,a=self.P,overwrite_a=1)

    def full(self):
        return (np.tril(self.P)+np.tril(self.P,-1).T)/self.weight


def check(out):
    rng=np.random.default_rng(261710)
    report=[]
    for rho,delta in [(RHO,DELTA),(.9,.1)]:
        model=Online(12,4,delta,rho)
        design=rng.normal(size=(48,12))*.07
        response=rng.normal(size=(48,4))*.03
        for i,(u,y) in enumerate(zip(design,response),1):
            model.learn(u,y-model.h@u)
            w=rho**np.arange(i-1,-1,-1)
            x=design[:i]
            gram=x.T@(w[:,None]*x)+delta*rho**i*np.eye(12)
            expected=np.linalg.solve(gram,x.T@(w[:,None]*response[:i]))
            q=model.full()
            report.append(dict(rho=rho,delta=delta,n=i,denom_min=model.min_denom,
                h_err=np.max(abs(expected-model.h.T)),symmetry=np.max(abs(q-q.T)),
                inverse_residual=np.max(abs(gram@q-np.eye(12)))))
    h=rng.normal(size=(2*M,S*J))
    x=rng.normal(size=J+K-1)
    e=rng.normal(size=2*M)
    gradient=(e@h).reshape(S,J)@x[IDX]
    literal=sum(e[m]*(h[m].reshape(S,J)@x[IDX]) for m in range(2*M))
    gerr=np.max(abs(gradient-literal))
    for field in ("h_err","symmetry","inverse_residual"):
        error=max(r[field] for r in report)
        print(field,error)
        assert error<1e-8
    print("min denominator",min(r["denom_min"] for r in report),"gradient",gerr)
    assert gerr<1e-8
    save(out/"unit.csv",report)


def plant(shift,offset):
    h=np.zeros((2*M,S*J))
    for lag,gain in ref.plant(shift,offset):
        assert lag.max()<J
        h[np.arange(2*M)[:,None],np.arange(S)*J+lag]+=gain
    return h


def fxlms(seed,mode,kappa,init):
    signal=excitation(seed,1.)[:,0]
    xx=np.lib.stride_tricks.sliding_window_view(np.pad(signal,(K+J-2,0)),K+J-1)[:,::-1]
    w=np.zeros((S,K))
    w[:,0]=init
    h0,h1=plant(0.,0.),plant(.28,0.)
    test=[plant(pos,np.pi/M) for pos in (0.,.28)]
    online=Online(S*J,2*M) if mode=="opm" else None
    history=np.zeros((S,J))
    p=np.zeros((2*M,N))
    ph=np.zeros_like(p)
    targets=np.zeros((M,N))
    held_targets=np.zeros_like(targets)
    factors=np.repeat([kappa,1-kappa],M)
    data=[]
    subsample=[]
    tic=perf_counter()
    for i in range(120):
        truth=h1 if i>=60 else h0
        held=test[int(i>=60)]
        estimates=online.h if online else (truth if mode=="ideal" else h0)
        prediction=power=0.
        max_coeff=0.
        l1=0.
        for j in range(N):
            n=i*N+j
            x=xx[n]
            # All pressures are formed from the stored emissions before changing w.
            history[:,1:]=history[:,:-1].copy()
            history[:,0]=w@x[:K]
            u=history.ravel()
            if mode=="opm" and n%8==0:
                subsample.append(u.copy())
            p[:,j]=truth@u
            ph[:,j]=held@u
            targets[:,j]=truth[:M,5*J:6*J]@x[:J]
            held_targets[:,j]=held[:M,5*J:6*J]@x[:J]
            residual=p[:,j].copy()
            residual[:M]-=targets[:,j]
            error=p[:,j]-estimates@u
            prediction+=error@error
            power+=p[:,j]@p[:,j]
            # Contract with microphone errors first. FxLMS uses the old estimate.
            correction=((residual*factors)@estimates).reshape(S,J)
            max_coeff=max(max_coeff,abs(w).max())
            l1=max(l1,np.sum(abs(w),axis=1).max())
            w-=MU*(correction@x[IDX])
            if not np.isfinite(w).all() or abs(w).max()>100:
                raise ArithmeticError((seed,kappa,init,mode,n,"unstable"))
            if online:
                online.learn(u,error)
        ctl=metrics(p,targets)
        test_values=metrics(ph,held_targets)
        data.append(dict(block=i,**ctl,
            **{"holdout_"+k:test_values[k] for k in ("ac_db","bz_nmse","dz_power")},
            prediction_ratio=prediction/max(power,1e-30),
            relative_path_error=np.linalg.norm(estimates-truth)/np.linalg.norm(truth),
            max_coeff=max_coeff,max_l1=l1,norm2=np.sum(w*w),
            peak=abs(np.fft.rfft(w,4096)).max()))
    seconds=perf_counter()-tic
    extra={"seconds":seconds,"rank_subsample":None,"min_denom":None,"symmetry":None}
    if online:
        sv=np.linalg.svd(np.array(subsample),compute_uv=False)
        q=online.full()
        extra.update(rank_subsample=int(sum(sv>1e-6*sv[0])),
                     min_denom=online.min_denom,symmetry=np.max(abs(q-q.T)))
    return data,extra


def summary(rows):
    def at(loc,start):
        r=rows[start:start+60]
        return arrival([b[loc+"ac_db"] for b in r],[b[loc+"bz_nmse"] for b in r])[0]
    values={}
    for loc in ("","holdout_"):
        for key in ("bz_nmse","ac_db","dz_power"):
            data=np.array([b[loc+key] for b in rows])
            values["tail_"+loc+key]=data[-10:].mean()
            values["move_"+loc+key]=data[60:70].mean()
        for name,start in (("start",0),("move",60)):
            values[name+"_"+loc+"ms"]=at(loc,start)
    last=rows[-10:]
    ref_energy=sum(a["target_power"] for a in last)
    signal=sum(a["bright_power"] for a in last)
    # Report ratios of the summed energies separately from average block metrics.
    values.update(tail_si=si_sdr(last),peak=max(b["peak"] for b in rows),
        control_energy_error_db=10*np.log10(sum(a["bz_nmse"]*a["target_power"] for a in last)/ref_energy),
        control_energy_ac_db=10*np.log10(signal/sum(a["dz_power"] for a in last)))
    return values


def main(out,trial):
    out.mkdir()
    geometry()
    if trial=="test":
        check(out)
        return
    seed=261711 if trial=="paper" else int(trial)
    summary_rows=[]
    for kappa in ((.2,.5,.8) if trial=="paper" else (.5,)):
        for mode in (("opm",) if trial=="paper" else ("ideal","stale","opm","vss")):
            init=1. if trial=="paper" else .1
            if mode=="vss":
                tic=perf_counter()
                rows,_=simulate(seed,"direct",(0.,0.),caps=(2.,),modes=("truth",))
                extra=dict(seconds=perf_counter()-tic,rank_subsample=None,min_denom=None,symmetry=None)
            else:
                rows,extra=fxlms(seed,mode,kappa,init)
            tag=f"{mode}_{int(10*kappa)}" if mode!="vss" else mode
            save(out/(tag+".csv"),rows)
            row=dict(seed=seed,mode=mode,kappa=kappa if mode!="vss" else None,init=init,
                     **summary(rows),**extra)
            summary_rows.append(row)
            print(seed,tag,"seconds",round(extra["seconds"],2),"held tail",
                  *(round(row[k],7) for k in ("tail_holdout_ac_db","tail_holdout_bz_nmse",
                                               "tail_holdout_dz_power")),"move",row["move_holdout_ms"])
    save(out/"summary.csv",summary_rows)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
