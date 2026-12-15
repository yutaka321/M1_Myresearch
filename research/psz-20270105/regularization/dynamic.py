"""Projected VSS with three ridge policies. Compare control and held microphones."""
from itertools import product
from pathlib import Path
from time import perf_counter
import csv
import sys
import numpy as np
from dual import ref,save,L0,AMPS,CAPS,SEEDS,S,K,M,N

ZONE = np.repeat(np.repeat([1.,np.sqrt(ref.ALPHA)], M), N)
NORMALIZER = ZONE/np.sqrt(2*M*N)
METRICS = ("bz_nmse","ac_db","dz_normalized","holdout_bz_nmse","holdout_ac_db","holdout_dz_normalized")
PHASES = {"pre":slice(50,60),"move":slice(60,70),"tail":slice(110,120)}
CAL_SEED=261610


def power(A):
    return np.einsum("ij,ij->",A,A)/A.shape[1]


def calibration():
    return float(np.mean([power(mat*NORMALIZER[:,None]) for _,mat,*_ in ref.prepare(CAL_SEED)]))


def channels(offset_angle,start,windows):
    paths=[]
    target=np.zeros((M,N))
    for delay,h in ref.plant(.28 if start>=60*N else 0.,offset_angle):
        idx=start+np.arange(N)-delay[...,None]
        sample=np.maximum(idx,0)
        gains=h[...,None]*(idx>=0)
        paths.append((sample,gains))
        target+=gains[:M,5]*windows[sample[:M,5],0]
    return paths,target


def pressure(history, paths):
    taps=np.arange(S)[None,:,None]
    return sum(np.sum(gain*history[taps,sample],axis=1) for sample,gain in paths)


def metrics(output,target,amp,prefix):
    bright,dark=np.split(output,2)
    dz=np.mean(dark**2)
    return {prefix+"bz_nmse":np.mean((bright-target)**2)/np.mean(target**2),
            prefix+"ac_db":10*np.log10((np.mean(bright**2)+1e-15)/(dz+1e-15)),
            prefix+"dz_normalized":dz/amp**2}


def step(w,A,b,cap,lam):
    r=A@w-b
    g=A.T@r+lam*w
    gg=g@g
    before=.5*(r@r+lam*(w@w))
    if not gg:
        return w,dict(mu=0.,backtracks=0,gap=0.,before=before,after=before)
    ag=A@g
    mu=gg/(ag@ag+lam*gg)
    for count in range(41):
        v=ref.project(w-mu*g,cap)
        e=A@v-b
        after=.5*(e@e+lam*(v@v))
        demand=.25*np.sum((v-w)**2)/mu
        if after<=before-demand+1e-14:
            return v,dict(mu=mu,backtracks=count,gap=after-before+demand,before=before,after=after)
        mu*=.5
    raise ArithmeticError("line search failed")


def run_seed(seed,cal,control,policies=("fixed","known","trace"),custom=None,caps=CAPS,amps=AMPS):
    keys=list(product(caps,policies,amps))
    weights={key:np.zeros((120,S*K)) for key in keys}
    history={key:np.zeros((S,N*120)) for key in keys}
    records={key:[] for key in keys}
    times={key:0. for key in keys}
    init=np.zeros((S,K))
    init[:,0]=.1
    taps=np.arange(S)[None,:,None]
    shared_seconds=0.
    for start,mat,target,paths,windows in ref.prepare(seed):
        i=start//N
        A0=mat*NORMALIZER[:,None]
        begin=perf_counter()
        normalized=power(A0)/cal
        shared_seconds+=perf_counter()-begin
        cpaths,ctarget=channels(0.,start,windows)
        hpaths,htarget=channels(np.pi/M,start,windows)
        np.testing.assert_allclose(ctarget,target[:M],rtol=0,atol=1e-15)
        for a in amps:
            A=A0*a
            for key in (key for key in keys if key[2]==a):
                cap,mode,_=key
                hist=history[key]
                w=weights[key][i-1] if i else init.ravel()
                offset=np.zeros_like(target)
                for rel,idx,h in paths:
                    offset+=np.sum(h[...,None]*hist[taps,np.maximum(idx,0)]
                                   *(rel<0)*(idx>=0),axis=1)
                b=(a*target-offset).ravel()*ZONE/np.sqrt(N*2*M)
                begin=perf_counter()
                if custom is not None and mode not in ("fixed","trace","known"):
                    v,meta,lam=custom(mode,w,A,b,cap)
                else:
                    lam=L0*{"fixed":1.,"known":a*a,"trace":a*a*normalized}[mode]
                    v,meta=step(w,A,b,cap,lam)
                times[key]+=perf_counter()-begin
                weights[key][i]=v
                hist[:,start:start+N]=v.reshape(S,K)@(a*windows[start:start+N]).T
                control_out=pressure(hist,cpaths)
                held_out=pressure(hist,hpaths)
                l1=np.max(abs(v.reshape(S,K)).sum(axis=1))
                peak=np.max(abs(np.fft.rfft(v.reshape(S,K),4096,axis=1)))
                assert l1<=cap+1e-12 and peak<=cap+1e-12 and meta["gap"]<=1.001e-14
                records[key].append(dict(seed=seed,cap=cap,policy=mode,amp=a,block=i,
                    lam=lam,norm2=v@v,max_l1=l1,peak=peak,**meta,
                    **metrics(control_out,a*ctarget,a,""),**metrics(held_out,a*htarget,a,"holdout_")))
    summaries=[]
    for key in keys:
        cap,mode,a=key
        data=records[key]
        assert len(data)==120 and all(np.isfinite(list(row.values())[4:]).all() for row in data)
        gap=np.max(abs(weights[key]-weights[cap,mode,1.]))
        if mode in ("known","trace"):
            assert gap<=1e-8
        for phase,window in PHASES.items():
            summaries.append(dict(seed=seed,cap=cap,policy=mode,amp=a,phase=phase,
                coeff_diff=gap,maximum_gain=max(r["peak"] for r in data),
                activations=sum(r["max_l1"]>=cap-1e-12 for r in data),
                halvings=sum(r["backtracks"] for r in data),
                **{name:np.mean([r[name] for r in data[window]]) for name in (*METRICS,"lam","norm2")}))
    if control is not None:
        ctrl=(2.,"fixed",1.)
        baseline=np.load(control/f"baseline_{seed}.npy",allow_pickle=False)
        with (control/f"control_{seed}.csv").open() as f:
            rows=list(csv.DictReader(f))
        delta=np.max(abs(baseline-weights[ctrl]))
        delta_m=max(abs(float(r[m.replace("dz_normalized","dz_power")])-ours[m])
                    for r,ours in zip(rows,records[ctrl],strict=True) for m in METRICS)
        print("reference",seed,"max coefficient and metric error",delta,delta_m,flush=True)
        assert delta<=1e-8 and delta_m<=1e-8
    timing=[dict(seed=seed,cap=k[0],policy=k[1],amp=k[2],update_s=sec,shared_trace_s=shared_seconds)
            for k,sec in times.items()]
    return summaries,[r for data in records.values() for r in data],timing


def main(out,control):
    out.mkdir(exist_ok=False)
    cal=calibration()
    print("calibration",CAL_SEED,cal,flush=True)
    (out/"calibration.txt").write_text(f"{cal:.17g}\n")
    summaries,blocks,times=[],[],[]
    for seed in SEEDS:
        s,b,t=run_seed(seed,cal,control)
        summaries.extend(s)
        blocks.extend(b)
        times.extend(t)
    save(out/"dynamic.csv",summaries)
    save(out/"blocks.csv",blocks)
    save(out/"timing.csv",times)
    for cap,mode,a in product(CAPS,("fixed","known","trace"),AMPS):
        sub=[r for r in summaries if (r["cap"],r["policy"],r["amp"],r["phase"])==(cap,mode,a,"tail")]
        print(cap,mode,a,"holdout",*[f"{np.mean([r[m] for r in sub]):.7g}" for m in METRICS[3:]],
              "max delta",max(r["coeff_diff"] for r in sub))
    print("max gap, total backtracks",max(r["gap"] for r in blocks),sum(r["backtracks"] for r in blocks))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
