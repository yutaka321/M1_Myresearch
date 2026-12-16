"""One known wall. Separate noncausal anchor diagnostics from lagged feedback."""
import gzip
import json
from functools import partial
from itertools import chain, product
from time import perf_counter
from unittest.mock import patch
from pathlib import Path
import sys

import numpy as np
from factorial import ref, geometry, save, S, K, N, M, HERE
from summary import describe, aggregate
from plant_mismatch import (microphone_pressure as pressure, held_geometry, metrics,
                            update, loss, WEIGHT, wall_plant, NEW_SEEDS, si_sdr)

PRIOR = HERE.parents[1]/"vss-fir/mismatch-evidence/reflection-080.json.gz"
SEEDS = {"archive": NEW_SEEDS, "fresh": (261681,261682,261683,261684), "repeat": (261681,)}
MODES = ("matched","direct_only","residual_corrected","current20","current0","lag",
         "fit","fit20")
TRUE = partial(wall_plant, coefficient=.8)
CAPS = (2.,.25)
TOL = 1e-13


def image(shift):
    return wall_plant(shift, coefficient=1.)[2:]


def plant_blocks(seed, plant):
    # prepare() binds its plant arrays on the first yield.
    stream = ref.prepare(seed)
    with patch.object(ref, "plant", plant):
        first = next(stream)
    return chain((first,),stream)


class State:
    def __init__(self):
        self.hist = np.zeros((S,N*120))
        self.w = np.zeros((S,K))
        self.w[:,0] = .1
        self.w = self.w.ravel()
        self.previous = np.zeros((2*M,N))
        self.cross = self.energy = 0.
        self.trace = []
        self.sec = 0.


def run(seed, archive):
    rng = np.random.default_rng(seed+500000)
    states = {k:State() for k in product(CAPS,MODES)}
    trio = zip(ref.prepare(seed),plant_blocks(seed,TRUE),plant_blocks(seed,image),strict=True)
    for i, ((_,md,_,pd,_),(start,mt,target,pt,windows),(_,mr,_,pr,_)) in enumerate(trio):
        assert start==i*N
        ad,at,ar = (x*WEIGHT[:,None] for x in (md,mt,mr))
        assert np.max(abs(at-ad-.8*ar)) < 1e-13
        ph,ht = held_geometry(start,windows,TRUE)
        noise = rng.standard_normal(target.shape)*np.sqrt(np.mean(target[:M]**2))
        for (cap,mode),st in states.items():
            w = st.w
            ot = pressure(pt,st.hist,past_only=True)
            bt = (target-ot).ravel()*WEIGHT
            begin = perf_counter()
            od = pressure(pd,st.hist,past_only=True)
            bd = (target-od).ravel()*WEIGHT
            beta = float(np.clip(st.cross/st.energy,0.,1.)) if st.energy>0 else 0.
            if mode == "matched":
                op,b = at,bt
            elif mode == "direct_only":
                op,b = ad,bd
            elif mode in ("residual_corrected","current20","current0"):
                # This simulated current-pressure anchor is not a live observation.
                factor = {"residual_corrected":0., "current20":.1,"current0":1.}[mode]
                op,b = ad,bt + (ad-at)@w - factor*noise.ravel()*WEIGHT
            elif mode == "lag":
                op,b = ad,bd-st.previous.ravel()*WEIGHT
            else:
                shadow = pressure(pr,st.hist,past_only=True)
                op = ad+beta*ar
                b = bd-beta*shadow.ravel()*WEIGHT
            v,mb,ma,mu,halves = update(op,b,w,cap)
            st.sec += perf_counter()-begin
            tb,ta = loss(at,bt,w),loss(at,bt,v)
            fir = v.reshape(S,K)
            st.hist[:,start:start+N] = fir @ windows[start:start+N].T
            p = pressure(pt,st.hist)
            begin = perf_counter()
            if mode in ("lag","fit","fit20"):
                error = p-pressure(pd,st.hist)
                if mode=="lag":
                    st.previous = error
                else:
                    if mode=="fit20":
                        error += .1*noise
                    z = pressure(pr,st.hist)
                    st.cross += float(np.sum(z*error))
                    st.energy += float(np.sum(z*z))
            st.sec += perf_counter()-begin
            stream = np.max(abs(p-(mt@v).reshape(target.shape)-ot))
            check = metrics(pressure(ph,st.hist),ht)
            m = metrics(p,target[:M])
            l1 = np.max(np.sum(abs(fir),axis=1))
            peak = np.max(abs(np.fft.rfft(fir,4096)))
            finite = np.isfinite([mb,ma,tb,ta,peak,l1,*m.values(),*check.values()]).all()
            if not finite or max(peak,l1)>cap+1e-12 or stream>1e-12 or ma>mb+TOL:
                raise ArithmeticError((seed,cap,mode,i,stream,ma-mb,l1,peak))
            st.trace.append(dict(seed=seed,cap=cap,mode=mode,block=i,**m,
                **{"holdout_"+k:check[k] for k in ("bz_nmse","ac_db","dz_power")},
                peak=peak,max_l1=l1,norm2=v@v,mu=mu,backtracks=halves,stream=stream,
                model_before=mb,model_after=ma,true_before=tb,true_after=ta,
                estimate=beta if mode.startswith("fit") else ""))
            st.w=v

    raw, cases, timing = [], [], []
    biggest=0.
    for (cap,mode),st in states.items():
        tr=st.trace
        raw.extend(tr)
        meta = dict(seed=seed,cap=cap,mode=mode)
        timing.append(dict(**meta,update_feedback_s=st.sec))
        if archive and mode in MODES[:3]:
            past=archive[seed,cap][mode]["blocks"]
            for a,b in zip(tr,past,strict=True):
                for k in ("ac_db","bz_nmse","dz_power","holdout_ac_db","holdout_bz_nmse",
                          "holdout_dz_power","model_before","model_after","true_before","true_after"):
                    biggest=max(biggest,abs(float(a[k])-b[k]))
                biggest=max(biggest,abs(a["peak"]-b["peak_gain"]))
            assert biggest<1e-8
        for loc in ("control","held"):
            vals=describe(tr,loc,True)
            vals.update(rises=sum(r["true_after"]>r["true_before"]+TOL for r in tr),
                       model_rises=sum(r["model_after"]>r["model_before"]+TOL for r in tr),
                       largest=max(0.,max(r["true_after"]-r["true_before"] for r in tr)),
                       control_si_sdr=si_sdr(tr[-10:]),
                       fitted_final=tr[-1]["estimate"] if mode.startswith("fit") else None)
            cases.append(dict(**meta,loc=loc,**vals))
    print("validated",seed,"archive max diff",biggest if archive else "n/a")
    return raw,cases,timing,tuple(vals)


def main(out,group):
    out.mkdir()
    geometry()
    archive={}
    if group=="archive":
        data=json.loads(gzip.decompress(PRIOR.read_bytes()))
        archive={(r["seed"],r["gain_cap"]):r["modes"] for r in data["cases"]}
    records,cases,timing=[],[],[]
    for seed in SEEDS[group]:
        r,c,t,keys=run(seed,archive)
        save(out/f"partial_{seed}.csv",r)
        records.extend(r)
        cases.extend(c)
        timing.extend(t)
    save(out/"blocks.csv",records)
    save(out/"by_input.csv",cases)
    for r in cases:
        for key in ("model_rises","rises"):
            r[key]=int(r[key])
    pool=aggregate(cases,("loc","cap","mode"),keys)
    save(out/"means.csv",pool)
    save(out/"timing.csv",timing)
    for r in pool:
        if r["loc"]=="held":
            print(r["cap"],r["mode"],r["rises"],r["move_joint_n"],
                *(round(r[k],6) for k in ("tail_ac","tail_bz")),round(1e5*r["tail_dz"],5),
                round(r["control_si_sdr"],4))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
