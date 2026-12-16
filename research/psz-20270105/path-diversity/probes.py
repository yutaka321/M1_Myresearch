"""Diagnostic excitation with equal per-sample energy during calibration."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"wall-tracking"))
import online as z
from engine import read,save,geometry,metrics,excitation,S,M,N,K

CUT=60*N
DURATION=20*N
INIT=.1
POWER=S*INIT**2
ARMS=("equal","shaped","rotate","opm","ideal")


def design(arm):
    if arm=="rotate":
        weights=np.eye(S)
    else:
        a=np.arange(S)*2*np.pi/S
        v=np.ones(S) if arm=="equal" else 1+.5*np.cos(a)
        weights=np.tile(v,(S,1))
    return weights*(np.sqrt(POWER)/np.linalg.norm(weights,axis=1,keepdims=True))


def run(seed,arm):
    x=excitation(seed,1.)[:,0]
    X=np.lib.stride_tricks.sliding_window_view(np.pad(x,(K+z.J-2,0)),K+z.J-1)[:,::-1]
    patterns=design(arm)
    cal=arm not in ("opm","ideal")
    ideal=arm=="ideal"
    history=np.zeros((S,z.J))
    w=np.zeros((S,K))
    w[:,0]=INIT
    data=[]
    model=None
    start=perf_counter()
    for block in range(120):
        if block in (0,60):
            h=z.plant(.28 if block else 0.,0.)
            hold=z.plant(.28 if block else 0.,np.pi/M)
            if cal or block==0:
                w.fill(0.)
                w[:,0]=INIT
                if not ideal:
                    model=z.Online(S*z.J,2*M)
        inside=cal and block%60<20
        p,ph=[np.empty((2*M,N)) for _ in range(2)]
        goal,gh=[np.empty((M,N)) for _ in range(2)]
        total=energy_error=norm_max=abs_max=l1=0.
        for j in range(N):
            t=block*N+j
            a=X[t]
            control=patterns[(t%CUT)//256] if inside else None
            emitted=control*x[t] if inside else w@a[:K]
            energy=emitted@emitted
            total+=energy
            if inside:
                energy_error=max(energy_error,abs(energy-POWER*x[t]**2))
            history[:,1:]=history[:,:-1].copy()
            history[:,0]=emitted
            u=history.ravel()
            p[:,j]=h@u
            ph[:,j]=hold@u
            goal[:,j]=h[:M,5*z.J:6*z.J]@a[:z.J]
            gh[:,j]=hold[:M,5*z.J:6*z.J]@a[:z.J]
            estimate=h if ideal else model.h
            err=p[:,j]-estimate@u
            if not inside:
                e=p[:,j].copy()
                e[:M]-=goal[:,j]
                w-=z.MU*((.5*e@estimate).reshape(S,z.J)@a[z.IDX])
            if not ideal:
                model.learn(u,err)
            used=control if inside else w
            abs_max=max(abs_max,np.max(abs(used)))
            norm_max=max(norm_max,np.sum(used**2))
            l1=max(l1,np.max(abs(control)) if inside else np.max(np.sum(abs(w),axis=1)))
            if not np.isfinite(w).all() or abs_max>100:
                raise ArithmeticError((seed,arm,t,"safety stop"))
        assert energy_error<1e-12
        test=metrics(ph,gh)
        ctrl=metrics(p,goal)
        ratio=np.linalg.norm(estimate-h)/np.linalg.norm(h)
        peak=np.max(abs(control)) if inside else np.max(abs(np.fft.rfft(w,4096)))
        row=dict(block=block,calibrating=int(inside),path=ratio,energy=total,
                 budget_error=energy_error,peak=peak,max_l1=l1,max_norm2=norm_max,
                 max_coeff=abs_max,**ctrl,**{"holdout_"+k:test[k] for k in
                    ("ac_db","bz_nmse","dz_power")})
        if not np.isfinite(list(row.values())).all():
            raise ArithmeticError((seed,arm,block,"nonfinite result"))
        data.append(row)
    seconds=perf_counter()-start
    report=dict(seed=seed,arm=arm,seconds=seconds,
           rank=int(np.linalg.matrix_rank(patterns)) if cal else None,
           budget_error=max(r["budget_error"] for r in data) if cal else None,
           first_path=data[19]["path"],second_path=data[79]["path"],
           last_path=data[-1]["path"],max_l1=max(r["max_l1"] for r in data),
           max_norm2=max(r["max_norm2"] for r in data),
           mean_output=sum(r["energy"] for r in data)/len(x),
           **z.summary(data))
    for phase,at in (("first",0),("second",60)):
        report[phase+"_energy"]=sum(r["energy"] for r in data[at:at+20])
        for k in ("ac_db","bz_nmse","dz_power"):
            for prefix in ("","holdout_"):
                report[phase+"_after_"+prefix+k]=np.mean([r[prefix+k] for r in data[at+20:at+30]])
    return data,report


def main(out,seed,arms):
    geometry()
    out.mkdir()
    records=[]
    for arm in arms or ARMS:
        assert arm in ARMS
        try:
            data,row=run(seed,arm)
        except ArithmeticError as e:
            print("stopped",seed,arm,str(e),flush=True)
            (out/(arm+"_stop.csv")).write_text("seed,arm,cause\n"+f'{seed},{arm},"{e}"\n')
            continue
        save(out/(arm+".csv"),data)
        records.append(row)
        save(out/"summary.csv",records)
        print(seed,arm,*(round(row[k],6) for k in ("first_path","second_path","tail_holdout_ac_db",
              "tail_holdout_bz_nmse","peak","seconds")),row["move_holdout_ms"])
    assert records


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
