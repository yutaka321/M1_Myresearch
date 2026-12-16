"""Validate against archived dense results and a separate adjoint identity."""
import csv
import gzip
from pathlib import Path
import sys
import numpy as np
from engine import HERE, geometry, simulate, save, S, N, K, M, WEIGHT, basic_room, forward

archive=HERE.parent/"gain-ridge/results/obF2/blocks.csv.gz"


def main(out):
    out.mkdir()
    geometry()
    rng=np.random.default_rng(261690)
    adj=[]
    for shift in (0.,.28):
        for angle in (0.,np.pi/M):
            for A,_ in basic_room(shift,angle,.8):
                X=rng.standard_normal((N,K))
                w=rng.standard_normal(S*K)
                v=rng.standard_normal(2*M*N)
                a=(WEIGHT*(A@forward(w,X)))@v
                b=w@((A.T@(WEIGHT*v)).reshape(S,N)@X).ravel()
                adj.append(abs(a-b))
    assert max(adj)<1e-10
    print("adjoint maximum",max(adj))
    with gzip.open(archive,"rt") as fp:
        old={(float(r["cap"]),r["mode"],int(r["block"])):r for r in csv.DictReader(fp)
             if r["seed"]=="261681"}
    modes={"all":"fit20","truth":"matched"}
    fields=("ac_db","bz_nmse","dz_power","holdout_ac_db","holdout_bz_nmse","holdout_dz_power",
            "true_before","true_after","model_before","model_after","peak","max_l1","norm2")
    rows,_=simulate(261681,"fixed",(.8,.8),caps=(2.,.25),modes=tuple(modes))
    err={k:0. for k in (*fields,"estimate")}
    for r in rows:
        o=old[r["cap"],modes[r["mode"]],r["block"]]
        for k in fields+(("estimate",) if r["mode"]=="all" else ()):
            err[k]=max(err[k],abs(float(r[k])-float(o[k])))
        assert r["backtracks"]==int(o["backtracks"])
    print("matched",len(rows),"blocks with maximum errors",err)
    save(out/"checks.csv",[dict(field=k,maximum=v) for k,v in dict(adjoint=max(adj),**err).items()])
    assert len(rows)==480 and max(err.values())<1e-8


if __name__=="__main__":
    main(Path(sys.argv[1]))
