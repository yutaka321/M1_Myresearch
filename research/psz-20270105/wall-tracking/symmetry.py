"""Test mirror symmetry of summed paths and the observable subspace."""
from pathlib import Path
import sys
import numpy as np
from online import S,M,J,plant,geometry,save
from engine import read


def check(out,root):
    geometry()
    out.mkdir()
    rows=[]
    for shift in (0.,.28):
        for held in (0,1):
            h=plant(shift,held*np.pi/M).reshape(2*M,S,J)
            g=h.sum(axis=1)
            flip=(M//2-np.arange(M)-held)%M
            error=np.abs(g[:M]-g[M+flip]).max()
            floor=np.linalg.norm(h-h.mean(axis=1,keepdims=True))/np.linalg.norm(h)
            rows.append(dict(shift=shift,held=held,symmetry_error=error,path_floor=floor))
            print("mirror",shift,held,error,floor)
            assert error<1.e-12
    save(out/"mirror.csv",rows)
    records=[]
    for name in ("twH1","twH2"):
        path=root/name/"data"
        for x in read(path/"summary.csv"):
            tr=read(path/(x["arm"]+".csv"))
            assert len(tr)==120
            peak=max(abs(float(r["holdout_ac_db"])) for r in tr)
            rank=int(x["rank_subsample"])
            records.append(dict(seed=x["seed"],arm=x["arm"],rank=rank,maximum_abs_ac_db=peak,
                           tail_path=float(tr[-1]["relative_path_error"])))
            print(name,x["arm"],rank,peak)
    save(out/"empirical.csv",records)
    print("criteria",all(r["rank"]<=J and r["maximum_abs_ac_db"]<1e-6 for r in records))


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
