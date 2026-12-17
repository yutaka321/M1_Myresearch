"""One split; source audio and waveforms stay in memory."""
from controller import (Path,sys,OLD,check,read,save,signal,summarize,simulate)
from vss import simulate as oldbase
import numpy as np


def main(out,folder,split,modes):
    check(folder)
    out.mkdir()
    people,parts,cases={"dev":([0,1],[20,21],["quiet"]),"normal":([0,1],[20,21],["down"]),
        "valid":([2,3],[20,21],["down"]),"repeat":([0],[20],["quiet"]),
        "other":([0,1],[20,21],["steady","late","up"])}[split]
    points,summary,blocks,sources=[],[],[],[]
    for person in people:
        for part in parts:
            for sc in cases:
                x,items,gain=signal(folder,person,part,"down" if sc=="quiet" else sc)
                if sc=="quiet":
                    x*=.5
                    gain*=.5
                if sc==cases[0]:
                    sources.extend(items)
                base=simulate(x,"base")
                for method in ["base",*modes]:
                    meta=dict(person=person,part=part,scenario=sc,method=method,scale=gain)
                    shared=method not in ("base","both")
                    rec,trace,seconds=base if method=="base" else simulate(x,method,base[1] if shared else None)
                    if shared:
                        seconds+=base[2]
                    p,r,b=summarize(x,meta,rec,trace,seconds)
                    if sc in ("quiet","down") and (method in ("base","both") or
                                                  (method=="post" and person<2)):
                        label="sdB" if sc=="quiet" or method=="post" else (
                               ("sdD" if person<2 else "sdV") if method=="base" else
                               ("sdE" if person<2 else "sdEV"))
                        archive=read(OLD/"results"/label/"summary.csv")
                        for row in r:
                            orig,=[t for t in archive if t["method"]==("budget" if method=="post" else method)
                                   and all(t[k]==str(row[k]) for k in ("person","part","scenario","loc"))]
                            assert all(orig[k]==row[k] for k in ("source_sha256","target_sha256"))
                            keys="output all_ac all_bz all_dz peak sdr si pesq_nb stoi".split()
                            delta=max(abs(float(orig[k])-row[k]) for k in keys)
                            assert delta<1.e-8,(method,delta)
                    points.extend(p)
                    summary.extend(r)
                    blocks.extend(b)
                    print(person,part,sc,method,"complete",flush=True)
                for name,rows in (("summary",summary),("points",points),("blocks",blocks),("sources",sources)):
                    save(out/(name+".csv"),rows)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4:] or ["both","post","line","plane"])
