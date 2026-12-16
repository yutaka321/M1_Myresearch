"""Fresh inputs, no search. Test the interior bound identified in the grid."""
from pathlib import Path
import sys
from factorial import run_seed,save,geometry,Sweep
from summary import describe,aggregate,bucket


def main(out):
    out.mkdir()
    geometry()
    cases,raw,times=[],[],[]
    for seed in range(261671,261679):
        _,rows,t=run_seed(seed,1.,None,policies=("base",),custom=Sweep(seed),caps=(2.,.5,.25),amps=(1.,))
        for (cap,),trace in bucket(rows,("cap",)).items():
            for loc in ("control","held"):
                values=describe(trace,loc,nonideal=False)
                cases.append(dict(seed=seed,loc=loc,cap=cap,**values))
        raw.extend(rows)
        times.extend(t)
        print("seed",seed,"done")
    pooled=aggregate(cases,("loc","cap"),values)
    save(out/"by_input.csv",cases)
    save(out/"means.csv",pooled)
    save(out/"blocks.csv",raw)
    save(out/"timing.csv",times)
    for item in pooled:
        print(*(item[k] for k in ("loc","cap","start_joint_n","move_joint_n",
                                    "tail_ac","tail_ac_sd","tail_bz","tail_dz")))


if __name__=="__main__":
    main(Path(sys.argv[1]))
