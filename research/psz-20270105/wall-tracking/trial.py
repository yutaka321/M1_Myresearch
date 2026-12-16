"""Predefined single-wall trials. One row per seed, cap, estimator and block."""
import sys
from pathlib import Path
from engine import geometry,save,simulate

STEPS={"steady":(.8,.8),"fall":(.8,.35),"rise":(.35,.8)}


def trials(out, seeds, scenarios):
    out.mkdir()
    geometry()
    timing=[]
    for seed in seeds:
        rows=[]
        for name,kw in scenarios.items():
            values,t=simulate(seed,name,**kw)
            assert len(values)==len(t)*120
            rows.extend(values)
            timing.extend(t)
        save(out/f"seed_{seed}.csv",rows)
        print("complete",seed,"blocks",len(rows),"max gap",max(r["gap"] for r in rows),
              "halvings",sum(r["backtracks"] for r in rows))
    save(out/"timing.csv",timing)


if __name__=="__main__":
    groups={"A":range(261691,261694),"B":range(261694,261697),"repeat":[261691]}
    trials(Path(sys.argv[1]),groups[sys.argv[2]],{n:dict(betas=b) for n,b in STEPS.items()})
