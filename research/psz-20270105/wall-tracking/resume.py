"""Complete the two untouched arms after the unguarded arm hit the safety stop."""
from pathlib import Path
import sys
from engine import save,geometry
from blind import run,z


def main(out,seed):
    geometry()
    out.mkdir()
    records=[]
    for arm in ("blind","stationary"):
        tr,perf,events=run(seed,arm)
        save(out/(arm+".csv"),tr)
        record=dict(seed=seed,arm=arm,**z.summary(tr),**perf,resets=len(events),
                    samples=" ".join(str(n) for n,_ in events),
                    energy_ratios=" ".join(str(e) for _,e in events))
        records.append(record)
        save(out/"summary.csv",records)
        print(seed,arm,record["tail_holdout_bz_nmse"],record["peak"],len(events),events[:5])


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
