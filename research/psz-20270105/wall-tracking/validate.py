"""Cross-check paired runs, stop locations and denominators before release."""
from pathlib import Path
from statistics import mean,stdev
import json
import sys
from engine import save,read


def main(out,root):
    out.mkdir()
    def rows(label,kind):
        return read(root/label/"data"/(kind+".csv"))
    for original,replay,seed in [("twA","twR",261691),("twXA","twXR",261701)]:
        f=f"seed_{seed}"
        assert rows(original,f)==rows(replay,f)
        print("identical",seed,len(rows(original,f)))
    base=[]
    for group,total in (("twS",21600),("twXS",23040),("twDS",11520)):
        cells=[r for r in rows(group,"by_input") if r["loc"]=="held"]
        assert 120*len(cells)==total
        assert all(r["violations"]==r["model_rises"]=="0" for r in cells)
        assert all(r["inputs"]=="6" for r in rows(group,"means"))
        print(group,total,"max L1 excess",max(float(r["max_l1"])-float(r["cap"]) for r in cells),
              "true rises",sum(int(r["rises"]) for r in cells))
    for mode in ("ideal","stale","opm","vss"):
        data=[r for name in ("twZ1","twZ2","twZ3") for r in rows(name,"summary")
              if r["mode"]==mode]
        assert len(data)==3
        d=dict(mode=mode,inputs=len(data),move_hits=sum(bool(r["move_holdout_ms"]) for r in data))
        for key in ("tail_holdout_bz_nmse","tail_holdout_ac_db","tail_holdout_dz_power",
                    "move_holdout_bz_nmse","tail_si","peak","seconds"):
            x=[float(r[key]) for r in data]
            d[key]=mean(x)
            d[key+"_sd"]=stdev(x)
        base.append(d)
    save(out/"direct.csv",base)
    events=rows("twD","events")
    for name in ("steady0","steady20","fall0","fall20"):
        for mode in ("dual","switch"):
            seq=[r for r in events if r["scenario"]==name and r["mode"]==mode]
            assert len(seq)==720
            fired=[r for r in seq if int(r["reset"])]
            print(name,mode,len(fired),len(set(r["seed"] for r in fired)),
                  [int(r["block_observed"]) for r in fired])
    stops=[]
    for i in (1,2):
        log=root/("twG"+str(i))
        run=json.loads((log/"run.json").read_text())
        assert run["status"]=="failure"
        line=(log/"stderr.txt").read_text().strip().splitlines()[-1]
        assert "ArithmeticError" in line and "unstable" in line
        n=int(line.split(",")[-2])
        seed=261714+i
        assert str(seed) in line
        stops.append(dict(seed=seed,arm="base",stop_sample=n,after_move_s=(n-7680)/4000,
                          status="safety_stop",tail_nmse=None,peak=None))
        for r in rows("twH"+str(i),"summary"):
            assert int(r["seed"])==seed
            stops.append(dict(seed=seed,arm=r["arm"],stop_sample=None,after_move_s=None,
                 status="finished",tail_nmse=r["tail_holdout_bz_nmse"],peak=r["peak"]))
    save(out/"safety.csv",stops)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
