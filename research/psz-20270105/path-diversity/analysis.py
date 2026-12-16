"""Average by speaker, keeping failure counts and paired contrasts explicit."""
from pathlib import Path
from collections import defaultdict
import sys
from statistics import mean,stdev
from probes import read,save


def groups(rows,fields):
    d=defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in fields)].append(r)
    return d


def describe(rows,by,fields):
    result=[]
    for key,rr in groups(rows,by).items():
        row=dict(zip(by,key))
        row["n"]=len(rr)
        for k in fields:
            v=[float(r[k]) for r in rr if r[k] not in ("",None)]
            if k.endswith("_ms"):
                row[k+"_hits"]=len(v)
            if k in ("rises","model_rises","clip_samples","move_ms_hits","start_ms_hits"):
                row[k]=sum(v)
            else:
                row[k]=mean(v) if v else None
                row[k+"_sd"]=stdev(v) if len(v)>1 else None
        result.append(row)
    return result


def main(out,root):
    out.mkdir()
    def data(name,tag="summary"):
        return read(root/name/"data"/(tag+".csv"))
    core="tail_holdout_ac_db tail_holdout_bz_nmse tail_holdout_dz_power move_holdout_ms tail_si peak max_norm2 mean_output seconds".split()
    arms=sum([data(f"pd{j}") for j in (1,2,3)],[])
    assert len(arms)==15
    save(out/"probes.csv",describe(arms,["arm"],core+["first_path","second_path"]))
    fit=[]
    for grp in ("pdF0","pdF1"):
        rows=data(grp)
        fit+=describe([dict(group=grp,**r) for r in rows],["group","cap","mode"],
                     core+["first_path","second_path","rises","model_rises"])
        for _,rr in groups(rows,["seed","cap"]).items():
            assert len(rr)==3 and max(abs(float(r["cal_energy"])-float(rr[0]["cal_energy"])) for r in rr)<1e-12
            eq,rot,truth=rr
            assert float(rot["tail_holdout_ac_db"])>float(eq["tail_holdout_ac_db"])
            assert float(rot["tail_holdout_bz_nmse"])<float(eq["tail_holdout_bz_nmse"])
    save(out/"fitted.csv",fit)
    late=data("pdL1")+data("pdL2")
    save(out/"reverb.csv",describe(late,["db","mode"],core+["rises","model_rises","move_holdout_bz_nmse","move_holdout_dz_power"]))
    voice=[]
    fields=("pesq_nb sdr si stoi all_ac all_bz all_dz move_ac move_bz move_dz tail_ac tail_bz tail_dz "
            "peak max_l1 output seconds clip_samples rises move_ms start_ms").split()
    assigned=set()
    total=0
    for group,labels in [("dev",["pdS","pdE"]),("valid",["pdV"]),("level",["pdA2"])]:
        files={r["sha256"] for r in data(labels[0],"sources")}
        assert not assigned.intersection(files)
        assigned.update(files)
        for label in labels:
            points=data(label,"points")
            assert all(not r["missing"] for r in points)
            total+=len(points)
            for r in data(label):
                assert min(int(r[k+"_n"]) for k in ("pesq_nb","sdr","si","stoi"))==8
                assert int(r["clip_samples"])==int(r["rises"])==0
                r.update(group=group,level=r.get("level","nominal"))
                voice.append(r)
    print("unique source files",len(assigned),"point scores",total)
    by=["group","level","loc","person","method"]
    speakers=describe(voice,by,fields)
    assert all(r["n"]==2 for r in speakers)
    save(out/"speakers.csv",speakers)
    key=["group","level","loc","method"]
    averages=describe(speakers,key,fields+["move_ms_hits","start_ms_hits"])
    save(out/"means.csv",averages)
    paired=[]
    for _,rr in groups(speakers,by[:-1]).items():
        base=next(r for r in rr if r["method"]=="fixed")
        for r in rr:
            row={k:r[k] for k in by}
            row.update({"diff_"+k:r[k]-base[k] for k in ("pesq_nb","sdr","si","stoi","all_ac","all_bz")})
            row.update({"ratio_"+k:r[k]/base[k] for k in ("all_dz","output","seconds")})
            row["hits_change"]=r["move_ms_hits"]-base["move_ms_hits"]
            row["limits_ok"]=int(row["ratio_all_dz"]<=1.25 and row["ratio_output"]<=1.25 and
                                 row["ratio_seconds"]<=2 and row["diff_all_ac"]>=-1. and
                                 row["hits_change"]>=0 and r["max_l1"]<=2+1e-12)
            paired.append(row)
            if r["loc"]=="held" and r["method"]=="low":
                print(r["group"],r["level"],r["person"],*(round(row[k],5) for k in
                     ("diff_pesq_nb","diff_sdr","ratio_all_dz","ratio_output","limits_ok")))
    save(out/"paired.csv",paired)
    for r in averages:
        if r["loc"]=="held" and r["method"]=="low":
            print("means",r["group"],r["level"],r["pesq_nb"],r["sdr"])


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
