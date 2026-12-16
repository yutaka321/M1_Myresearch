"""Aggregate first within each source. Never count blocks or microphones as replicates."""
from pathlib import Path
import sys
import statistics as stats

from engine import read, bucket, save, si_sdr, arrival

KEYS=("scenario","cap","mode","loc")
COMPARE=("post_mae","move_mae","move_ac","move_bz","move_dz","post_bz","post_dz",
         "tail_bz","tail_dz","tail_ac","rises","post_si","move_hit","peak")
PERIOD={"pre":slice(50,60),"move":slice(60,70),"post":slice(60,120),"tail":slice(110,120)}


def hit(values,n):
    return next((32*i for i in range(n,len(values)+1) if all(values[i-n:i])),None)


def cell(trace, loc):
    assert [int(r["block"]) for r in trace]==list(range(120))
    def get(k):
        return [float(r[k]) for r in trace]
    prefix="" if loc=="control" else "holdout_"
    ac,bz,dz=(get(prefix+k) for k in ("ac_db","bz_nmse","dz_power"))
    beta=get("abs_error")
    out={}
    for tag,idx in PERIOD.items():
        for k,v in [("ac",ac),("bz",bz),("dz",dz),("mae",beta)]:
            out[tag+"_"+k]=stats.mean(v[idx])
        out[tag+"_si"]=float(si_sdr([{k:float(r[k]) for k in ("bright_power","target_power",
                                      "bright_target_cross")} for r in trace[idx]]))
    for phase,start in (("start",0),("move",60)):
        sl=slice(start,start+60)
        times=arrival(ac[sl],bz[sl])
        for k,t in zip(("","ac_","bz_"),times,strict=True):
            out[phase+"_"+k+"hit"]=int(t is not None)
            out[phase+"_"+k+"ms"]=t
    t=hit([x<=.05 for x in beta[60:]],3)
    out["beta_hit"]=int(t is not None)
    out["beta_ms"]=t
    diff=[a-b for a,b in zip(get("true_after"),get("true_before"))]
    cap=float(trace[0]["cap"])
    out.update(rises=sum(d>1e-13 for d in diff),post_rises=sum(d>1e-13 for d in diff[60:]),
               model_rises=sum(a>b+1e-13 for a,b in zip(get("model_after"),get("model_before"))),
               peak=max(get("peak")),max_norm2=max(get("norm2")),max_l1=max(get("max_l1")),
               active=sum(x>=cap-1e-12 for x in get("max_l1")),
               violations=sum(x>cap+1e-12 for x in get("max_l1")),
               halvings=sum(get("backtracks")),max_rise=max(0.,max(diff)))
    return out


def analyze(out, folders):
    out.mkdir()
    cases, timing = [], {}
    for folder in folders:
        for row in read(folder/"timing.csv"):
            timing[tuple(row[k] for k in ("seed","scenario","cap","mode"))]=float(row["update_feedback_s"])
        for path in sorted(folder.glob("seed_*.csv")):
            for group,tr in bucket(read(path),("seed","scenario","cap","mode")).items():
                for loc in ("held","control"):
                    values=cell(tr,loc)
                    values["seconds"]=timing[group]
                    cases.append(dict(seed=group[0],scenario=group[1],cap=group[2],mode=group[3],
                                      loc=loc,**values))
    assert len(cases)==len(timing)*2
    save(out/"by_input.csv",cases)
    avg, paired=[],[]
    base={(r["scenario"],r["cap"],r["loc"],r["seed"]):r for r in cases if r["mode"]=="all"}
    for group,rr in bucket(cases,KEYS).items():
        meta=dict(zip(KEYS,group))
        summary=dict(**meta,inputs=len(rr))
        for k in values:
            v=[r[k] for r in rr if r[k] is not None]
            if k.endswith("_hit") or k in ("rises","model_rises","post_rises","active","violations","halvings"):
                summary[k]=sum(v)
            else:
                summary[k]=stats.mean(v) if v else None
                summary[k+"_sd"]=stats.stdev(v) if len(v)>1 else None
                if k in ("peak","max_norm2","max_rise","max_l1"):
                    summary[k+"_max"]=max(v)
        avg.append(summary)
        if meta["mode"]!="all":
            for k in COMPARE:
                d=[r[k]-base[r["scenario"],r["cap"],r["loc"],r["seed"]][k] for r in rr]
                paired.append(dict(**meta,metric=k,n=len(d),mean=stats.mean(d),
                   sd=stats.stdev(d) if len(d)>1 else None,negative=sum(x<0 for x in d),
                   positive=sum(x>0 for x in d)))
        if group[1]=="2.0" and group[3]=="held":
            print(*group[:3],"beta hits",summary["beta_hit"],"time",summary["beta_ms"],
                  "move MAE, NMSE, DZ",*(round(summary[k]*scale,6) for k,scale in
                  (("move_mae",1),("move_bz",1),("move_dz",1e5))),
                  "rise",summary["rises"],"audio hits",summary["move_hit"])
    save(out/"means.csv",avg)
    save(out/"vs_all.csv",paired)


if __name__=="__main__":
    analyze(Path(sys.argv[1]),[Path(x) for x in sys.argv[2:]])
