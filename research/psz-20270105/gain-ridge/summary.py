"""Predeclared recovery endpoints. Pair by input, including right-censoring."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import sys

from factorial import save

UNITS = ("ac", "bz", "dz")


def read(f):
    with f.open() as fp:
        return list(csv.DictReader(fp))


def bucket(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def arrival(ac, nmse):
    def first(mask):
        for end in range(5, len(mask)+1):
            if all(mask[end-5:end]):
                return 32*end
        return None
    a = [x >= 8 for x in ac]
    b = [x <= .35 for x in nmse]
    return first([u and v for u,v in zip(a,b,strict=True)]), first(a), first(b)


def describe(trace, loc, nonideal=False):
    assert [int(r["block"]) for r in trace] == list(range(120))
    def col(k):
        return [float(r[k]) for r in trace]
    prefix = "" if loc=="control" else "holdout_"
    dz = "dz_power" if nonideal else "dz_normalized"
    ac, bz, dark = (col(prefix+k) for k in ("ac_db", "bz_nmse", dz))
    result = {}
    for phase,start in [("start",0),("move",60)]:
        times = arrival(ac[start:start+60], bz[start:start+60])
        for name,t in zip(("joint","ac","bz"),times,strict=True):
            result[phase+"_"+name+"_n"] = int(t is not None)
            result[phase+"_"+name+"_ms"] = t
    for var, y in zip(UNITS, (ac,bz,dark),strict=True):
        for period,idx in [("pre",50),("move",60),("tail",110)]:
            result[period+"_"+var] = mean(y[idx:idx+10])
            result[period+"_"+var+"_sd"] = stdev(y[idx:idx+10])
    result.update(peak=max(col("peak")), active=sum(x >= float(trace[0]["cap"])-1e-12
                  for x in col("max_l1")), max_norm2=max(col("norm2")),
                  tail_norm2=mean(col("norm2")[-10:]), halvings=sum(col("backtracks")))
    if not nonideal:
        result.update(speaker_hits=sum(col("active_speakers")),
                      tail_motion=mean(col("motion")[-10:]))
    return result


def aggregate(items, keys, measures):
    out=[]
    for group,rr in bucket(items,keys).items():
        q = dict(zip(keys,group))
        q["inputs"] = len(rr)
        for k in measures:
            v = [r[k] for r in rr if r[k] is not None]
            if k.endswith("_n") or k in ("active","speaker_hits","halvings","rises","reject"):
                q[k] = sum(v)
            else:
                q[k] = mean(v) if v else None
                q[k+"_between_sd"] = stdev(v) if len(v)>1 else None
                if k in ("peak","max_norm2"):
                    q[k+"_worst"] = max(v)
        out.append(q)
    return out


def main(out,work):
    out.mkdir()
    cases,probes = [],[]
    for k in ("gx1","gx2"):
        data = work/k/"data"
        rows = read(data/"blocks.csv")
        assert len(rows) == 7680
        probes.extend(read(data/"probes.csv"))
        for (seed,cap,lam),trace in bucket(rows,("seed","cap","lam")).items():
            for loc in ("control","held"):
                meta = dict(seed=int(seed),cap=float(cap),lam=float(lam),loc=loc)
                vals = describe(trace,loc)
                cases.append(dict(**meta,**vals))
    assert len(cases)==256
    save(out/"by_input.csv",cases)
    pooled=aggregate(cases,("cap","lam","loc"),vals)
    save(out/"means.csv",pooled)
    contrasts=[]
    for (seed,loc),rr in bucket(cases, ("seed","loc")).items():
        x={(r["cap"],r["lam"]):r for r in rr}
        for field in ("tail_ac","tail_ac_sd","tail_bz","tail_dz","move_bz","peak",
                      "start_joint_n","move_joint_n","move_joint_ms","start_joint_ms","tail_motion"):
            def diff(g1,l1,g0,l0):
                a,b=x[g1,l1][field],x[g0,l0][field]
                return a-b if a is not None and b is not None else None
            atbase=diff(.25,1e-4,2.,1e-4)
            strong=diff(.25,.0016,2.,.0016)
            contrasts.append(dict(seed=seed,loc=loc,field=field,cap_base=atbase,
                 cap_strong=strong,lambda_loose=diff(2.,.0016,2.,1e-4),
                 interaction=None if atbase is None or strong is None else strong-atbase))
    save(out/"paired.csv",contrasts)
    report=[]
    for (loc,field),rr in bucket(contrasts, ("loc","field")).items():
        for contrast in ("cap_base","cap_strong","lambda_loose","interaction"):
            v=[r[contrast] for r in rr if r[contrast] is not None]
            report.append(dict(loc=loc,field=field,effect=contrast,pairs=len(v),
                    mean=mean(v) if v else None,sd=stdev(v) if len(v)>1 else None,
                    negative=sum(c<0 for c in v),positive=sum(c>0 for c in v)))
    save(out/"effects.csv",report)
    for r in pooled:
        if r["loc"]=="held":
            print("G",r["cap"],r["lam"],"reached",r["start_joint_n"],r["move_joint_n"],
                  "AC,SD,BZ,DZ,peak",*(round(r[z],7) for z in
                   ("tail_ac","tail_ac_sd","tail_bz","tail_dz","peak_worst")),"active",r["active"])
    for ridge in (4e-4,.0016):
        v=[float(r["cosine"]) for r in probes if float(r["ridge"])==ridge and r["cosine"]]
        print("probes",ridge,len(v),min(v),mean(v),max(v))
    for name in ("blocks.csv","probes.csv"):
        rep=read(work/"gx3/data"/name)
        assert rep==[r for r in read(work/"gx1/data"/name) if r["seed"]=="261661"]
    print("first input replicated")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
