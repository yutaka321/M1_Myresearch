"""Check trials against pre-set criteria. Group by speaker before averaging."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,stdev
import sys
from common import save,read,HERE

MAIN="sdD sdE sdO sdOther sdEV sdV sdZ2a sdZ2b sdZ3a sdZ3b sdF sdB".split()
VAL="sdZ2a sdZ2b sdZ3a sdZ3b".split()
KEYS="pesq_nb sdr si stoi all_ac all_dz all_bz output seconds change_ac change_bz move_ac move_bz tail_ac tail_bz".split()


def get(root,label,name):
    return read(root/label/"data"/(name+".csv"))


def group(rows,keys):
    g=defaultdict(list)
    for row in rows:
        g[tuple(row[k] for k in keys.split())].append(row)
    return g


def avg(rows,key):
    return mean(float(r[key]) for r in rows) if rows[0][key]!="" else None


def hits(rows,k):
    return sum(bool(r[k]) for r in rows)


def check(root,rows):
    for key,rr in group(rows,"person part scenario loc").items():
        assert len({r["source_sha256"] for r in rr})==1
        assert len({r["target_sha256"] for r in rr})==1
        assert len({r["method"] for r in rr})==len(rr)
    previous=HERE.parent/"path-diversity"/"results"
    used={r["sha256"] for lab in ("pdS","pdV","pdA2") for r in read(previous/lab/"sources.csv")}
    new=[r["sha256"] for lab in ("sdD","sdEV") for r in get(root,lab,"sources")]
    assert not used.intersection(new) and len(set(new))==len(new)
    print("unique raw recordings",len(new),"intersection with archived trials",len(used.intersection(new)))
    for key in ("points","summary","blocks"):
        n=0
        def trim(rr):
            return [{k:v for k,v in t.items() if k!="seconds"} for t in rr]
        for a,b,methods in (("sdD","sdR",("base","low","memory")),("sdE","sdER",("both",))):
            ref=[r for r in get(root,a,key) if r["person"]=="0" and r["part"]=="20"
                 and r["method"] in methods]
            assert trim(ref)==trim(get(root,b,key))
            n+=len(ref)
        print("identical except timing",key,n)
    pts=[r for name in MAIN for r in get(root,name,"points")]
    assert all(not r["missing"] for r in pts)
    assert len(pts)==8*len(rows)
    print("point assessments",len(pts),"clip count",sum(int(r["clip_samples"]) for r in rows))
    blocks=[r for lab in MAIN for r in get(root,lab,"blocks")]
    assert len(blocks)==60*len(rows)
    for k in ("d1","d2","gap","check","max_emit","l1","peak"):
        t=[float(r[k]) for r in blocks if r.get(k)]
        print(k,len(t),max(t))
    print("minimum denominator",min(float(r["min_denom"]) for r in blocks if r.get("min_denom")))
    print("relative path errors at end",[float(r["path_error"]) for r in blocks
                                       if r["method"]=="rls" and r["block"]=="119"])
    for mode in ("both","budget"):
        b=[r for r in blocks if r["method"]==mode]
        print(mode,len(b),"legacy increases",sum(float(r["legacy_delta"])>1e-13 for r in b),
              "new increases",sum(float(r["after"])>float(r["before"])+1e-13 for r in b))
        if mode=="budget":
            print("min balance",min(float(r["balance"]) for r in b),
                  "limited",sum(float(r["factor"])<1 for r in b))
    return blocks


def statistics(rows,out):
    g=group(rows,"split scenario loc method person")
    speakers=[]
    for (split,sc,loc,m,p),rs in g.items():
        ref=g[split,sc,loc,"base",p]
        assert len(rs)==2 and len(ref)==2
        stats=dict(split=split,scenario=sc,loc=loc,method=m,person=p,n=len(rs))
        for k in KEYS:
            v=avg(rs,k)
            stats[k]=v
            stats["diff_"+k]=v-avg(ref,k) if v is not None else None
        for k in ("seconds","output","all_dz"):
            stats["ratio_"+k]=stats[k]/avg(ref,k) if stats[k] is not None else None
        stats.update(move=hits(rs,"move_ms"),start=hits(rs,"start_ms"),
                     max_gain=max(float(t["peak"]) for t in rs),
                     max_l1=max(float(t["max_l1"]) for t in rs))
        reasons=[]
        for key in ("sdr","pesq_nb"):
            if stats["diff_"+key]<=0:
                reasons.append(key)
        for key in ("output","all_dz"):
            if stats["ratio_"+key]>1.25+1e-12:
                reasons.append(key)
        if stats["diff_all_ac"] < -1:
            reasons.append("ac")
        if stats["move"]<hits(ref,"move_ms"):
            reasons.append("tracking")
        if stats["ratio_seconds"] is None or stats["ratio_seconds"]>2:
            reasons.append("timing")
        if stats["max_l1"]>2+1e-12 or any(int(r["clip_samples"]) or float(r["max_emit"])>=1 for r in rs):
            reasons.append("level")
        stats["failed"]=" ".join(reasons) if m not in ("base","frozen","ideal","rls") else "reference"
        speakers.append(stats)
    save(out/"speakers.csv",speakers)
    pool=[]
    for (split,sc,loc,m),rs in group(speakers,"split scenario loc method").items():
        assert len(rs)==2
        stat=dict(split=split,scenario=sc,loc=loc,method=m,n_speakers=2,
                  n_series=sum(t["n"] for t in rs),start=sum(t["start"] for t in rs),
                  move=sum(t["move"] for t in rs),max_gain=max(t["max_gain"] for t in rs),
                  worst_output=max(t["ratio_output"] for t in rs),worst_dz=max(t["ratio_all_dz"] for t in rs),
                  failed=" ".join(str(t["person"])+"/"+t["failed"] for t in rs if t["failed"]))
        for key in KEYS:
            for k in (key,"diff_"+key):
                v=[t[k] for t in rs if t[k] is not None]
                stat[k]=mean(v) if v else None
                stat["sd_"+k]=stdev(v) if v else None
        pool.append(stat)
    save(out/"means.csv",pool)
    paired=[]
    for (p,i,loc),rs in group([r for r in rows if r["split"]=="valid"],"person part loc").items():
        by={r["method"]:r for r in rs}
        for mode,row in by.items():
            d=dict(person=p,part=i,loc=loc,method=mode)
            for k in KEYS:
                d[k]=float(row[k])-float(by["base"][k]) if row[k] else None
            d["output_ratio"]=float(row["output"])/float(by["base"]["output"])
            paired.append(d)
    save(out/"paired_vs_base.csv",paired)


def main(root,out):
    rows=[dict(r,split="dev" if int(r["person"])<2 else "valid")
          for lab in MAIN for r in get(root,lab,"summary")]
    blocks=check(root,rows)
    out.mkdir()
    statistics(rows,out)
    bands=[]
    for (loc,m),rr in group(get(root,"sdF","bands"),"loc method").items():
        bands.append(dict(loc=loc,method=m,**{k:avg(rr,k) for k in list(rr[0])[7:]}))
    save(out/"bands.csv",bands)
    for sc in ("quiet","down"):
        b=[r for r in blocks if r["method"]=="budget" and r["scenario"]==sc]
        print(sc,"limited",sum(float(r["factor"])<1 for r in b),
              "increases",sum(float(r["after"])>float(r["before"])+1.e-13 for r in b))


if __name__=="__main__":
    main(Path(sys.argv[2]),Path(sys.argv[1]))
