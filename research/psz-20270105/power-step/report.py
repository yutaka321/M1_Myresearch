"""Check trials against pre-set criteria. Group by speaker before averaging."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,stdev
import sys
from controller import save,read,HERE,OLD

MAIN="cbD cbA cbN cbN2 cbV cbI".split()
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


def statistics(rows,out,root):
    g=group(rows,"split scenario loc method person")
    speakers=[]
    for (split,sc,loc,m,p),rs in g.items():
        ref=g[split,sc,loc,"base",p]
        if rs[0]["run"] in ("cbA","cbN2"):
            ref=[r for r in get(root,rs[0]["run"],"summary") if r["method"]=="base"
                 and r["scenario"]==sc and r["loc"]==loc and r["person"]==p]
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

def fetch(root,key):
    rows=[]
    for lab in MAIN:
        for row in get(root,lab,key):
            if lab in ("cbA","cbN2") and row["method"]=="base":
                continue
            split="fresh" if lab=="cbI" else ("valid" if lab=="cbV" else "dev")
            rows.append(dict(row,split=split,run=lab))
    return rows


def compare(root):
    for name in ("summary","blocks","points"):
        n=0
        ref={k:get(root,k,name) for k in ("cbD","cbA")}
        for r in get(root,"cbR",name):
            src="cbA" if r["method"] in ("start","double","joint") else "cbD"
            keys="person part method scenario".split()
            keys+=["loc","mic"] if name=="points" else (["block"] if name=="blocks" else ["loc"])
            matching=[t for t in ref[src] if all(t[k]==r[k] for k in keys)]
            assert len(matching)==1
            assert all(r[k]==v for k,v in matching[0].items() if k!="seconds")
            n+=1
        print("repeated",name,n)


def longest(mask):
    run=best=0
    for v in mask:
        run=run+1 if v else 0
        best=max(run,best)
    return best


def details(blocks,rows,out):
    diag=[]
    tracks=[]
    for (split,sc,mode),rr in group(blocks,"split scenario method").items():
        def change(r):
            return float(r["after"])-float(r["before"])
        def common(r):
            return float(r["common"]) if r.get("common") else change(r)
        def excess(r):
            return float(r["old_excess"] or 0)
        def old_bad(r):
            return excess(r)>0
        growing=[r for r in rr if change(r)>1.e-13]
        skip0=[r for r in rr if r["block"]!="0"]
        diag.append(dict(split=split,scenario=sc,method=mode,n=len(rr),
            over=sum(old_bad(r) for r in rr),over_tol=sum(excess(r)>1.e-12 for r in rr),
            active=sum(r["kind"]!="free" for r in rr),shrunk=sum(r["kind"]=="shrink" for r in rr),
            no_line=sum(r["kind"]!="free" and not r["t_line"] for r in rr) if mode!="post" else None,
            gap=sum(float(r["gap"])>1.e-14 for r in rr),rises=len(growing),
            rises_old_bad=sum(old_bad(r) for r in growing),
            common_rises=sum(common(r)>1.e-13 for r in rr),
            common_after_first=sum(common(r)>1.e-13 for r in skip0),
            total=sum(max(common(r),0.) for r in rr),later=sum(max(common(r),0.) for r in skip0),
            min_balance=min(float(r["balance"]) for r in rr) if rr[0]["balance"] else None))
        for (person,part),series in group(rr,"person part").items():
            assert len(series)==120
            for loc in ("control","held"):
                orig,=[r for r in rows if (r["person"],r["part"],r["scenario"],r["method"],r["loc"])
                       ==(person,part,sc,mode,loc)]
                tag=loc+"_"
                after=series[60:]
                ok=[float(t[tag+"target"])>float(orig["all_target"])*1e-4 for t in after]
                ac=[v and float(t[tag+"ac"] or "-inf")>=8 for t,v in zip(after,ok)]
                bz=[v and float(t[tag+"bz"] or "inf")<=.35 for t,v in zip(after,ok)]
                joint=[x and y for x,y in zip(ac,bz)]
                assert bool(orig["move_ms"])==(longest(joint)>=5)
                tracks.append(dict(split=split,scenario=sc,method=mode,person=person,part=part,loc=loc,
                        valid=sum(ok),ac=sum(ac),bz=sum(bz),joint=sum(joint),run_ac=longest(ac),
                        run_bz=longest(bz),run_joint=longest(joint),ms=orig["move_ms"]))
    save(out/"loss.csv",diag)
    save(out/"tracking.csv",tracks)


def main(out,root):
    rows=fetch(root,"summary")
    blocks=fetch(root,"blocks")
    pts=fetch(root,"points")
    assert all(not r["missing"] for r in pts)
    assert len(pts)==8*len(rows) and len(blocks)==60*len(rows)
    print("points",len(pts),"blocks",len(blocks),"clips",sum(int(r["clip_samples"]) for r in rows))
    print("max audit diff",max(float(t["check"]) for t in blocks))
    print("max gain, l1, emit",*[max(float(t[k]) for t in blocks) for k in ("peak","l1","max_emit")])
    print("min balance",min(float(t["balance"]) for t in blocks if t["balance"]))
    print("independent sources",len(get(root,"cbI","sources")))
    compare(root)
    out.mkdir()
    details(blocks,rows,out)
    for tag in ("sdZ2a","sdZ2b","sdZ3a","sdZ3b"):
        for t in read(OLD/"results"/tag/"summary.csv"):
            rows.append(dict(t,split="valid",run=tag))
    paired=[]
    for (p,part,sc,loc),rr in group(rows,"person part scenario loc").items():
        assert len(set(t["source_sha256"] for t in rr))==len(set(t["target_sha256"] for t in rr))==1
        assert len(set(t["method"] for t in rr))==len(rr)
        base,=[t for t in rr if t["method"]=="base"]
        for t in rr:
            if t["method"]=="base":
                continue
            d=dict(split=t["split"],person=p,part=part,scenario=sc,loc=loc,method=t["method"])
            d.update({key:float(t[key])-float(base[key]) for key in KEYS})
            if t["run"] in ("cbA","cbN2"):
                match,=[r for r in get(root,t["run"],"summary") if r["method"]=="base" and
                        (r["person"],r["part"],r["scenario"],r["loc"])==(p,part,sc,loc)]
                assert all(match[k]==base[k] for k in base if k not in ("seconds","run","split"))
                d["seconds"]=float(t["seconds"])-float(match["seconds"])
            d["output_ratio"]=float(t["output"])/float(base["output"])
            paired.append(d)
    save(out/"paired.csv",paired)
    statistics(rows,out,root)
    timings=[]
    for tag in ("cbTime","cbTV"):
        for r in get(root,tag,"summary"):
            split="dev" if tag=="cbTime" else ("valid" if int(r["part"])<26 else "fresh")
            timings.append(dict(r,split=split,scenario=r.get("scenario","quiet")))
    by_person=group(timings,"split scenario method person")
    results=[]
    for (split,sc,m,p),rr in by_person.items():
        ref=by_person[split,sc,"base",p]
        results.append(dict(split=split,scenario=sc,method=m,person=p,
                wall=avg(rr,"wall"),ratio=avg(rr,"wall")/avg(ref,"wall"),
                cpu_ratio=avg(rr,"cpu")/avg(ref,"cpu")))
    save(out/"times.csv",results)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
