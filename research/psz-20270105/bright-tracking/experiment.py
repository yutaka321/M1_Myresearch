"""One split per invocation. Never use held points to choose a correction."""
from bright import (OLD,Path,sys,signal,summarize,add_metrics,check,read,save,simulate,
                    correct)


def run(out,folder,group,modes,correction=correct):
    check(folder)
    out.mkdir()
    people,parts,cases,label={
        "dev":([0,1],[20,21],["down"],"cbN2"),
        "quiet":([0,1],[20,21],["quiet"],"cbA"),
        "valid":([2,3],[20,21],["down"],"cbV"),
        "fresh":([2,3],[26,27],["down","quiet"],"cbI"),
        "repeat":([0],[20],["down"],"cbN2")}[group]
    archive=read(OLD/"results"/label/"summary.csv")
    pts,means,blocks,sources=[],[],[],[]
    maxerr=0.
    for p in people:
        for j in parts:
            raw,items,scale=signal(folder,p,j,"down")
            sources.extend(items)
            for sc in cases:
                ratio=.5 if sc=="quiet" else 1.
                x=raw*ratio
                for m in ["base","double",*modes]:
                    meta=dict(person=p,part=j,scenario=sc,method=m,scale=scale*ratio)
                    rec,b,sec=simulate(x,m,None if m=="base" else shadow,correction)
                    if m=="base":
                        shadow=b
                        extra=sec
                    else:
                        sec+=extra
                    a,r,t=summarize(x,meta,rec,b,sec)
                    add_metrics(r,rec)
                    for row in r:
                        prior,=[v for v in archive if v["method"]==("base" if m=="base" else "double")
                                and all(str(row[k])==v[k] for k in ("person","part","scenario","loc"))]
                        assert all(row[k]==prior[k] for k in ("source_sha256","target_sha256"))
                        if m in ("base","double"):
                            maxerr=max(maxerr,max(abs(float(prior[k])-row[k]) for k in
                                "output all_ac all_bz all_dz peak sdr si pesq_nb stoi".split()))
                            assert maxerr<1e-8,maxerr
                    pts.extend(a)
                    means.extend(r)
                    blocks.extend(t)
                    print(p,j,sc,m,"ok",flush=True)
                for name,rows in (("summary",means),("blocks",blocks),("points",pts),("sources",sources)):
                    save(out/(name+".csv"),rows)
    print("archived max error",maxerr)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4:] or ["radial","tap"])
