"""Additional disjoint recordings from validation speakers."""
from controller import sys,Path,save,signal,simulate,summarize,check,OLD,read


def main(out,folder):
    check(folder)
    out.mkdir()
    pts,results,blocks,sources=[],[],[],[]
    prior={r['sha256'] for name in ("sdD","sdV") for r in read(OLD/"results"/name/"sources.csv")}
    prior.update(r['sha256'] for name in ("pdS","pdV","pdA2")
                 for r in read(OLD.parent/"path-diversity/results"/name/"sources.csv"))
    for person in (2,3):
        for part in (26,27):
            raw,items,scale=signal(folder,person,part,"down")
            for t in items:
                assert t['sha256'] not in prior
                prior.add(t['sha256'])
            sources.extend(items)
            for scenario,mult in (("down",1.),("quiet",.5)):
                x=raw*mult
                base=simulate(x,"base")
                for mode in ("base","line","double"):
                    meta=dict(person=person,part=part,scenario=scenario,method=mode,scale=scale*mult)
                    rec,b,seconds=base if mode=="base" else simulate(x,mode,base[1])
                    p,s,t=summarize(x,meta,rec,b,seconds+(0 if mode=="base" else base[2]))
                    pts.extend(p)
                    results.extend(s)
                    blocks.extend(t)
                print(person,part,scenario,"done",flush=True)
                for title,rr in (("points",pts),("summary",results),("blocks",blocks),("sources",sources)):
                    save(out/(title+".csv"),rr)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
