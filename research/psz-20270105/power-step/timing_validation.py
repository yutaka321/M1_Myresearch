"""Time the same control loop on validation inputs after selection."""
from timing import cycle
from controller import np,sys,Path,operator,read,save,signal,check
from statistics import median


def main(out,folder):
    check(folder)
    out.mkdir()
    paths=[operator(s,0.) for s in (0.,.28)]
    times=[]
    stats=[]
    for label,scenario,parts in (("cbV","down",(20,21)),("cbI","down",(26,27)),("cbI","quiet",(26,27))):
        blocks=read(out.parent.parent/label/"data/blocks.csv")
        for person in (2,3):
            for part in parts:
                keys=dict(person=person,part=part,scenario=scenario)
                raw=signal(folder,person,part,"down")[0]
                x=raw*.5 if scenario=="quiet" else raw
                modes=["base","double","line"]
                expected={m:np.array([float(t["output_power"]) for t in blocks if
                          all(t[k]==str(v) for k,v in keys.items()) and t["method"]==m]) for m in modes}
                local=[]
                for index in range(6):
                    for m in (modes if index%2==0 else modes[::-1]):
                        cpu,wall,power=cycle(x,paths,m)
                        err=abs(expected[m]-power).max()
                        assert err<1.e-10
                        if index:
                            local.append(dict(**keys,repeat=index,method=m,cpu=cpu,wall=wall,err=err))
                times.extend(local)
                def med(m,k):
                    return median(t[k] for t in local if t["method"]==m)
                for m in modes:
                    stats.append(dict(**keys,method=m,cpu=med(m,"cpu"),wall=med(m,"wall"),
                           wall_ratio=med(m,"wall")/med("base","wall"),cpu_ratio=med(m,"cpu")/med("base","cpu")))
                print(label,scenario,person,part,"ok",flush=True)
    save(out/"timing.csv",times)
    save(out/"summary.csv",stats)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
