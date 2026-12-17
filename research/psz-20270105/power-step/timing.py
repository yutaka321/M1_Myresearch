"""End-to-end control timing with one shared input, target and geometry, no quality metrics."""
from controller import np,sys,Path,S,N,M,save,read,signal,check,step,operator,P0,parameters,perf_counter
from vss import simulate as legacy
from statistics import median
from time import process_time


def cycle(x,paths,mode):
    tic=perf_counter()
    cpu=process_time()
    X=np.lib.stride_tricks.sliding_window_view(np.pad(x,(N-1,0)),N)[:,::-1].copy()
    w=np.zeros((S,N))
    w[:,0]=.1
    past=np.zeros(S*N)
    hist=np.zeros(S*N)
    state=w.copy()
    prev=past.copy()
    eta=.001 if mode in ("double","joint") else .0005
    lam=parameters(x,"memory") if mode!="base" else None
    style="line" if mode in ("double","joint","start") else mode
    balance=0.
    powers=[]
    for i in range(120):
        a,b=paths[int(i>=60)]
        sl=slice(i*N,(i+1)*N)
        window=X[sl]
        src=np.zeros(S*N)
        src[5*N:6*N]=x[sl]
        target=a@src+b@hist
        target[M*N:]=0.
        hist=src
        w,past,_=step(a,b@past-target,window,w,1.e-4,1.,0.,"base",0.)
        p=past@past/N
        if mode!="base":
            balance+=1.25*p
            r=1. if i==0 and mode in ("start","joint") else min(1.,np.mean(window**2)/(.01*P0))
            state,prev,_=step(a,b@prev-target,window,state,lam[i],r,eta,style,max(0.,balance))
            p=prev@prev/N
            balance-=p
        powers.append(p)
    return process_time()-cpu,perf_counter()-tic,np.array(powers)


def main(out,folder,variant):
    check(folder)
    out.mkdir()
    paths=[operator(s,0.) for s in (0.,.28)]
    times=[]
    stats=[]
    for person in (0,1):
        for part in (20,21):
            x=signal(folder,person,part,"down")[0]*.5
            modes=["base",variant]
            if variant!="line":
                modes.append("line")
            def ref(m):
                tag="cbD" if m in ("base","line") else "cbA"
                rr=read(out.parent.parent/tag/"data/blocks.csv")
                return np.array([float(t["output_power"]) for t in rr if
                                 (t["method"],t["person"],t["part"])==(m,str(person),str(part))])
            expected={m:ref(m) for m in modes}
            for index in range(6):
                for m in (modes if index%2==0 else modes[::-1]):
                    cpu,wall,power=cycle(x,paths,m)
                    err=abs(expected[m]-power).max()
                    assert err<1e-10
                    if index:
                        times.append(dict(person=person,part=part,repeat=index,method=m,
                                          cpu=cpu,wall=wall,err=err))
                arch=legacy(x,"base")[2]
                if index:
                    times.append(dict(person=person,part=part,repeat=index,method="old_kernel",
                                      cpu=None,wall=arch,err=None))
            def med(m,key):
                return median(t[key] for t in times if (t["person"],t["part"],t["method"])==(person,part,m))
            for m in modes:
                stats.append(dict(person=person,part=part,method=m,cpu=med(m,"cpu"),wall=med(m,"wall"),
                           wall_ratio=med(m,"wall")/med("base","wall"),cpu_ratio=med(m,"cpu")/med("base","cpu"),
                           old_kernel=med("old_kernel","wall")))
            print(person,part,"done",flush=True)
    save(out/"timing.csv",times)
    save(out/"summary.csv",stats)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
