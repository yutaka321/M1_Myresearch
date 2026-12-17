"""End-to-end control timing with one shared input, target and geometry, no quality metrics."""
from guarded import correct
from bright import np,sys,Path,S,N,M,save,read,signal,check,step,operator,P0,parameters,perf_counter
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
    eta=.001
    lam=parameters(x,"memory") if mode!="base" else None
    dark=0.
    balance=0.
    powers=[]
    for i in range(120):
        a,b=paths[int(i>=60)]
        sl=slice(i*N,(i+1)*N)
        window=X[sl]
        src=np.zeros(S*N)
        src[5*N:6*N]=x[sl]
        direct=a@src
        target=direct+b@hist
        target[M*N:]=0.
        hist=src
        off=b@past-target
        w,past,_=step(a,off,window,w,1.e-4,1.,0.,"base",0.)
        yd=(a@past+off)[M*N:]
        p=past@past/N
        if mode!="base":
            balance+=1.25*p
            dark+=1.25*(yd@yd)/(M*N)
            r=min(1.,np.mean(window**2)/(.01*P0))
            off=b@prev-target
            state,prev,_=step(a,off,window,state,lam[i],r,eta,"line",max(0.,balance))
            if mode!="double":
                state,prev,*_=correct(mode,state,prev,a,off,x[sl],direct,max(0.,balance),dark,target)
            yd=(a@prev+off)[M*N:]
            dark-=yd@yd/(M*N)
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
    modes=["base","double",variant]
    for tag in ("btG2","btQ","btV","btI"):
        rows=read(out.parent.parent/tag/"data/blocks.csv")
        for person,part,sc in sorted(set((int(r["person"]),int(r["part"]),r["scenario"]) for r in rows)):
            x=signal(folder,person,part,"down")[0]*(.5 if sc=="quiet" else 1.)
            meta=dict(person=person,part=part,scenario=sc)
            expected={m:np.array([float(t["output_power"]) for t in rows if t["method"]==m
                      and all(str(v)==t[k] for k,v in meta.items())]) for m in modes}
            local=[]
            for index in range(6):
                for m in (modes if index%2==0 else modes[::-1]):
                    cpu,wall,power=cycle(x,paths,m)
                    err=abs(expected[m]-power).max()
                    assert err<1e-10
                    if index:
                        local.append(dict(meta,repeat=index,method=m,cpu=cpu,wall=wall,err=err))
            times.extend(local)
            def med(m,k):
                return median(t[k] for t in local if t["method"]==m)
            for m in modes:
                stats.append(dict(meta,method=m,cpu=med(m,"cpu"),wall=med(m,"wall"),
                           wall_ratio=med(m,"wall")/med("base","wall"),cpu_ratio=med(m,"cpu")/med("base","cpu")))
            print(tag,person,part,sc,"done",flush=True)
    save(out/"timing.csv",times)
    save(out/"summary.csv",stats)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
