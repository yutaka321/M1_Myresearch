"""Speech with a level transition displaced from the position change."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from common import (operator,signal,check,save,read,summarize,digest,project,
                    S,M,N,F,T,CHANGE,P0)
from speech import control as archived

G=2.
METHODS=("base","low","memory")


def track(x):
    prior=P0
    decay=np.exp(-.032/.320)
    values=[]
    for frame in x.reshape(-1,N):
        values.append(prior)
        prior=decay*prior+(1-decay)*np.mean(frame**2)
    return np.array(values)


def parameters(x,method):
    if method in ("base","low"):
        return np.full(120,1e-4 if method=="base" else 2e-5)
    assert method=="memory"
    return 2.e-5*np.clip(track(x)/P0,.25,1.)


def control(x,lams,alpha=2.5,steps=1):
    X=np.lib.stride_tricks.sliding_window_view(np.pad(x,(N-1,0)),N)[:,::-1].copy()
    w=np.zeros((S,N))
    w[:,0]=.1
    past=np.zeros(S*N)
    history=np.zeros(S*N)
    W2=np.repeat([1.,alpha],M*N)/(2*M*N)
    table=[]
    record={key:(np.empty((2*M,T)),np.empty((M,T))) for key in ("control","held")}
    elapsed=0.
    for i in range(120):
        if i in (0,60):
            shift=.28 if i else 0.
            ctrl,test=[operator(shift,theta) for theta in (0.,np.pi/M)]
        a,b=ctrl
        idx=slice(i*N,(i+1)*N)
        window=X[idx]
        source=np.zeros((S,N))
        source[5]=x[idx]
        goal=a@source.ravel()+b@history
        target=np.r_[goal[:M*N],np.zeros(M*N)]
        held_goal=test[0]@source.ravel()+test[1]@history
        history=source.ravel()
        start=perf_counter()
        power=np.mean(x[idx]**2)
        lam=lams[i]
        off=b@past
        def emit(v):
            return (v@window.T).ravel()
        def objective(v):
            res=a@emit(v)+off-target
            return .5*((W2*res)@res+lam*np.sum(v*v))
        initial=objective(w)
        norm_in=np.linalg.norm(w)
        maxgap=-np.inf
        for _ in range(steps):
            res=a@emit(w)+off-target
            g=(a.T@(W2*res)).reshape(S,N)@window+lam*w
            ag=a@emit(g)
            gg=np.sum(g**2)
            mu=gg/((W2*ag)@ag+lam*gg) if gg else 1.
            before=objective(w)
            for tries in range(41):
                v=project(w-mu*g)
                after=objective(v)
                gap=after-before+.25*np.sum((v-w)**2)/mu
                if gap<=1e-14:
                    break
                mu*=.5
            else:
                raise ArithmeticError("backtracking")
            maxgap=max(maxgap,gap)
            w=v
        u=emit(w)
        elapsed+=perf_counter()-start
        out=a@u+off
        held=test[0]@u+test[1]@past
        past=u
        l1=abs(w).sum(axis=1).max()
        peak=abs(np.fft.rfft(w,8192)).max()
        assert np.isfinite([l1,peak,initial,after]).all() and max(l1,peak)<G+1.e-12
        tab=dict(block=i,norm_in=norm_in,lam=lam,power=power,peak=peak,l1=l1,norm2=np.sum(w*w),
                 output_power=u@u/N,max_emit=abs(u).max(),before=initial,after=after,gap=maxgap)
        for key,data,reference in (("control",out,goal),("held",held,held_goal)):
            y,s=record[key]
            y[:,idx]=data.reshape(2*M,N)
            s[:,idx]=reference[:M*N].reshape(M,N)
            for k,v in digest(y[:,idx],s[:,idx]).items():
                tab[key+"_"+k]=v
        table.append(tab)
    return record,table,elapsed



def run(out,folder,people,parts,scenarios,methods,simulate):
    check(folder)
    out.mkdir()
    points,summary,blocks,sources=[],[],[],[]
    for person in people:
        for part in parts:
            for sc in scenarios:
                x,items,gain=signal(folder,person,part,sc)
                if sc==scenarios[0]:
                    sources.extend(items)
                for mode in methods:
                    meta=dict(person=person,part=part,scenario=sc,method=mode,scale=gain)
                    result=simulate(x,mode)
                    if (person,part,sc,mode)==(0,20,"steady","base"):
                        ref,old,_=archived(x,"fixed")
                        diff=max(np.max(abs(a-b)) for loc in ref for a,b in
                                 zip(ref[loc],result[0][loc],strict=True))
                        delta=max(abs(t[k]-o[k]) for t,o in zip(result[1],old,strict=True)
                                  for k in ("peak","l1","output_power","after"))
                        print("archived baseline",diff,delta)
                        assert max(diff,delta)<1.e-8
                    p,r,b=summarize(x,meta,*result)
                    points.extend(p)
                    summary.extend(r)
                    blocks.extend(b)
                    print(person,part,sc,mode,"complete",flush=True)
                for name,rr in (("points",points),("summary",summary),("blocks",blocks),("sources",sources)):
                    save(out/(name+".csv"),rr)


def simulate(x,mode):
    start=perf_counter()
    lams=parameters(x,mode)
    setup=perf_counter()-start
    record,table,elapsed=control(x,lams)
    return record,table,elapsed+setup


if __name__=="__main__":
    group=sys.argv[3]
    people,parts,scenarios={"main":([0,1],[20,21],["down"]),
        "other":([0,1],[20,21],["steady","up","late"]),
        "repeat":([0],[20],["down"]),"valid":([2,3],[20,21],["down"])}[group]
    run(Path(sys.argv[1]),Path(sys.argv[2]),people,parts,scenarios,METHODS,simulate)
