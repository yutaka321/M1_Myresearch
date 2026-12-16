"""Short, matched-input adaptation of Zhao & Burnett (ICA 2022), sampled at 8 kHz."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from common import S,M,N,T,F,operator,check,signal,save,summarize
from online import Online
from common import digest

RHO=np.sqrt(.99995)
DELTA=1.e-5
MU=.001
IDX=np.arange(N)[None,:]+np.arange(N)[:,None]


def plant(shift,offset):
    a=np.arange(S)*2*np.pi/S
    sources=np.column_stack((5+2*np.cos(a),4+2*np.sin(a)))
    theta=2*np.pi*np.arange(M)/M+offset
    ring=.2*np.column_stack((np.cos(theta),np.sin(theta)))
    centers=np.vstack([ring+[c,4.5+shift] for c in (4.6,5.4)])
    d=np.linalg.norm(centers[:,None]-sources[None],axis=2)
    delay=F*d/343
    n=delay.astype(int)
    h=np.zeros((2*M,S*N))
    for k in (0,1):
        val=delay-n if k else 1-(delay-n)
        h[np.arange(2*M)[:,None],np.arange(S)*N+n+k]=val/(4*np.pi*d)
    return h


def run(x,mode):
    X=np.lib.stride_tricks.sliding_window_view(np.pad(x,(2*N-2,0)),2*N-1)[:,::-1]
    w=np.zeros((S,N))
    w[:,0]=.1
    hist=np.zeros_like(w)
    history=np.zeros(S*N)
    network=Online(S*N,2*M,DELTA,RHO) if mode=="rls" else None
    record={k:(np.empty((2*M,T)),np.empty((M,T))) for k in ("control","held")}
    table=[]
    elapsed=0.
    for block in range(120):
        if block in (0,60):
            shift=.28 if block else 0.
            h,ht=[plant(shift,a) for a in (0.,np.pi/M)]
            paths=[operator(shift,a) for a in (0.,np.pi/M)]
        model=network.h if network else h
        u0=hist[:,::-1].copy().ravel()
        U=np.empty_like(w)
        l1=0.
        tick=perf_counter()
        for j in range(N):
            t=block*N+j
            a=X[t]
            hist[:,1:]=hist[:,:-1].copy()
            hist[:,0]=w@a[:N]
            U[:,j]=hist[:,0]
            u=hist.ravel()
            for mat,key in ((h,"control"),(ht,"held")):
                obs,target=record[key]
                obs[:,t]=mat@u
                target[:,t]=mat[:M,5*N:6*N]@a[:N]
            y,s=record["control"]
            e=y[:,t].copy()
            e[:M]-=s[:,t]
            error=y[:,t]-model@u
            l1=max(l1,abs(w).sum(axis=1).max())
            # Use the previous estimate for control, then learn both zones from actual emissions.
            w-=MU*((.5*e@model).reshape(S,N)@a[IDX])
            if not np.isfinite(w).all() or abs(w).max()>100:
                raise ArithmeticError(("coefficient",t))
            if network:
                network.learn(u,error)
        elapsed+=perf_counter()-tick
        idx=slice(block*N,(block+1)*N)
        goal=np.zeros_like(w)
        goal[5]=x[idx]
        err=0.
        for (a,b),key in zip(paths,("control","held")):
            y,s=record[key]
            err=max(err,abs(a@U.ravel()+b@u0-y[:,idx].ravel()).max(),
                    abs((a@goal.ravel()+b@history)[:M*N]-s[:,idx].ravel()).max())
        history=goal.ravel()
        assert err<1e-9
        row=dict(block=block,power=np.mean(x[idx]**2),peak=abs(np.fft.rfft(w,8192)).max(),
                 l1=l1,norm2=np.sum(w*w),max_emit=abs(U).max(),output_power=np.sum(U*U)/N,
                 path_error=np.linalg.norm(model-h)/np.linalg.norm(h),check=err,
                 min_denom=network.min_denom if network else None,before=None,after=None)
        for loc,(y,s) in record.items():
            for key,val in digest(y[:,idx],s[:,idx]).items():
                row[loc+"_"+key]=val
        table.append(row)
        if block in (19,59,79,119):
            print(mode,block,"seconds",round(elapsed,2),flush=True)
    return record,table,elapsed


def main(out,folder,person,part):
    check(folder)
    out.mkdir()
    x,items,gain=signal(folder,person,part,"down")
    save(out/"sources.csv",items)
    points,summary,blocks=[],[],[]
    for mode in ("ideal","rls"):
        meta=dict(person=person,part=part,scenario="down",method=mode,scale=gain)
        try:
            p,r,b=summarize(x,meta,*run(x,mode))
        except ArithmeticError as error:
            print("safety stop",mode,str(error))
            save(out/"stop.csv",[dict(**meta,cause=str(error))])
            raise
        points.extend(p)
        summary.extend(r)
        blocks.extend(b)
        for name,rr in (("points",points),("summary",summary),("blocks",blocks)):
            save(out/(name+".csv"),rr)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
