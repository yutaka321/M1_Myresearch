"""Output power penalty and a proximal memory for quiet blocks."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from vss import run,parameters,G
from common import operator,project,digest,S,M,N,T,P0

def control(x,lams,eta,hold,alpha=2.5,steps=1):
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
        anchor=w.copy()
        r=min(1.,np.mean(window**2)/(.01*P0)) if hold else 1.
        def objective(v,legacy=False):
            u=emit(v)
            res=a@u+off-target
            penalty=lam*np.sum(v*v)
            if not legacy:
                penalty=r*penalty+(1.-r)*lam*np.sum((v-anchor)**2)+eta/N*(u@u)
            return .5*((W2*res)@res+penalty)
        d1=d2=None
        initial=objective(w)
        norm_in=np.linalg.norm(w)
        maxgap=-np.inf
        for _ in range(steps):
            u=emit(w)
            res=a@u+off-target
            g=(a.T@(W2*res)+eta/N*u).reshape(S,N)@window+lam*(w-(1.-r)*anchor)
            eg=emit(g)
            ag=a@eg
            gg=np.sum(g**2)
            denom=(W2*ag)@ag+lam*gg+eta/N*(eg@eg)
            mu=gg/denom if gg else 1.
            if gg and i in (0,30,60,90):
                h=.01
                step=g*(h/np.sqrt(gg))
                plus,minus=objective(w+step),objective(w-step)
                d1=abs((plus-minus)/(2*h)-np.sqrt(gg))
                d2=abs((plus+minus-2*objective(w))/h**2-denom/gg)
                assert max(d1,d2)<1.e-8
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
                 eta=eta,r=r,d1=d1,d2=d2,legacy_delta=objective(w,True)-objective(anchor,True),
                 output_power=u@u/N,max_emit=abs(u).max(),before=initial,after=after,gap=maxgap)
        for key,data,reference in (("control",out,goal),("held",held,held_goal)):
            y,s=record[key]
            y[:,idx]=data.reshape(2*M,N)
            s[:,idx]=reference[:M*N].reshape(M,N)
            for k,v in digest(y[:,idx],s[:,idx]).items():
                tab[key+"_"+k]=v
        table.append(tab)
    return record,table,elapsed



def simulate(x,mode):
    eta,hold={"energy":(.0005,False),"hold":(0.,True),"both":(.0005,True)}[mode]
    start=perf_counter()
    lams=parameters(x,"memory")
    setup=perf_counter()-start
    record,table,elapsed=control(x,lams,eta,hold)
    return record,table,elapsed+setup


if __name__=="__main__":
    group=sys.argv[3]
    people,parts,scenarios={"main":([0,1],[20,21],["down"]),
        "other":([0,1],[20,21],["steady","up","late"]),
        "repeat":([0],[20],["down"]),"valid":([2,3],[20,21],["down"])}[group]
    methods=sys.argv[4:] or ["energy","hold","both"]
    run(Path(sys.argv[1]),Path(sys.argv[2]),people,parts,scenarios,methods,simulate)
