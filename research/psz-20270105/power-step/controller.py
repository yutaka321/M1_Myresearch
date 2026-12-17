"""Projected VSS with a cumulative emitted-power cap. Decisions use control points only."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"speech-dynamics"
sys.path.insert(0,str(OLD))
from common import operator,signal,check,read,save,summarize,digest,project,S,M,N,T,P0,CHANGE
from vss import parameters

CHANGE["quiet"]=30
W=np.repeat([1.,2.5],M*N)/(2*M*N)
G=2.


def gram(a,b,c,d,lam,eta,u,v):
    return (W*a)@b+lam*np.sum(c*d)+eta/N*(u@v)


def line_limit(u,v,cap):
    """Largest t in [0,1] with ||u+t v||^2/N <= cap. Called only for failed t=1."""
    a=(v@v)/N
    b=(u@v)/N
    c=(u@u)/N-cap
    if a==0:
        return None
    disc=b*b-a*c
    if disc<0:
        return None
    root=np.sqrt(disc)
    # Avoid cancellation when b>0 and the old output is feasible.
    t=-c/(b+root) if b>0 else (-b+root)/a
    if t<0 or (-b-root)>a:
        return None
    return min(1.,t)


def plane_min(h,k,l,f,j,p,q,r,cap):
    """KKT solve for span(current filter, projected change), or return no trial."""
    if cap<=0 or h*l<=0 or h*l-k*k<=1.e-13*h*l:
        return None
    def solve(nu):
        a,b,c=h+nu*p,k+nu*q,l+nu*r
        det=a*c-b*b
        if det<=1.e-14*a*c:
            return None
        x=(c*f-b*j)/det
        y=(a*j-b*f)/det
        return x,y,p*x*x+2*q*x*y+r*y*y
    sol=solve(0.)
    if sol is None or sol[2]<=cap:
        return sol
    lo,hi=0.,(h+l)/max(p+r,1.e-300)
    for _ in range(64):
        sol=solve(hi)
        if sol is None:
            return None
        if sol[2]<=cap:
            break
        lo,hi=hi,2*hi
    else:
        return None
    for _ in range(44):
        mid=(lo+hi)*.5
        trial=solve(mid)
        if trial is None:
            return None
        if trial[2]>cap:
            lo=mid
        else:
            hi,sol=mid,trial
    return sol


def choose(mode,cap,w,d,g,u,v,au,av,lam,eta):
    # Objective difference for x*w+y*d. Reuse existing propagated vectors.
    p,q,r=map(float,(u@u/N,u@v/N,v@v/N))
    trial=float((u+v)@(u+v)/N)
    if mode in ("base","both") or trial<=cap:
        return 1.,1.,"free",None,None
    shrink=np.sqrt(max(cap,0.)/trial)
    if mode=="post":
        return shrink,shrink,"shrink",None,None
    t=line_limit(u,v,cap)
    if mode=="line":
        return (1.,t,"line",t,None) if t is not None else (shrink,shrink,"shrink",None,None)
    assert mode=="plane"
    h=float(gram(au,au,w,w,lam,eta,u,u))
    k=float(gram(au,av,w,d,lam,eta,u,v))
    l=float(gram(av,av,d,d,lam,eta,v,v))
    a,b=float(np.sum(g*w)),float(np.sum(g*d))
    def delta(x,y):
        z=x-1.
        return a*z+b*y+.5*(h*z*z+2*k*z*y+l*y*y)
    opts=[(shrink,shrink,"shrink")]
    if t is not None:
        opts.append((1.,t,"line"))
    z=plane_min(h,k,l,h-a,k-b,p,q,r,cap)
    if z is not None:
        x,y,_=z
        if np.isfinite([x,y]).all() and abs(x*w+y*d).sum(axis=1).max()<=G+1.e-12:
            opts.append((x,y,"plane"))
    x,y,kind=min(opts,key=lambda z:delta(z[0],z[1]))
    return x,y,kind,t,delta(x,y)


def step(a,off,window,w,lam,r,eta,mode,cap):
    def emit(v):
        return (v@window.T).ravel()
    u=emit(w)
    au=a@u
    e=au+off
    g=(a.T@(W*e)+eta/N*u).reshape(S,N)@window+lam*r*w
    eg=emit(g)
    ag=a@eg
    gg=np.sum(g*g)
    mu=gg/((W*ag)@ag+lam*gg+eta/N*(eg@eg)) if gg else 1.
    projected=False
    for _ in range(41):
        d=-mu*g
        if abs(w+d).sum(axis=1).max()>G:
            projected=True
            d=project(w+d)-w
            v=emit(d)
            av=a@v
            diff=np.sum(g*d)+.5*gram(av,av,d,d,lam,eta,v,v)
            if diff+.25*np.sum(d*d)/mu>1.e-14:
                mu*=.5
                continue
        else:
            v=-mu*eg
            av=-mu*ag
        break
    else:
        raise ArithmeticError("backtracking")
    x,y,kind,t,pred=choose(mode,cap,w,d,g,u,v,au,av,lam,eta)
    wn=x*w+y*d
    un=x*u+y*v
    return wn,un,(u,v,d,mu,kind,t,pred,projected,x,y,g)


def simulate(x,mode,shadow=None):
    X=np.lib.stride_tricks.sliding_window_view(np.pad(x,(N-1,0)),N)[:,::-1].copy()
    w=np.zeros((S,N))
    w[:,0]=.1
    past=np.zeros(S*N)
    history=np.zeros(S*N)
    table=[]
    record={key:(np.empty((2*M,T)),np.empty((M,T))) for key in ("control","held")}
    st=perf_counter()
    variant=mode
    if variant in ("start","double","joint"):
        mode="line"
    eta=0. if mode=="base" else (.001 if variant in ("double","joint") else .0005)
    lams=parameters(x,"base" if mode=="base" else "memory")
    balance=0.
    elapsed=perf_counter()-st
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
        lam=lams[i]
        r=min(1.,np.mean(window**2)/(.01*P0)) if eta else 1.
        default_r=r
        if i==0 and variant in ("start","joint"):
            r=1.
        off=b@past-target
        if shadow is not None:
            balance+=1.25*shadow[i]["output_power"]
        cap=max(balance,0.)
        wn,un,info=step(a,off,window,w,lam,r,eta,mode,cap)
        power=un@un/N
        if shadow is not None:
            balance-=power
        elapsed+=perf_counter()-start
        # Separate arithmetic audit, never used to tune the controller.
        u,v,d,mu,kind,t,pred,proj,c1,c2,g=info
        def objective(z):
            out=(z@window.T).ravel()
            e=a@out+off
            return .5*((W*e)@e+lam*(r*np.sum(z*z)+(1-r)*np.sum((z-w)**2))+eta/N*(out@out))
        before=objective(w)
        free=objective(w+d)
        after=objective(wn)
        common=after-before
        if variant!=mode:
            common+=.5*(.0005-eta)*(power-u@u/N)
            common+=lam*(default_r-r)*np.sum((wn-w)*w)
        exact=(wn@window.T).ravel()
        err=max(abs(un-exact).max(),abs(power-exact@exact/N))
        if pred is not None:
            err=max(err,abs(pred-(after-before)))
        gap=after-before+.25*np.sum((wn-w)**2)/mu
        assert balance>=-1.e-12 and err<1.e-8
        assert free-before+.25*np.sum(d*d)/mu<=1.e-14
        out=a@un+b@past
        held=test[0]@un+test[1]@past
        l1=abs(wn).sum(axis=1).max()
        peak=abs(np.fft.rfft(wn,8192)).max()
        assert np.isfinite([l1,peak,before,after]).all() and max(l1,peak)<=G+1.e-12
        row=dict(block=i,lam=lam,r=r,kind=kind,mu=mu,projected=int(proj),c1=c1,c2=c2,
                 t_line=t,old_excess=u@u/N-cap if shadow is not None else None,
                 cap=cap if shadow is not None else None,balance=balance if shadow is not None else None,
                 input_power=np.mean(x[idx]**2),norm2=np.sum(wn*wn),peak=peak,l1=l1,
                 output_power=power,max_emit=abs(un).max(),before=before,free=free,after=after,
                 gap=gap,check=err,common=common,eta=eta)
        for key,data,reference in (("control",out,goal),("held",held,held_goal)):
            y,s=record[key]
            y[:,idx]=data.reshape(2*M,N)
            s[:,idx]=reference[:M*N].reshape(M,N)
            for k,val in digest(y[:,idx],s[:,idx]).items():
                row[key+"_"+k]=val
        table.append(row)
        past,w=un,wn
    return record,table,elapsed
