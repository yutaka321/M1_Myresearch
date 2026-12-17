"""Online bright-zone correction with control-only constraints and separate diagnostics."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"power-step"
sys.path.insert(0,str(OLD))
from controller import (S,M,N,T,W,P0,step,operator,parameters,signal,check,save,read,
                        summarize,digest,G)
B=M*N


def upper(a,b,margin):
    """Largest nonnegative t such that a*t*t+2*b*t <= margin, with margin >= 0."""
    if a<=0:
        return np.inf
    root=np.sqrt(b*b+a*margin)
    if b>0:
        return margin/(root+b)
    return (root-b)/a


def correct(mode,w,u,a,offset,frame,direct,cap,dark,target=None):
    # offset is fixed emission history minus current target.
    au=a@u
    err=au+offset
    if mode=="radial":
        v,resp=u,au
        gain=G/max(abs(w).sum(axis=1).max(),1.e-30)-1.
    else:
        assert mode=="tap"
        v=np.zeros_like(u)
        v[5*N:6*N]=frame
        resp=direct
        gain=G-abs(w[5,1:]).sum()-w[5,0]
    front=resp[:B]
    f2=front@front
    slope=err[:B]@front
    best=max(0.,-slope/f2) if f2 else 0.
    p=upper(v@v,u@v,max(0.,N*cap-u@u))
    pre=err[B:]@err[B:]
    q=upper(resp[B:]@resp[B:],err[B:]@resp[B:],max(0.,B*dark-pre))
    limits=(best,p,q,max(gain,0.))
    t=min(limits)
    which=("objective","output","dark","gain")[limits.index(t)]
    if mode=="radial":
        wn=(1+t)*w
    else:
        wn=w.copy()
        wn[5,0]+=t
    return wn,u+t*v,t,which,(2*slope*t+f2*t*t)/B,pre/B


def decompose(y,s):
    # Pooled, uncentred physical pressure, no fitting applied to evaluation signals.
    ref=s.ravel()
    y=y[:M].ravel()
    total=ref@ref
    if total<=0.:
        return dict(beta=None,scale_loss=None,residual=None,identity=None,raw_error=None,relative=None)
    beta=(ref@y)/total
    rem=y-beta*ref
    res=(rem@rem)/total
    scale=(1.-beta)**2
    ident=abs((y-ref)@(y-ref)/total-scale-res)
    raw=abs((y-ref)@(y-ref)-scale*total-rem@rem)
    relative=ident/max(res+scale,1.e-300)
    assert max(raw,relative)<1.e-8
    return dict(beta=beta,scale_loss=scale,residual=res,identity=ident,raw_error=raw,relative=relative)


def spectrum(y,s):
    # Hann, non-overlapping 32 ms frames. The high band includes Nyquist.
    def stft(z):
        return np.fft.rfft(z.reshape(M,-1,N)*np.hanning(N),axis=-1)
    a,b=stft(y[:M]),stft(s)
    mask=np.fft.rfftfreq(N,1/8000)>=2000
    den=np.sum(abs(b[...,mask])**2)
    return dict(high_nmse=np.sum(abs((a-b)[...,mask])**2)/den if den else None,
                high_gain=10*np.log10(np.sum(abs(a[...,mask])**2)/den) if den else None)


def simulate(x,mode,shadow=None,correction=correct):
    X=np.lib.stride_tricks.sliding_window_view(np.pad(x,(N-1,0)),N)[:,::-1].copy()
    w=np.zeros((S,N))
    w[:,0]=.1
    past=np.zeros(S*N)
    history=np.zeros(S*N)
    table=[]
    record={key:(np.empty((2*M,T)),np.empty((M,T))) for key in ("control","held")}
    tic=perf_counter()
    limited=mode!="base"
    eta=.001 if limited else 0.
    lams=parameters(x,"memory" if limited else "base")
    balance=dark=0.
    elapsed=perf_counter()-tic
    for i in range(120):
        if i in (0,60):
            ctrl,test=[operator(.28 if i else 0.,theta) for theta in (0.,np.pi/M)]
        a,b=ctrl
        idx=slice(i*N,(i+1)*N)
        window=X[idx]
        source=np.zeros(S*N)
        source[5*N:6*N]=x[idx]
        direct=a@source
        goal=direct+b@history
        target=np.r_[goal[:B],np.zeros(B)]
        held_goal=test[0]@source+test[1]@history
        history=source
        start=perf_counter()
        lam=lams[i]
        r=min(1.,np.mean(window**2)/(.01*P0)) if eta else 1.
        off=b@past-target
        if limited:
            balance+=1.25*shadow[i]["output_power"]
            dark+=1.25*shadow[i]["control_dz"]
        cap=max(balance,0.)
        pre,u,info=step(a,off,window,w,lam,r,eta,"line" if limited else "base",cap)
        if mode in ("base","double"):
            wn,un,t,which,pred,d0=pre,u,0.,"none",0.,None
        else:
            wn,un,t,which,pred,d0=correction(mode,pre,u,a,off,x[idx],direct,cap,dark,target)
        power=un@un/N
        out=a@un+off+target
        dz=out[B:]@out[B:]/B
        available=dark
        if limited:
            balance-=power
            dark-=dz
        elapsed+=perf_counter()-start
        # Audits and independent evaluation are outside the controller timer.
        held=test[0]@un+test[1]@past
        def obj(z):
            sig=(z@window.T).ravel()
            e=a@sig+off
            return .5*((W*e)@e+lam*(r*np.sum(z*z)+(1-r)*np.sum((z-w)**2))+eta/N*(sig@sig))
        before,inter,after=obj(w),obj(pre),obj(wn)
        exact=(wn@window.T).ravel()
        e0=(a@u+off)[:B]
        e=(a@un+off)[:B]
        diff=(e@e-e0@e0)/B
        err=max(abs(un-exact).max(),abs(power-exact@exact/N),abs(diff-pred))
        assert err<1.e-8 and diff<=1.e-12 and balance>=-1.e-12
        assert d0 is None or dz<=max(available,d0)+1.e-12
        l1=abs(wn).sum(axis=1).max()
        peak=abs(np.fft.rfft(wn,8192)).max()
        assert np.isfinite([l1,peak,before,after]).all() and max(l1,peak)<=G+1.e-12
        row=dict(block=i,lam=lam,r=r,kind=info[4],limit=which,t=t,
                 balance=balance if limited else None,dark_balance=dark if limited else None,
                 norm2=np.sum(wn*wn),peak=peak,l1=l1,output_power=power,max_emit=abs(un).max(),
                 before=before,inter=inter,after=after,gap=after-before+.25*np.sum((wn-w)**2)/info[3],
                 bz_diff=diff,check=err)
        for key,data,reference in (("control",out,goal),("held",held,held_goal)):
            y,s=record[key]
            y[:,idx]=data.reshape(2*M,N)
            s[:,idx]=reference[:B].reshape(M,N)
            v=decompose(y[:,idx],s[:,idx])
            v.update(digest(y[:,idx],s[:,idx]))
            for k,val in v.items():
                row[key+"_"+k]=val
        table.append(row)
        w,past=wn,un
    for loc,(_,ref) in record.items():
        floor=np.mean(ref**2)*1.e-4
        for row in table:
            if (row[loc+"_identity"] or 0.)>=1.e-8:
                print("ratio audit",mode,loc,row["block"],row[loc+"_target"],
                      floor,row[loc+"_identity"],row[loc+"_relative"])
                assert row[loc+"_target"]<=floor
    return record,table,elapsed


def add_metrics(summary,rec):
    for row in summary:
        y,s=rec[row["loc"]]
        for label,sl in (("all",slice(None)),("before_move",slice(30*N,60*N)),
                         ("move",slice(60*N,70*N)),("after_move",slice(60*N,None)),
                         ("tail",slice(110*N,None))):
            vals=decompose(y[:,sl],s[:,sl])
            assert vals["identity"]<1.e-8
            vals.update(spectrum(y[:,sl],s[:,sl]))
            vals.update(digest(y[:,sl],s[:,sl]))
            for key,value in vals.items():
                row[label+"_"+key]=value
