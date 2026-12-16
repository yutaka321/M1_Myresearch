"""Use an identified FIR with projected VSS. All calibration samples count."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.fft import rfft,irfft
from probes import S,M,N,K,design,z,geometry,save,read,excitation,metrics
from late import score
from engine import ref,WEIGHT,forward,objective,LAMBDA


class FIR:
    def __init__(self,h):
        self.freq=rfft(h.reshape(2*M,S,N),2*N)

    def apply(self,u,old=False):
        f=rfft(u.reshape(S,N),2*N)
        v=irfft(np.einsum("msf,sf->mf",self.freq,f))
        return (v[:,N:] if old else v[:,:N]).ravel()

    def adj(self,y):
        f=rfft(y.reshape(2*M,N),2*N)
        return irfft(np.einsum("msf,mf->sf",self.freq.conj(),f))[:,:N]


def identify(past,U,h):
    samples=np.column_stack([past,U])
    x=np.lib.stride_tricks.sliding_window_view(samples,N,axis=1)[:,1:,::-1]
    x=x.transpose(1,0,2).reshape(U.shape[1],S*N)
    p=x@h.T
    weights=z.RHO**np.arange(len(x)-1,-1,-1)
    xx=x*np.sqrt(weights)[:,None]
    gram=xx.T@xx
    gram.flat[::S*N+1]+=z.DELTA*z.RHO**len(x)
    return np.linalg.solve(gram,x.T@(p*weights[:,None])).T


def run(seed,mode,cap,savepath):
    X=excitation(seed,1.)
    old=np.zeros((S,N))
    prev=np.zeros_like(old)
    rows=[]
    errors=[]
    check=0.
    rng=np.random.default_rng(seed+700000)
    cal_sum=0.
    start=perf_counter()
    for i in range(120):
        j=i%60
        if j==0:
            shift=.28 if i else 0.
            h=z.plant(shift,0.)
            truth=FIR(h)
            test=FIR(z.plant(shift,np.pi/M))
            w=np.zeros((S,K))
            w[:,0]=.1
            w=w.ravel()
            code=design("equal" if mode=="equal" else "rotate")
            U=np.repeat(code.T,2*N,axis=1)*X[i*N:(i+20)*N,0]
            assert abs(np.sum(U**2,axis=0)-.1*X[i*N:(i+20)*N,0]**2).max()<1e-12
            cal_sum+=np.sum(U**2)
            # No model updates or control decisions are made before calibration ends.
            fitted=h if mode=="truth" else identify(old,U,h)
            errors.append(np.linalg.norm(fitted-h)/np.linalg.norm(h))
            model=FIR(fitted)
            u,y=rng.normal(size=S*N),rng.normal(size=2*M*N)
            check=max(check,abs(model.apply(u)@y-u@model.adj(y).ravel()))
        x=X[i*N:(i+1)*N]
        r=np.zeros((S,N))
        r[5]=x[:,0]
        desired=(truth.apply(r)+truth.apply(prev,True))
        desired[M*N:]=0.
        hg=(test.apply(r)+test.apply(prev,True))[:M*N].reshape(M,N)
        offset=truth.apply(old,True)
        if j<20:
            u=U[:,j*N:(j+1)*N]
            peak=l1=np.max(abs(code[j//2]))
            norm2=.1
            tb=ta=mb=ma=gap=0.
            n=0
        else:
            base=model.apply(old,True)
            current=forward(w,x)
            y=model.apply(current)+base
            g=(model.adj(WEIGHT**2*(y-desired))@x).ravel()+LAMBDA*w
            ag=WEIGHT*model.apply(forward(g,x))
            mu=(g@g)/(ag@ag+LAMBDA*(g@g)) if g@g else 1.
            mb=objective(y,w,desired)
            tb=objective(truth.apply(current)+offset,w,desired)
            for n in range(41):
                v=ref.project(w-mu*g,cap)
                u=forward(v,x).reshape(S,N)
                ma=objective(model.apply(u)+base,v,desired)
                gap=ma-mb+.25*np.sum((v-w)**2)/mu
                if gap<=1e-14:
                    break
                mu*=.5
            else:
                raise ArithmeticError("line search")
            ta=objective(truth.apply(u)+offset,v,desired)
            w=v
            peak=abs(np.fft.rfft(w.reshape(S,K),4096)).max()
            l1=abs(w.reshape(S,K)).sum(axis=1).max()
            norm2=w@w
        p=truth.apply(u)+offset
        ph=test.apply(u)+test.apply(old,True)
        c=metrics(p.reshape(2*M,N),desired[:M*N].reshape(M,N))
        b=metrics(ph.reshape(2*M,N),hg)
        row=dict(seed=seed,mode=mode,db="direct",block=i,cap=cap,calibrating=int(j<20),
              energy=np.sum(u*u),true_before=tb,true_after=ta,model_before=mb,model_after=ma,
              max_l1=l1,peak=peak,norm2=norm2,backtracks=n,gap=gap,correction_mse=0.,**c,
              **{"holdout_"+k:b[k] for k in ("bz_nmse","ac_db","dz_power")})
        assert max(peak,l1)<cap+1e-12 and np.isfinite([val for k,val in row.items()
                                                    if k not in ("mode","db")]).all()
        rows.append(row)
        prev=r
        old=u
    assert check<1e-9
    result=score(rows,perf_counter()-start,check)
    del result["correction_mse"]
    result.update(cap=cap,first_path=errors[0],second_path=errors[1],cal_energy=cal_sum)
    save(savepath,rows)
    return result


def main(out,group,root):
    geometry()
    out.mkdir()
    results=[]
    for seed in range(261731+3*group,261734+3*group):
        for cap in (2.,.5):
            for mode in ("equal","rotate","truth"):
                row=run(seed,mode,cap,out/f"{seed}_{cap}_{mode}.csv")
                results.append(row)
                if group==0 and mode!="truth":
                    prior=read(root/f"pd{seed-261730}/data/summary.csv")
                    a=next(r for r in prior if r["arm"]==mode)
                    err=abs(float(a["first_path"])-row["first_path"])
                    assert err<1.e-4,err
                    row["discrepancy"]=err
                else:
                    row["discrepancy"]=None
                print(seed,cap,mode,*(round(row[k],6) for k in ("first_path","second_path",
                                "tail_holdout_ac_db","tail_holdout_bz_nmse","rises")),row["move_holdout_ms"])
        save(out/"summary.csv",results)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
