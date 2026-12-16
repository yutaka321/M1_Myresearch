"""Isolate delayed feedback with a synthetic late impulse response."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from scipy.fft import rfft,irfft
from probes import z,geometry,save,read,S,M,K,N,excitation,metrics
from engine import ref,propagation,WEIGHT,forward,objective,LAMBDA,H,arrival,si_sdr

LOOKBACK=1024
SIZE=LOOKBACK+N


class Late:
    def __init__(self,h):
        self.taps=h
        self.freq=rfft(h,n=SIZE)

    def __call__(self,past):
        # Valid overlap-save samples; no dependence on the current emission.
        v=rfft(past,n=SIZE)
        return irfft(np.einsum("msf,sf->mf",self.freq,v),n=SIZE)[:,LOOKBACK:].ravel()

    def check(self,past):
        explicit=sum(np.convolve(x,h)[LOOKBACK:SIZE] for h,x in zip(self.taps[0],past))
        return np.max(abs(explicit-self(past)[:N]))


def room(seed,shift,angle):
    h=z.plant(shift,angle).reshape(2*M,S,-1)
    t=np.arange(200,1001)
    rng=np.random.default_rng(seed)
    tail=rng.standard_normal((2*M,S,len(t)))*10.**(-3.*(t-200)/(.30*4000))
    tail*=np.linalg.norm(h,axis=2,keepdims=True)/np.linalg.norm(tail,axis=2,keepdims=True)
    return Late(np.pad(tail,((0,0),(0,0),(200,0))))


def push(past,v):
    return np.column_stack((past[:,N:],v.reshape(S,N)))


def whole(a,p,past,u):
    return a@u+p@past[:,-H:].ravel()


class Channel:
    def __init__(self,mode):
        self.mode=mode
        self.w=np.zeros((S,K))
        self.w[:,0]=.1
        self.w=self.w.ravel()
        self.past=np.zeros((S,LOOKBACK))
        self.obs=[np.zeros(2*M*N) for _ in range(2)]

    def feedback(self,actual,i):
        if self.mode=="truth":
            return actual
        if self.mode=="lag1":
            return self.obs[-1]
        if self.mode=="lag2":
            return self.obs[-2]
        return np.zeros(2*M*N)

    def observe(self,residual,i):
        self.obs=(self.obs+[residual])[-2:]

    def update(self,i,X,desired,held_goal,ctrl,test,tail_ctrl,tail_test,gain):
        a,p=ctrl
        t=gain*tail_ctrl(self.past)
        ht=gain*tail_test(self.past)
        w=self.w
        tick=perf_counter()
        old=p@self.past[:,-H:].ravel()
        fb=self.feedback(t,i)
        u=forward(w,X)
        pred=a@u+old+fb
        before=objective(pred,w,desired)
        g=((a.T@(WEIGHT**2*(pred-desired))).reshape(S,N)@X).ravel()+LAMBDA*w
        ag=WEIGHT*(a@forward(g,X))
        gg=g@g
        mu=gg/(ag@ag+LAMBDA*gg) if gg else 1.
        for j in range(41):
            v=ref.project(w-mu*g,2.)
            emitted=forward(v,X)
            direct=a@emitted+old
            after=objective(direct+fb,v,desired)
            gap=after-before+.25*np.sum((v-w)**2)/mu
            if gap<=1e-14:
                break
            mu*=.5
        else:
            raise ArithmeticError("line search")
        out=direct+t
        self.observe(out-direct,i)
        elapsed=perf_counter()-tick
        tb=objective(a@u+old+t,w,desired)
        ta=objective(out,v,desired)
        held=whole(*test,self.past,emitted)+ht
        c=metrics(out.reshape(2*M,N),desired[:M*N].reshape(M,N))
        b=metrics(held.reshape(2*M,N),held_goal)
        l1=abs(v.reshape(S,K)).sum(axis=1).max()
        peak=abs(np.fft.rfft(v.reshape(S,K),4096)).max()
        self.w=v
        self.past=push(self.past,emitted)
        row=dict(block=i,mode=self.mode,model_before=before,model_after=after,
                 true_before=tb,true_after=ta,max_l1=l1,peak=peak,norm2=v@v,gap=gap,
                 correction_mse=np.mean((fb-t)**2),tail_power=np.mean(t*t),
                 energy=emitted@emitted,backtracks=j,**c,
                 **{"holdout_"+k:b[k] for k in ("bz_nmse","ac_db","dz_power")})
        assert max(l1,peak)<2+1e-12 and np.isfinite([val for k,val in row.items() if k!="mode"]).all()
        return row,elapsed


def run(seed,db,modes,cls=Channel):
    X=excitation(seed,1.)
    gain=0. if db=="off" else 10**(float(db)/20)
    channels=[cls(mode) for mode in modes]
    reference=np.zeros((S,LOOKBACK))
    rows=[]
    error=0.
    times={key:0. for key in modes}
    for i in range(120):
        if i in (0,60):
            shift=.28 if i else 0.
            ctrl,test=[propagation(ref.plant(shift,angle)) for angle in (0.,np.pi/M)]
            base=seed+600000+int(i>=60)*200000
            tc,th=[room(base+j*100000,shift,angle) for j,angle in enumerate((0.,np.pi/M))]
            probe=np.random.default_rng(base+400000).standard_normal(reference.shape)
            error=max(error,tc.check(probe),th.check(probe))
            assert error<1e-9
        x=X[i*N:(i+1)*N]
        u=np.zeros((S,N))
        u[5]=x[:,0]
        goal=(whole(*ctrl,reference,u.ravel())+gain*tc(reference))[:M*N]
        hg=(whole(*test,reference,u.ravel())+gain*th(reference))[:M*N].reshape(M,N)
        reference=push(reference,u)
        for ch in channels:
            r,dt=ch.update(i,x,np.r_[goal,np.zeros(M*N)],hg,ctrl,test,tc,th,gain)
            rows.append(dict(seed=seed,db=db,**r))
            times[ch.mode]+=dt
    return rows,times,error


def score(trace,seconds,err):
    r=trace[0]
    assert [b["block"] for b in trace]==list(range(120))
    common=dict(seed=r["seed"],db=r["db"],mode=r["mode"],seconds=seconds,check=err)
    common.update(model_rises=sum(b["model_after"]>b["model_before"]+1e-13 for b in trace),
                  rises=sum(b["true_after"]>b["true_before"]+1e-13 for b in trace),
                  peak=max(b["peak"] for b in trace),max_l1=max(b["max_l1"] for b in trace),
                  max_norm2=max(b["norm2"] for b in trace),
                  mean_output=sum(b["energy"] for b in trace)/(120*N),
                  correction_mse=np.mean([b["correction_mse"] for b in trace]))
    for tag,start,length in [("pre",50,10),("move",60,10),("post",60,60),("tail",110,10)]:
        subset=trace[start:start+length]
        for prefix in ("","holdout_"):
            for key in ("ac_db","bz_nmse","dz_power"):
                k=prefix+key
                common[tag+"_"+k]=np.mean([b[k] for b in subset])
        common[tag+"_si"]=si_sdr(subset)
    for tag,start in [("start",0),("move",60)]:
        subset=trace[start:start+60]
        for prefix in ("","holdout_"):
            t=arrival([b[prefix+"ac_db"] for b in subset],[b[prefix+"bz_nmse"] for b in subset])[0]
            common[tag+"_"+prefix+"ms"]=t
    return common


def main(out,group):
    geometry()
    out.mkdir()
    summaries=[]
    for seed in {"a":range(261741,261744),"b":range(261744,261747),"repeat":[261741]}[group]:
        allrows=[]
        for db in ("off","-20","-10"):
            modes=("ignore",) if db=="off" else ("ignore","lag1","lag2","truth")
            rows,times,err=run(seed,db,modes)
            allrows.extend(rows)
            for mode in modes:
                report=score([r for r in rows if r["mode"]==mode],times[mode],err)
                summaries.append(report)
                print(seed,db,mode,report["rises"],report["tail_holdout_bz_nmse"],err)
        save(out/f"blocks_{seed}.csv",allrows)
        save(out/"summary.csv",summaries)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
