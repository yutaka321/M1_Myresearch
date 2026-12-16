"""Block FIR simulation with separate emission and sparse propagation operators."""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gain-ridge"))
from factorial import geometry, ref, save, S, M, N, K
from plant_mismatch import WEIGHT, metrics, wall_plant, si_sdr
from summary import arrival, bucket, read

LAMBDA = ref.RIDGE
H = 3*N
MODES = ("truth", "all", "f95", "f80", "last4")
RATES = {"all":1., "f95":.95, "f80":.8}


def propagation(paths):
    # Time runs fastest. Negative relative indices select already emitted samples.
    rows, cols, data = [], [], []
    for delay, gain in paths:
        idx = np.arange(N) - delay[...,None]
        assert idx.min() >= -H and idx.max() < N
        rows.append(np.broadcast_to(np.arange(2*M)[:,None,None]*N + np.arange(N), idx.shape).ravel())
        cols.append((np.arange(S)[None,:,None]*(H+N) + H + idx).ravel())
        data.append(np.broadcast_to(gain[...,None],idx.shape).ravel())
    matrix = csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(2*M*N,S*(H+N)))
    ix = np.arange(S*(H+N)).reshape(S,-1)
    return matrix[:,ix[:,H:].ravel()],matrix[:,ix[:,:H].ravel()]


def basic_room(shift, angle, beta):
    p = wall_plant(shift,angle,coefficient=1.)
    return propagation(p[:2]), propagation(p[2:]), propagation(wall_plant(shift,angle,coefficient=beta))


def excitation(seed, scale):
    rng = np.random.default_rng(seed)
    s = ref.sosfilt(ref.butter(6,[100,1000],fs=ref.FS,btype="bandpass",output="sos"),
                    rng.standard_normal(N*120))
    s[60*N:] *= scale
    return np.ascontiguousarray(ref.sliding_window_view(np.pad(s,(K-1,0)),K)[:,::-1])


def forward(w,X):
    return (w.reshape(S,K) @ X.T).ravel()


def target(t, u, hist):
    return (t[0]@u+t[1]@hist).reshape(2*M,N)[:M]


def objective(p, v, desired):
    residual = WEIGHT*(p-desired)
    return float(.5*(residual@residual+LAMBDA*(v@v)))


class Estimator:
    def __init__(self, mode):
        self.mode=mode
        self.stats=np.zeros(2)
        self.history=[]

    def estimate(self):
        c,d=self.stats
        return float(np.clip(c/d,0.,1.)) if d>0 else 0.

    def observe(self,z,e):
        pair=np.array([z@e,z@z])
        if self.mode=="last4":
            self.history=(self.history+[pair])[-4:]
            self.stats=np.sum(self.history,axis=0)
        elif self.mode!="truth":
            self.stats=RATES[self.mode]*self.stats+pair


class Channel:
    def __init__(self, cap, mode, factory):
        self.w=np.zeros((S,K))
        self.w[:,0]=.1
        self.w=self.w.ravel()
        self.hist=np.zeros((S,H))
        self.est=factory(mode)
        self.cap,self.mode=cap,mode
        self.seconds=0.


def block(state, X, room, held, desired, htarget, noise, beta):
    (d,dp),(r,rp),(true,tp)=room
    w, past = state.w, state.hist.ravel()
    tic=perf_counter()
    value=state.est.estimate()
    if state.mode=="truth":
        value=beta
        offset=tp@past
        apply=true.__matmul__
        adjoint=true.T.__matmul__
    else:
        offset=dp@past+value*(rp@past)
        def apply(u):
            return d@u+value*(r@u)
        def adjoint(q):
            return d.T@q+value*(r.T@q)
    u=forward(w,X)
    p=apply(u)+offset
    mb=objective(p,w,desired)
    g=(adjoint(WEIGHT**2*(p-desired)).reshape(S,N)@X).ravel()+LAMBDA*w
    ag=WEIGHT*apply(forward(g,X))
    gg=g@g
    mu=gg/(ag@ag+LAMBDA*gg) if gg else 1.
    for j in range(41):
        v=ref.project(w-mu*g,state.cap)
        emitted=forward(v,X)
        ma=objective(apply(emitted)+offset,v,desired)
        gap=ma-mb+.25*np.sum((v-w)**2)/mu
        if gap<=1e-14:
            break
        mu*=.5
    else:
        raise ArithmeticError("step search failed")
    state.seconds+=perf_counter()-tic
    t0=tp@past
    out=true@emitted+t0
    tb=objective(true@u+t0,w,desired)
    ta=objective(out,v,desired)
    tic=perf_counter()
    if state.mode!="truth":
        z=r@emitted+rp@past
        error=out+noise-(d@emitted+dp@past)
        state.est.observe(z,error)
    state.seconds+=perf_counter()-tic
    c=metrics(out.reshape(2*M,N),desired[:M*N].reshape(M,N))
    h=metrics((held[0]@emitted+held[1]@past).reshape(2*M,N),htarget)
    l1=float(abs(v.reshape(S,K)).sum(axis=1).max())
    peak=float(abs(np.fft.rfft(v.reshape(S,K),4096)).max())
    if max(l1,peak)>state.cap+1e-12 or not np.isfinite(
            [l1,peak,tb,ta,mb,ma,value,gap,*c.values(),*h.values()]).all():
        raise ArithmeticError("nonfinite result or gain violation")
    state.w=v
    state.hist=np.column_stack((state.hist[:,N:],emitted.reshape(S,N)))
    return dict(beta=beta,estimate=value,abs_error=abs(value-beta),
                true_before=tb,true_after=ta,model_before=mb,model_after=ma,
                gap=gap,backtracks=j,max_l1=l1,peak=peak,norm2=v@v,**c,
                **{"holdout_"+k:h[k] for k in ("bz_nmse","ac_db","dz_power")})


def simulate(seed, scenario, betas, caps=(2.,.5), modes=MODES, scale=1., snr=20.,
             factory=Estimator, make_room=basic_room):
    windows=excitation(seed,scale)
    rng=np.random.default_rng(seed+500000)
    states=[Channel(g,m,factory) for g in caps for m in modes]
    reference=np.zeros((S,H))
    result=[]
    for i in range(120):
        if i in (0,60):
            shift=.28 if i else 0.
            beta=betas[int(i>=60)]
            room=make_room(shift,0.,beta)
            held=make_room(shift,np.pi/M,beta)[2]
        X=windows[i*N:(i+1)*N]
        u=np.zeros((S,N))
        u[5]=X[:,0]
        goal=target(room[2],u.ravel(),reference.ravel())
        hg=target(held,u.ravel(),reference.ravel())
        reference=np.column_stack((reference[:,N:],u))
        desired=np.r_[goal.ravel(),np.zeros(M*N)]
        noise=rng.standard_normal(2*M*N)*np.sqrt(np.mean(goal**2))*10**(-snr/20)
        for st in states:
            row=block(st,X,room,held,desired,hg,noise,beta)
            result.append(dict(seed=seed,scenario=scenario,cap=st.cap,mode=st.mode,block=i,**row))
    timing=[dict(seed=seed,scenario=scenario,cap=s.cap,mode=s.mode,update_feedback_s=s.seconds)
            for s in states]
    return result,timing
