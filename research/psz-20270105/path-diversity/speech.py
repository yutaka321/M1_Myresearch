"""Native 8 kHz study. No speech or identifying filenames are written."""
from pathlib import Path
from time import perf_counter
import hashlib
import sys
import warnings
import subprocess
import numpy as np
from scipy.io import wavfile
from scipy.sparse import csr_matrix
from mir_eval.separation import bss_eval_sources
from pesq import pesq
from pystoi import stoi
from probes import geometry,save,read,S,M

REV="26eb9aaf76e81b692f806f9140c2d2777410d7a1"
F=8000
N=256
T=120*N
G=2.
METRICS=("pesq_nb","sdr","si","stoi")


def source(folder,person,part):
    labels=sorted({p.stem.split("_")[1] for p in folder.glob("*.wav")})
    assert len(labels)==6 and 0<=person<4
    idx=10+part
    items=[]
    data=[]
    length=0
    for k in range(40):
        digit=k%10
        take=idx+2*(k//10)
        f=folder/f"{digit}_{labels[person]}_{take}.wav"
        rate,x=wavfile.read(f)
        assert rate==F and x.dtype==np.int16 and x.ndim==1 and len(x)>80
        a=x.astype(float)/32768
        edge=np.sin(np.linspace(0,np.pi/2,40))**2
        a[:40]*=edge
        a[-40:]*=edge[::-1]
        data.extend((a,np.zeros(320)))
        items.append(dict(person=person,part=part,digit=digit,take=take,rate=rate,
             original_frames=len(x),start=length,used_frames=min(len(x),T-length),
             sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        length+=len(a)+320
        if length>=T:
            break
    assert length>=T
    x=np.concatenate(data)[:T]
    mult=min(.075/np.sqrt(np.mean(x*x)),.7/np.max(abs(x)))
    return x*mult,items,mult


def operator(shift,angle):
    a=2*np.pi*np.arange(S)/S
    sp=np.column_stack([5+2*np.cos(a),4+2*np.sin(a)])
    b=2*np.pi*np.arange(M)/M+angle
    ring=.2*np.column_stack([np.cos(b),np.sin(b)])
    mic=np.vstack([ring+[x,4.5+shift] for x in (4.6,5.4)])
    r=np.linalg.norm(mic[:,None]-sp[None],axis=2)
    t=F*r/343
    n=t.astype(int)
    assert n.min()>0 and n.max()<N-1
    delays=np.stack([n,n+1])
    gains=np.stack([1-(t-n),t-n])/(4*np.pi*r)
    col=(np.arange(S)[None,None,:,None]*2*N+N+np.arange(N)-delays[...,None])
    row=np.broadcast_to(np.arange(2*M)[None,:,None,None]*N+np.arange(N),col.shape)
    values=np.broadcast_to(gains[...,None],col.shape)
    mat=csr_matrix((values.ravel(),(row.ravel(),col.ravel())),shape=(2*M*N,S*2*N))
    ids=np.arange(S*2*N).reshape(S,-1)
    return mat[:,ids[:,N:].ravel()],mat[:,ids[:,:N].ravel()]


def project(v):
    for x in v:
        if np.sum(abs(x))>G:
            b=np.sort(abs(x))[::-1]
            threshold=(np.cumsum(b)-G)/np.arange(1,len(b)+1)
            x[:]=np.sign(x)*np.maximum(abs(x)-threshold[b>threshold][-1],0)
    return v


def sisdr(s,y):
    a=s-s.mean()
    b=y-y.mean()
    projected=a*((a@b)/(a@a))
    return 10*np.log10((projected@projected)/np.sum((b-projected)**2))


def evaluate(s,y):
    results={}
    problems=[]
    for k,func in zip(METRICS,(
            lambda:pesq(F,s,y,"nb"),
            lambda:bss_eval_sources(s[None,:],y[None,:],compute_permutation=False)[0][0],
            lambda:sisdr(s,y),lambda:stoi(s,y,F,extended=False))):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",FutureWarning)
                value=float(func())
            if not np.isfinite(value) or (k=="pesq_nb" and value<=0):
                raise ValueError("invalid")
            results[k]=value
        except Exception as exc:
            results[k]=None
            problems.append(k+"/"+type(exc).__name__)
    results["missing"]=" ".join(problems)
    return results


def digest(y,s):
    bz,dz=np.split(y,2)
    p=np.mean(s*s)
    bright,dark=np.mean(bz**2),np.mean(dz**2)
    return dict(ac=10*np.log10(bright/dark) if bright>0 and dark>0 else None,
                bz=np.mean((bz-s)**2)/p if p>0 else None,dz=dark,target=p)


def control(x,mode,alpha=2.5,steps=1):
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
        lam=1.e-4*(max(.02,power/.45) if mode=="power" else 1.)
        if mode=="low":
            lam=2.e-5
        elif mode=="plus":
            lam=2.e-5+1.e-4*max(.02,power/.45)
        if isinstance(mode,float):
            lam=mode
        off=b@past
        def emit(v):
            return (v@window.T).ravel()
        def objective(v):
            res=a@emit(v)+off-target
            return .5*((W2*res)@res+lam*np.sum(v*v))
        initial=objective(w)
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
        tab=dict(block=i,lam=lam,power=power,peak=peak,l1=l1,norm2=np.sum(w*w),
                 output_power=u@u/N,max_emit=abs(u).max(),before=initial,after=after,gap=maxgap)
        for key,data,reference in (("control",out,goal),("held",held,held_goal)):
            y,s=record[key]
            y[:,idx]=data.reshape(2*M,N)
            s[:,idx]=reference[:M*N].reshape(M,N)
            for k,v in digest(y[:,idx],s[:,idx]).items():
                tab[key+"_"+k]=v
        table.append(tab)
    return record,table,elapsed


def analyze(x,meta,mode,alpha,steps):
    record,table,seconds=control(x,mode,alpha,steps)
    points,means=[],[]
    for loc,(y,s) in record.items():
        common=dict(**meta,loc=loc)
        data=[]
        for j in range(M):
            pair=evaluate(s[j],y[j])
            data.append(pair)
            points.append(dict(**common,mic=j,**pair))
        row=dict(**common,seconds=seconds,peak=max(t["peak"] for t in table),
                 max_l1=max(t["l1"] for t in table),max_emit=max(t["max_emit"] for t in table),
                 clip_samples=int(sum(np.count_nonzero(abs(a)>=1.) for a in (s,y,x))),
                 output=np.mean([t["output_power"] for t in table]),
                 rises=sum(t["after"]>t["before"]+1e-13 for t in table))
        for k in METRICS:
            vals=[p[k] for p in data if p[k] is not None]
            row[k]=np.mean(vals) if vals else None
            row[k+"_n"]=len(vals)
        for section,idx in (("all",slice(None)),("move",slice(60*N,70*N)),("tail",slice(110*N,None))):
            for k,v in digest(y[:,idx],s[:,idx]).items():
                row[section+"_"+k]=v
        for name,start in (("start",0),("move",60)):
            valid=[t[loc+"_target"]>row["all_target"]*1e-4 and t[loc+"_ac"] is not None
                    and t[loc+"_ac"]>=8 and t[loc+"_bz"]<=.35 for t in table[start:start+60]]
            row[name+"_ms"]=next((32*t for t in range(5,61) if all(valid[t-5:t])),None)
        means.append(row)
    return points,means,[dict(**meta,**t) for t in table]


def main(out,folder,group,methods):
    geometry()
    assert subprocess.check_output(["git","-C",str(folder),"rev-parse","HEAD"],text=True).strip()==REV
    out.mkdir()
    sources,points,summary,blocks=[],[],[],[]
    for person in {"dev":(0,1),"valid":(2,3),"repeat":(0,)}[group]:
        for part in ([0] if group=="repeat" else (0,1)):
            x,items,scale=source(folder/"recordings",person,part)
            sources.extend(items)
            for name,(mode,alpha,steps) in methods.items():
                meta=dict(person=person,part=part,method=name,alpha=alpha,steps=steps,scale=scale)
                p,r,b=analyze(x,meta,mode,alpha,steps)
                print(person,part,name,r[0]["pesq_nb"],r[0]["sdr"],r[0]["si"],r[0]["all_ac"])
                points.extend(p)
                summary.extend(r)
                blocks.extend(b)
            for name,values in (("sources",sources),("points",points),("summary",summary),("blocks",blocks)):
                save(out/(name+".csv"),values)


BASE={"fixed":("fixed",2.5,1),"power":("power",2.5,1)}
if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],BASE)
