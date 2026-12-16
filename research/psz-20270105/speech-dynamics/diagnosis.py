"""Exploratory negative control, phase and lag diagnostics. No score realignment."""
from pathlib import Path
import sys
import numpy as np
from common import operator,signal,check,save,read,summarize,digest,S,M,N,T,F
from vss import simulate
from augmented import simulate as combined
from scipy.signal import correlate,stft


def frozen(x,mode):
    record={key:(np.empty((2*M,T)),np.empty((M,T))) for key in ("control","held")}
    previous=np.zeros(S*N)
    history=np.zeros(S*N)
    table=[]
    for i in range(120):
        if i in (0,60):
            paths=[operator(.28 if i else 0.,theta) for theta in (0.,np.pi/M)]
        sl=slice(i*N,(i+1)*N)
        src=np.zeros((S,N))
        src[5]=x[sl]
        u=.1*np.tile(x[sl],S)
        row=dict(block=i,peak=.1,l1=.1,norm2=.1,output_power=u@u/N,
                 max_emit=abs(u).max(),before=None,after=None)
        for ((loc,(y,s)),(a,b)) in zip(record.items(),paths,strict=True):
            y[:,sl]=(a@u+b@previous).reshape(2*M,N)
            s[:,sl]=(a@src.ravel()+b@history)[:M*N].reshape(M,N)
            for key,value in digest(y[:,sl],s[:,sl]).items():
                row[loc+"_"+key]=value
        previous=u
        history=src.ravel()
        table.append(row)
    return record,table,None


def describe(s,y):
    s=s-s.mean()
    y=y-y.mean()
    corr=correlate(y,s,method="fft")[T-33:T+32]/np.sqrt(s@s*(y@y))
    stats=dict(corr=corr[32],best=corr.max(),lag=corr.argmax()-32)
    f,_,X=stft(np.stack([s,y]),fs=F,nperseg=N,noverlap=N//2,
               window="hann",boundary=None,padded=False)
    for i,(lo,hi) in enumerate(((0,1000),(1000,2000),(2000,4001))):
        a,b=X[:,(f>=lo)&(f<hi),:]
        phase=np.angle(a*b.conj())
        stats["nmse"+str(i)]=np.sum(abs(a-b)**2)/np.sum(abs(a)**2)
        stats["angle"+str(i)]=np.degrees(np.sqrt(np.average(phase**2,weights=abs(a*b))))
        stats["gain"+str(i)]=10*np.log10(np.sum(abs(b)**2)/np.sum(abs(a)**2))
    return stats


def main(out,folder):
    check(folder)
    out.mkdir()
    detail=[]
    points,summary,blocks,sources=[],[],[],[]
    for person in (2,3):
        for part in (20,21):
            x,items,scale=signal(folder,person,part,"down")
            sources.extend(items)
            for method,fn in (("frozen",frozen),("base",simulate),("both",combined)):
                meta=dict(person=person,part=part,scenario="down",method=method,scale=scale)
                result=fn(x,method)
                for loc,(y,s) in result[0].items():
                    for j in range(M):
                        detail.append(dict(**meta,loc=loc,mic=j,**describe(s[j],y[j])))
                p,r,b=summarize(x,meta,*result)
                if method=="frozen":
                    points.extend(p)
                    summary.extend(r)
                    blocks.extend(b)
                else:
                    label="sdV" if method=="base" else "sdEV"
                    orig=read(out.parent.parent/label/"data/summary.csv")
                    for row in r:
                        base,=[t for t in orig if all(t[k]==str(row[k]) for k in
                               ("person","part","method","loc"))]
                        assert all(base[k]==("" if v is None else str(v)) for k,v in row.items()
                                   if k!="seconds")
                print(person,part,method,"complete",flush=True)
    for key,rows in (("points",points),("summary",summary),("blocks",blocks),
                     ("sources",sources),("bands",detail)):
        save(out/(key+".csv"),rows)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
