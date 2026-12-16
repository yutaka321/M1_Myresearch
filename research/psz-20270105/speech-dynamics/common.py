"""Shared 8 kHz inputs and pointwise metrics. Only summaries leave the experiment."""
from pathlib import Path
import hashlib
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"path-diversity"))
from speech import (geometry,save,read,evaluate,digest,operator,source,project,
                    REV,S,M,N,F,T,METRICS)
CHANGE={"down":30,"up":30,"late":90,"steady":30}
P0=.075**2


def check(folder):
    geometry()
    assert subprocess.check_output(["git","-C",str(folder),"rev-parse","HEAD"],text=True).strip()==REV
    assert not subprocess.check_output(["git","-C",str(folder),"status","--porcelain"])


def signal(folder,person,part,scenario):
    x,items,gain=source(folder/"recordings",person,part)
    j=CHANGE[scenario]*N
    if scenario!="steady":
        t=np.clip((np.arange(T)-j)/39.,0.,1.)
        a=.75+.25*np.cos(np.pi*t)
        x*=1.5-a if scenario=="up" else a
    return x,items,gain


def summarize(x,meta,record,table,seconds):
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
                 rises=sum(t["after"]>t["before"]+1e-13 for t in table) if table[0]["before"] is not None else None)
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
        at=CHANGE[meta["scenario"]]
        period=slice(at*N,(at+10)*N)
        for k,v in digest(y[:,period],s[:,period]).items():
            row["change_"+k]=v
        row["post_output"]=np.mean([t["output_power"] for t in table[at:at+10]])
        row["max_norm2"]=max(t["norm2"] for t in table)
        row["source_sha256"]=hashlib.sha256(x.tobytes()).hexdigest()
        row["target_sha256"]=hashlib.sha256(s.round(11).astype("<f8").tobytes()).hexdigest()
        means.append(row)
    return points,means,[dict(**meta,**t) for t in table]
