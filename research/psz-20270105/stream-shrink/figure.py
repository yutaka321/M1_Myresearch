from pathlib import Path
import csv
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
rr=list(csv.DictReader((D/'results/series.csv').open()))
f,ax=plt.subplots(1,2,figsize=(7,3.3))
for a,(k,l) in zip(ax,[('pesq_nb','NB PESQ difference'),('sdr','BSS Eval SDR difference (dB)')]):
    for sc,m,c in [('down','o','tab:blue'),('quiet','x','tab:orange')]:
        v=[r for r in rr if r['loc']=='held' and r['scenario']==sc]
        dv=[float(x[k])-float(y[k]) for x,y in zip(v[1::2],v[::2])]
        a.scatter(range(1,5),dv,marker=m,label=sc,color=c)
    a.axhline(0,color='grey',lw=.6); a.set(xticks=[1,2,3,4],xlabel='Development series',ylabel=l)
ax[0].legend();f.suptitle('Streaming shrink minus net-descent | held points, 8 kHz'); f.tight_layout();f.savefig(D/'results/effect.png',dpi=140)
