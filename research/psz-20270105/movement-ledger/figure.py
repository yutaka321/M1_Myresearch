"""Create a figure from saved per-series results; no experiment rerun."""
from pathlib import Path
import csv,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=Path(__file__).resolve().parent/'results'
with (d/'means.csv').open() as f: rows=list(csv.DictReader(f))
fig,ax=plt.subplots(1,3,figsize=(10.5,3.8),layout='constrained')
for a,key,title,unit in zip(ax,['after_move_bz','pesq_nb','sdr'],['After move','Whole utterance','Whole utterance'],['Bright-zone NMSE','PESQ (narrowband)','BSS Eval SDR (dB)']):
    for i,(arm,label) in enumerate([('intact','Intact budget'),('reduced','Reduced budget')]):
        values=[float(next(r[key] for r in rows if r['loc']=='held' and r['scenario']==sc and r['arm']==arm)) for sc in ['down','quiet']]
        a.bar(np.array([0,1])+(i-.5)*.36,values,width=.34,label=label,color=['#0d6478','#cf762d'][i])
    a.set(title=title,ylabel=unit,xticks=[0,1],xticklabels=['Normal','Quiet']);a.spines[['top','right']].set_visible(False)
ax[0].legend(fontsize=8)
fig.suptitle('Unseen microphones | 2 development speakers, 4 series | 8 kHz')
fig.savefig(d/'comparison.png',dpi=150)
