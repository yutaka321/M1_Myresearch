"""Compare full versus objective gate on the four development sequences."""
from pathlib import Path
import csv,sys
import matplotlib.pyplot as plt
d=Path(sys.argv[1])
r=[t for t in csv.DictReader(open(d/'means.csv')) if t['loc']=='held']
old=Path(__file__).resolve().parents[1]/'loss-gate/results/means.csv'
r += [dict(t,arm='strict') for t in csv.DictReader(open(old)) if t['arm']=='gate' and t['loc']=='held']
fig,axes=plt.subplots(2,3,figsize=(10,6),constrained_layout=True)
for ax,k,title in zip(axes.flat,['early','later','limited','pesq_nb','sdr','all_ac'],['Initial 160 ms NMSE','Next 1.76 s NMSE','Limited blocks / 240','Full PESQ (NB)','Full SDR (dB)','Full AC (dB)']):
    for i,arm in enumerate(['full','strict','net']):
        values=[float(next(t[k] for t in r if t['scenario']==sc and t['arm']==arm)) for sc in ['down','quiet']]
        ax.bar([x+(i-1)*.26 for x in [0,1]],values,.26,label=arm)
    ax.set_xticks([0,1],['normal','quiet']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
axes[0,0].legend();fig.suptitle('8 kHz direct sound | unseen points | 2 development speakers x 2 sequences')
fig.savefig(d/'comparison.png',dpi=125);plt.close(fig)
