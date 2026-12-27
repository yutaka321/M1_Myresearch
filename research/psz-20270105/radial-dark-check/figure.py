from pathlib import Path
import csv
import matplotlib.pyplot as plt
d=Path(__file__).resolve().parent
a=list(csv.DictReader((d/'cases.csv').open()))
fig,ax=plt.subplots(figsize=(6.4,3.3))
for group,marker,label in [('0','o','No lower loss'),('1','^','Lower loss')]:
    v=[r for r in a if r['lower']==group]
    ax.scatter([float(r['radial_dark'])/float(r['dark_budget']) for r in v],[float(r['loss_difference'])*1e9 for r in v],marker=marker,label=label)
ax.axvline(1,color='grey',ls=':');ax.axhline(0,color='grey',lw=.8)
ax.set(xlabel='Candidate dark power / available budget (unitless)',ylabel='Candidate minus used loss (1e-9)',title='Quiet development speech | 25 matched states')
ax.legend();fig.tight_layout();fig.savefig(d/'comparison.png',dpi=130)
