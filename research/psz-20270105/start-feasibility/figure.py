import csv
from pathlib import Path
import matplotlib.pyplot as plt
d=Path(__file__).resolve().parent
a=list(csv.DictReader((d/'events.csv').open()))
fig,ax=plt.subplots(figsize=(7,3))
for label,subset,mark in [('Before movement',[r for r in a if int(r['block'])<60],'o'),('After movement',[r for r in a if int(r['block'])>=60],'^')]:
    ax.scatter([float(r['scale']) for r in subset],[(float(r['scaled_loss'])-float(r['used_loss']))*1e6 for r in subset],label=label,marker=mark)
ax.axhline(0,color='gray',lw=1);ax.set(xlabel='Output-feasible radial scale (unitless)',ylabel='Radial minus used loss (1e-6)',title='25 rising blocks | quiet development speech, direct 8 kHz');ax.legend();fig.tight_layout();fig.savefig(d/'comparison.png')
