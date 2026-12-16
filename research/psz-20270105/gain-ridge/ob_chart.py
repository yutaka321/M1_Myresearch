"""True loss vs model feasibility under measurement noise or one-block lag."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from summary import read

out,work=map(Path,sys.argv[1:])
out.mkdir()
navy, blue, rust, grey = "#142d43","#2158a9","#bd491c","#475e73"
plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":12,"text.color":navy,
    "axes.labelcolor":grey,"xtick.color":grey,"ytick.color":grey,"axes.edgecolor":"#b3c5d1",
    "axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,
    "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":11,
    "axes.grid":True,"axes.axisbelow":True,"grid.alpha":.65,"grid.color":"#d9e4ea"})
fig,axes=plt.subplots(1,2,figsize=(14.2,7.2))
fig.subplots_adjust(left=.178,right=.947,bottom=.172,top=.746,wspace=.21)
fig.text(.032,.915,"モデルが予測できなかった損失の増加",weight="bold",fontsize=22)
fig.text(.033,.845,"壁1面の反射係数 0.8  ・  各群4入力 × 120ブロック  ｜  同一ブロックで、更新後の真値損失が増えた回数。",color=grey,fontsize=13)
keys=["matched","direct_only","residual_corrected","current20","current0","lag","fit","fit20"]
names=["真値モデル","直接音のみ","現在圧（理想）","現在圧 ＋ 20 dB","現在圧 ＋ 0 dB","前の残差を加算","反射係数を推定","推定 ＋ 20 dB"]
tables={tag:{(float(r["cap"]),r["mode"]):int(r["rises"]) for r in read(work/tag/"data/means.csv")
             if r["loc"]=="held"} for tag in ("obA2","obF2")}
maxval=max(max(t.values()) for t in tables.values())
for i,(g,ax) in enumerate(zip([2.,.25],axes)):
    y=np.arange(len(keys))
    for j,(tag,label,col) in enumerate([("obA2","既報の入力",blue),("obF2","独立入力",rust)]):
        vals=[tables[tag][g,key] for key in keys]
        bars=ax.barh(y+(j-.5)*.386,vals,.36,color=col,label=label)
        ax.bar_label(bars,padding=3,fontsize=10)
    ax.set_yticks(y,names if i==0 else [""]*len(names))
    ax.set(xlabel="増加したブロック数（件 / 480）",title=f"ゲイン上限 {g:g}",
           ylim=(len(keys)-.5,-.6),xlim=(0,maxval*1.18))
    ax.legend(ncol=2,loc="upper right",fontsize=10)
    ax.grid(axis="y",visible=False)
fig.text(.035,.032,"現在圧は診断用。下3方式は1ブロック前までの観測のみを使用。dB は明側目標の実効値を基準とした観測の信号対雑音比。",color=grey,fontsize=11)
fig.savefig(out/"observation.png",dpi=145)
