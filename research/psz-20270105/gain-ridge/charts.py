"""Draw interaction curves and separate joint/individual reachability."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from summary import read

out, root = map(Path,sys.argv[1:])
out.mkdir()
navy, blue, teal, rust, grey = "#142d43","#2158a9","#007a6a","#bd491c","#475e73"
font_manager.findfont("Noto Sans CJK JP",fallback_to_default=False)
plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":12,"text.color":navy,
    "axes.labelcolor":grey,"xtick.color":grey,"ytick.color":grey,"axes.edgecolor":"#b3c5d1",
    "axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,
    "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":13,
    "axes.grid":True,"axes.axisbelow":True,"grid.alpha":.65,"grid.color":"#d9e4ea",
    "axes.unicode_minus":False,"lines.linewidth":2.3})


def canvas(title,note):
    fig,axes=plt.subplots(1,2,figsize=(13.8,6.4))
    fig.subplots_adjust(left=.082,right=.967,bottom=.209,top=.703,wspace=.28)
    fig.text(.04,.906,title,weight="bold",fontsize=21)
    fig.text(.041,.831,note,color=grey,fontsize=12.5)
    return fig,axes


def render(fig,name,note):
    fig.text(.04,.031,note,color=grey,fontsize=11)
    fig.savefig(out/(name+".png"),dpi=145)
    plt.close(fig)


def rows(folder):
    return [r for r in read(root/folder/"data/means.csv") if r["loc"]=="held"]


def plot_grid():
    grid={(float(r["cap"]),float(r["lam"])):r for r in rows("gxS")}
    fig,axes=canvas("上限と正則化を変えると、明側の誤差と暗側の漏洩はどう動くか",
                    "4 kHz  ・  未使用点  ・  末尾10ブロックの8入力平均  ｜  どちらの縦軸も小さいほど良い。")
    for ax,field,title,unit,scale in zip(axes,("tail_bz","tail_dz"),("明ゾーンの再現誤差","暗ゾーンの残留電力"),
            ("BZ NMSE","DZ 平均二乗（×$10^{-5}$）"),(1,1e5)):
        for g,color,m in zip([2.,1.,.5,.25],[blue,grey,teal,rust],["o","x","s","^"]):
            y=[float(grid[g,l][field])*scale for l in (0,1e-4,4e-4,1.6e-3)]
            ax.plot(range(4),y,label="G = "+str(g),marker=m,c=color,ls="--" if g==1 else "-")
        ax.set_xticks(range(4),["0","1","4","16"])
        ax.set(title=title,xlabel="正則化係数 λ（×$10^{-4}$）",ylabel=unit)
    axes[0].legend(loc="upper left",ncol=2,fontsize=10)
    render(fig,"grid","横軸は4条件を等間隔に表示。G は各スピーカーの係数絶対値和の上限。G = 1 と 2 は強い正則化で重なる。")


def plot_reach():
    fig,axes=canvas("移動後、二つの条件を同時に満たした入力はいくつか",
        "λ = 0.0001  ・  未使用点  ・  各群8入力  ｜  移動から1.92秒以内に5ブロック連続で達成した場合を1件とする。")
    for ax,tag,title in zip(axes,("gxS","gxC"),("初回の8入力","別の8入力で追試")):
        table={float(r["cap"]):r for r in rows(tag) if float(r.get("lam",.0001))==.0001}
        for j,(key,label,col) in enumerate([("ac","AC ≥ 8 dB",blue),("bz","NMSE ≤ 0.35",teal),("joint","同時達成",rust)]):
            ys=[int(table[g]["move_"+key+"_n"]) for g in [2.,.5,.25]]
            bar=ax.bar(np.arange(3)+.236*(j-1),ys,.221,label=label,color=col)
            ax.bar_label(bar,padding=2,fontsize=11)
        ax.set_xticks(range(3),["2","0.5","0.25"])
        ax.set_yticks(range(0,9,2))
        ax.set(title=title,ylim=(0,10.7),xlabel="ゲイン上限 G",ylabel="達成した入力数（件 / 8）")
        ax.grid(axis="x",visible=False)
        ax.legend(loc="upper center",ncol=3,fontsize=10,handlelength=1.2,columnspacing=1.4)
    render(fig,"reach","各入力で制御に使わなかった8点を集計。未達は、観測期間内にこの基準を満たさなかったことを表す。")


def plot_time():
    fig,axes=canvas("移動前後の追従と、制御に使わなかった点での誤差",
        "4 kHz  ・  λ = 0.0001  ・  8入力のブロック平均  ｜  縦の破線で両中心を +y へ 0.28 m 移動。")
    records=[r for tag in ("gx1","gx2") for r in read(root/tag/"data/blocks.csv") if r["policy"]=="base"]
    for ax,name,threshold,title,unit in zip(axes,("ac_db","bz_nmse"),(8,.35),("音響コントラスト","明側の再現誤差"),("AC（dB）","BZ NMSE")):
        for g,col in zip((2.,.5,.25),(blue,teal,rust)):
            y=np.array([float(r["holdout_"+name]) for r in records if float(r["cap"])==g]).reshape(8,120)
            ax.plot(np.arange(1,121)*.032,y.mean(axis=0),color=col,label=f"G = {g:g}",lw=1.8)
        ax.axvline(1.92,c=navy,ls="--",lw=1.3)
        ax.axhline(threshold,c=grey,ls=":",lw=1.6)
        ax.set(title=title,ylabel=unit,xlabel="ブロック終了時刻（秒）",xlim=(0,3.84))
        ax.set_xticks(np.arange(5)*.96)
    axes[0].legend(ncol=3,loc="lower right",fontsize=10,frameon=True,framealpha=0.92)
    render(fig,"tracking","横の点線は AC 8 dB と BZ NMSE 0.35。達成判定は入力ごとに行い、ここに示した平均曲線では判定しない。")


if __name__=="__main__":
    plot_grid()
    plot_reach()
    plot_time()
