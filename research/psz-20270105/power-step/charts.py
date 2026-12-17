"""Draw paired responses and diagnostics from the reported data."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from controller import read,save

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


def data(label,kind):
    return read(root/label/"data"/(kind+".csv"))




means=data("cbT2","means")
speakers=data("cbT2","speakers")
loss=data("cbT2","loss")
track=data("cbT2","tracking")
times=data("cbT2","times")


def cols(ax,labels,values,colors,title,unit,ymax,fmt=".3f",threshold=None):
    ax.grid(axis="x",visible=False)
    ax.bar(range(len(labels)),values,color=colors,width=.59)
    ax.set_xticks(range(len(labels)),labels,fontsize=11)
    ax.set(ylim=(0,ymax),title=title,ylabel=unit)
    if threshold:
        ax.axhline(threshold,color=navy,ls="--",lw=1.4,zorder=4)
    for j,v in enumerate(values):
        ax.text(j,v+ymax*.024,format(v,fmt),weight="bold",ha="center",color=colors[j])


def primary():
    fig,axes=canvas("総出力を上限内に戻し、SDRは前回とほぼ同じ水準に",
             "同じ検証2話者・4系列、8 kHz   ｜   左は未使用8点、右は各話者の2系列平均。前回案は放射電力の罰則のみで、累積上限なし。")
    methods=["base","both","line","double"]
    labels=["固定 λ","前回案","線分のみ","線分＋η倍増"]
    colors=[grey,rust,blue,teal]
    dd={r["method"]:r for r in means if r["split"]=="valid" and r["loc"]=="held"}
    ax=axes[0]
    for j,m in enumerate(methods):
        p,d=float(dd[m]["pesq_nb"]),float(dd[m]["sdr"])
        ax.scatter(p,d,s=96,color=colors[j],zorder=6)
        ax.annotate(labels[j]+f"  {p:.3f} / {d:.2f}",(p,d),
                    xytext=[(10,3),(-99,-28),(10,-2),(-120,18)][j],textcoords="offset points",
                    color=colors[j],weight="bold",fontsize=11)
    ax.set(xlim=(1.95,3.18),ylim=(5.32,7.65),xlabel="狭帯域 PESQ",ylabel="SDR（dB）",title="明側の音声品質")
    ax=axes[1]
    for j,m in enumerate(methods):
        vals=[float(r["ratio_output"]) for r in speakers if r["split"]=="valid" and
              r["loc"]=="control" and r["method"]==m]
        ax.bar(np.arange(2)+(j-1.5)*.19,vals,width=.17,color=colors[j],label=labels[j])
        if j in (1,3):
            for k,v in enumerate(vals):
                ax.text(k+(j-1.5)*.19,v+.025,f"{v:.3f}",ha="center",fontsize=10.5,color=colors[j],weight="bold")
    ax.set_xticks([0,1],["検証話者 2","検証話者 3"])
    ax.set(ylabel="固定 λ に対する比（倍）",ylim=(0,1.70),title="10台の合計出力")
    ax.axhline(1.25,ls="--",lw=1.5,color=navy)
    ax.grid(axis="x",visible=False)
    ax.legend(ncols=2,loc="upper left",fontsize=10.5)
    render(fig,"quality","破線は1.25倍の上限。線分＋η倍増のPESQは前回案より0.043低い。前回案に比べ、暗側の残留電力も減少した。")


def causes():
    fig,axes=canvas("線分だけでは、損失が増える場面が38回残った",
        "開発用の小音量4系列・480ブロック   ｜   目的関数が変わる影響を除くため、全方式を前回と同じ損失で採点。")
    modes=["post","line","plane","double"]
    labels=["一律縮小","線分","平面","線分＋η倍増"]
    colors=[grey,blue,rust,teal]
    dd={r["method"]:r for r in loss if r["split"]=="dev" and r["scenario"]=="quiet"}
    for ax,k,title,maximum in zip(axes,("active","common_rises"),("出力の制限が必要な回数","制限後に損失が増えた回数"),(156,56)):
        cols(ax,labels,[int(dd[m][k]) for m in modes],colors,title,"回数（全480ブロック）",maximum,"d")
    render(fig,"loss","ηを0.0005から0.001にすると増加は開始直後の3回のみ。平面上で今の損失を下げても、次のブロックの履歴や残量は変わる。")


def tracking():
    fig,axes=canvas("移動後に続かないのは、主に明側の波形再現",
        "線分＋η倍増、移動後1.92秒・未使用点   ｜   各基準を満たした最長連続ブロック数。破線は5回連続（160 ms）の達成条件。")
    for ax,split,title in zip(axes,("valid","fresh"),("前回と同じ録音","別の録音・同じ検証話者")):
        rr=sorted([r for r in track if r["split"]==split and r["scenario"]=="down"
                   and r["method"]=="double" and r["loc"]=="held"],key=lambda t:(t["person"],t["part"]))
        for j,(k,name,color) in enumerate((("run_ac","AC ≥ 8 dB",blue),("run_bz","明側 NMSE ≤ 0.35",rust),
                                         ("run_joint","両方",teal))):
            vals=[int(r[k]) for r in rr]
            ax.bar(np.arange(4)+(j-1)*.245,vals,width=.22,color=color,label=name)
            for i,v in enumerate(vals):
                ax.text(i+(j-1)*.245,v+.3,str(v),ha="center",color=color,fontsize=10,weight="bold")
        ax.axhline(5,ls="--",lw=1.4,color=navy)
        ax.set(title=title,ylabel="最長連続数（1ブロック32 ms）",ylim=(0,20))
        ax.set_xticks(range(4),["V2・1","V2・2","V3・1","V3・2"])
        ax.grid(axis="x",visible=False)
        ax.legend(fontsize=10,ncols=3,loc="upper left",columnspacing=.9)
    render(fig,"tracking","V2・V3 は話者、末尾は系列番号。目標電力が全区間の0.0001倍以下なら連続は途切れる。2種類の最長区間が重なるとは限らない。")


def stress():
    fig,axes=canvas("別録音では、小さい声ほど出力制限の影響が大きい",
        "新たな録音を連結した4系列   ｜   0.96秒で振幅半減、1.92秒に移動。小音量は、これに加えて全体を振幅0.5倍にした条件。")
    ax=axes[0]
    for j,(m,name,col) in enumerate((("base","固定 λ",grey),("line","線分のみ",blue),("double","線分＋η倍増",teal))):
        vals=[float(next(t["pesq_nb"] for t in means if t["method"]==m and t["scenario"]==sc
              and t["split"]=="fresh" and t["loc"]=="held")) for sc in ("down","quiet")]
        ax.bar(np.arange(2)+(j-1)*.245,vals,width=.22,label=name,color=col)
        for i,v in enumerate(vals):
            ax.text(i+(j-1)*.245,v+.06,f"{v:.3f}",color=col,ha="center",fontsize=10.5,weight="bold")
    ax.set_xticks([0,1],["通常音量","小音量"])
    ax.set(title="未使用点のPESQ",ylim=(0,3.7),ylabel="狭帯域 PESQ")
    ax.legend(ncols=3,loc="upper left",fontsize=10)
    ax.grid(axis="x",visible=False)
    rows=[next(r for r in loss if r["scenario"]==sc and r["split"]=="fresh" and r["method"]=="double")
          for sc in ("down","quiet")]
    cols(axes[1],["通常音量","小音量"],[int(r["active"]) for r in rows],[teal,rust],
         "線分＋η倍増で出力を制限した回数","回数（全480ブロック）",290,"d")
    render(fig,"stress","同じ4系列の音量だけを変えた比較。共通損失の増加は2回から41回に増え、移動後の同時達成は1系列から0系列に減った。")


primary()
causes()
tracking()
stress()
