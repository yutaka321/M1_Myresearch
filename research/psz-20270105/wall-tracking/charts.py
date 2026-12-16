"""Draw paired responses and diagnostics from the reported data."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from engine import read, save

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


def tracking():
    tr=[]
    for file in sorted((root/"twD/data").glob("seed_*.csv")):
        tr.extend(read(file))
    fig,axes=canvas("反射が弱くなったとき、いつ推定が追いつくか",
                    "4 kHz・上限 2・6入力平均   ｜   反射係数 0.80 → 0.35。各ブロック開始時に、直前までの観測から推定。")
    source=[]
    for ax,name,title in zip(axes,("fall20","fall0"),("観測 SNR 20 dB","観測 SNR 0 dB")):
        ax.set(title=title,xlabel="移動からの時間（ms）",ylabel="圧力反射係数",ylim=(.19,.95))
        ax.axvline(0,c=grey,lw=1)
        for mode,label,c,style in zip(("all","last4","switch","dual","truth"),
                ("全履歴","直近4","単発検出","単発＋8","真値"),
                (grey,blue,rust,teal,navy),("-","-","-","--",":")):
            line=[r for r in tr if r["scenario"]==name and r["mode"]==("all" if mode=="truth" else mode)]
            y=np.array([float(r["beta" if mode=="truth" else "estimate"]) for r in line]).reshape(6,120)
            y=y.mean(axis=0)
            for i,v in enumerate(y):
                source.append(dict(scenario=name,mode=mode,block=i,mean=v))
            ax.step(32*(np.arange(54,86)-60),y[54:86],where="post",c=c,label=label,ls=style)
        ax.set_xticks([0,160,320,480,640,800])
        ax.set_xlim(-150,800)
    axes[0].legend(loc="upper right",fontsize=10,ncol=2)
    save(out/"tracking.csv",source)
    render(fig,"tracking","20 dBでは緑の破線と橙線が、0 dBでは橙線と灰線が重なる。推定方式は移動時刻を知らない。")


def outcomes():
    table={r["mode"]:r for r in read(root/"twDS/data/means.csv")
           if r["scenario"]=="fall0" and r["loc"]=="held"}
    fig,axes=canvas("係数の追従が改善しても、音場の達成数は増えなかった",
                    "観測 SNR 0 dB・反射低下・上限 2   ｜   移動後 1.92 秒以内に基準を満たした入力数。各方式で同じ6入力。")
    for ax,k,title,color in zip(axes,("beta_hit","move_hit"),
             ("反射係数の推定","未使用点の音場"),(teal,blue)):
        val=[int(table[m][k]) for m in ("all","last4","switch","dual")]
        bars=ax.bar(["全履歴","直近4","単発検出","単発＋8"],val,width=.55,color=color)
        ax.set(title=title,ylabel="達成数（入力）",ylim=(0,7),yticks=[0,1,2,3,4,5,6])
        ax.bar_label(bars,padding=3,fontsize=14)
        ax.grid(axis="x",visible=False)
    render(fig,"outcomes","左：係数の絶対誤差 0.05 以下が3ブロック連続。右：AC 8 dB 以上かつ明側 NMSE 0.35 以下が5ブロック連続。1ブロックは32 ms。")


def gain():
    fig,axes=canvas("移動時に推定履歴を消すと、過大なゲインを抑えられた",
        "FxLMS＋RLS・直接音・各台の初期値 1・κ = 0.5   ｜   既知時刻での初期化は原因を調べるための対照。")
    for ax,folder in zip(axes,("twM1","twM2")):
        x=np.arange(1,121)*.032
        ax.axvline(1.92,c=grey,ls=":",lw=1.5)
        for arm,c,label,style in (("base",rust,"元設定","-"),("delta",blue,"δ = 0.01","-"),
                                 ("reset",teal,"移動時に初期化","--")):
            v=read(root/folder/"data"/(arm+".csv"))
            y=np.array([float(r["peak"]) for r in v])
            ax.semilogy(x,y,c=c,label=label,ls=style)
            if arm=="base":
                ax.text(x[y.argmax()],y.max()*1.25,f"{y.max():.1f}",c=c,ha="center")
        ax.set(title="入力 "+("261711" if folder=="twM1" else "261714"),xlabel="時間（秒）",
               ylabel="境界での最大ゲイン（倍・対数軸）",ylim=(.6,1600),xlim=(0,3.84))
        ax.set_xticks([0,.96,1.92,2.88,3.84])
    axes[0].legend(loc="upper left",fontsize=10)
    render(fig,"gain","縦の点線は移動時刻。128標本ごとの更新後に全台の4096点FFTを評価。原論文とは配置、応答、時間が異なる短区間の数値試験。")


def contrast():
    fig,axes=canvas("急増を抑えても、対称な配置では音が分かれなかった",
        "移動時刻を知らせず、予測残差で経路を再推定。直接音・初期値 1・κ = 0.5   ｜   各点は未使用点の32 ms評価。")
    x=np.arange(1,121)*.032
    for ax,k,title,unit in zip(axes,("holdout_ac_db","holdout_bz_nmse"),
             ("音響コントラスト","明ゾーンの再現誤差"),("AC（dB）","BZ NMSE")):
        ax.axvline(1.92,c=grey,ls=":",lw=1.5)
        ax.axhline(8 if k=="holdout_ac_db" else .35,c=rust,ls=":",label="達成基準")
        for folder,seed,style,c in (("twH1","261715","-",blue),("twH2","261716","--",teal)):
            v=read(root/folder/"data/blind.csv")
            ax.plot(x,[float(r[k]) for r in v],c=c,label=seed,ls=style,lw=1.6)
        ax.set(title=title,xlabel="時間（秒）",ylabel=unit,xlim=(0,3.84))
        ax.set_xticks([0,.96,1.92,2.88,3.84])
    axes[0].set_ylim(-1,9)
    axes[0].legend(loc="center",ncol=3,fontsize=10)
    render(fig,"contrast","縦の点線で両入力とも1回だけ検出。左は2本の曲線が重なる。対策なしの両試験は約2.14秒で安全停止し、末尾値は欠測。")


tracking()
outcomes()
gain()
contrast()
