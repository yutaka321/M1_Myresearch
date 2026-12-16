"""Draw paired responses and diagnostics from the reported data."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from probes import read,save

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


def compare():
    table=[r for r in data("pdV","summary") if r["loc"]=="held" and r["method"] in ("fixed","low")]
    fig,axes=canvas("未使用点で、検証した4系列すべての音質指標が上昇",
             "英語の数字発声・8 kHz・各系列3.84秒   ｜   点は明側の未使用8点の平均。V2、V3 は開発に使わなかった2話者。")
    for ax,k,title,unit in zip(axes,("pesq_nb","sdr"),("狭帯域 PESQ","BSS Eval SDR"),("PESQ（MOS-LQO）","SDR（dB）")):
        for j,(method,label,c) in enumerate([("fixed","基準  λ = 0.0001",grey),("low","候補  λ = 0.00002",teal)]):
            y=[float(r[k]) for r in table if r["method"]==method]
            if j:
                for i in range(4):
                    ax.plot([i-.13,i+.13],[a[i],y[i]],color=grey,alpha=.75,lw=2)
            ax.scatter(np.arange(4)+(.13 if j else -.13),y,label=label,color=c,s=80,zorder=3)
            a=y
        ax.set_xticks(range(4),["V2−1","V2−2","V3−1","V3−2"])
        ax.set(xlim=(-.46,3.46),title=title,ylabel=unit,xlabel="話者と系列")
        ax.grid(axis="x",visible=False)
    axes[0].set_ylim(1.85,2.72)
    axes[1].set_ylim(4.2,6.45)
    axes[0].legend(ncol=2,fontsize=10,loc="upper left")
    render(fig,"quality","同じ系列の基準と候補を線で接続。4系列は独立した4人分ではない。固定の真値直接音モデルを使い、1.92秒で位置を変更。")


def limits():
    d=data("pdT2","paired")
    fig,axes=canvas("高いPESQが得られた設定ほど、出力の増加も大きい",
                  "検証話者・明側の未使用点   ｜   各点は同じ話者の2系列平均。破線は事前の出力上限（基準の1.25倍）。")
    for i,ax in enumerate(axes):
        ax.axvline(1.25,c=rust,ls="--",lw=1.6)
        ax.axhline(0,c=grey,lw=1)
        for mode,label,c,marker in (("fixed","基準",grey,"s"),("power","電力連動",rust,"^"),
                                   ("plus","固定＋電力連動",blue,"D"),("low","候補",teal,"o")):
            r=next(r for r in d if r["group"]=="valid" and int(r["person"])==i+2 and r["loc"]=="held" and r["method"]==mode)
            x=float(r["ratio_output"])
            y=float(r["diff_pesq_nb"])
            ax.scatter(x,y,color=c,s=95,marker=marker,zorder=4)
            dx,dy={"fixed":(10,-3),"plus":(5,-23),"low":(-32,15),"power":(8,-5) if not i else (-69,2)}[mode]
            ax.annotate(label,(x,y),xytext=(dx,dy),textcoords="offset points",color=c,fontsize=11)
        ax.set(title="話者 V"+str(i+2),xlim=(.94,1.98),ylim=(-.10,1.19),
               xlabel="全台の平均出力電力（基準比）",ylabel="PESQ の差（候補各方式 − 基準）")
    render(fig,"budget","入力電力連動のみの方式は出力制約を超えた。候補は開発話者の制御点だけを使い、検証前に選んだ。")


def levels():
    table=[r for r in data("pdT2","means") if r["group"]=="level" and r["loc"]=="held"]
    fig,axes=canvas("音量を半分にしたとき、λも4分の1にすると結果が戻る",
              "開発2話者の別録音・未使用点   ｜   全区間に一様な振幅倍率を適用。各方式で同じ4系列を使用。")
    for ax,k,title,unit in zip(axes,("pesq_nb","sdr"),("狭帯域 PESQ","BSS Eval SDR"),("PESQ（MOS-LQO）","SDR（dB）")):
        for mode,label,c,m in [("fixed","基準",grey,"s"),("low","候補",teal,"o")]:
            v=[float(next(r for r in table if r["level"]==level and r["method"]==mode)[k])
               for level in ("nominal","half","scaled")]
            ax.plot(range(3),v,color=c,label=label,marker=m,ms=8)
        ax.set_xticks([0,1,2],["元の音量","振幅 0.5倍","振幅 0.5倍\nλ も 0.25倍"])
        ax.set(title=title,ylabel=unit,xlim=(-.25,2.25))
    axes[0].legend(loc="lower left",fontsize=10)
    render(fig,"level","倍率は基準と候補の両方に適用。発話の途中で音量が変わる場合や入力レベルが未知の場合は未検証。")


def path():
    fig,axes=canvas("経路を見分けられても、同じ時間で音が分離できるとは限らない",
              "直接音・4 kHz・3入力平均   ｜   各位置で640 ms校正。移動時刻は既知。校正中の瞬時総出力は共通。")
    for j,(ax,k,title,unit) in enumerate(zip(axes,("path","holdout_ac_db"),
           ("FxLMS＋RLS の相対経路誤差","未使用点の音響コントラスト"),("相対誤差","AC（dB）"))):
        ax.axvline(1.92,color=grey,ls=":",lw=1.2)
        for a in (0,1.92):
            ax.axvspan(a,a+.64,color="#e6eef5",alpha=.70)
        x=np.arange(1,121)*.032
        for mode,label,c in [("equal","全台同一",grey),("rotate","切替校正",blue)]:
            y=np.mean([[float(r[k]) for r in data("pd"+str(n),mode)] for n in (1,2,3)],axis=0)
            ax.plot(x,y,c=c,label=label,lw=1.9)
        if j:
            f=np.mean([[float(r[k]) for r in data("pdF0",str(n)+"_2.0_rotate")] for n in range(261731,261734)],axis=0)
            ax.plot(x,f,c=teal,label="切替校正＋射影VSS",lw=1.8)
        ax.set(title=title,ylabel=unit,xlabel="時間（秒）",xlim=(0,3.84))
        ax.set_xticks([0,.64,1.92,2.56,3.84])
        ax.legend(loc="center right" if not j else "lower right",fontsize=10)
    axes[1].set_ylim(-11,13)
    render(fig,"paths","薄い青の区間は校正。灰・青はFxLMS、緑は校正後の経路を固定した射影VSS。更新周期、先読み、損失の重みが異なる。")


def reverb():
    table=data("pdT2","reverb")
    fig,axes=canvas("後期残響の補正に古い残差を使うと、再現誤差が増えた",
                    "合成した後期残響・6入力・上限 2   ｜   未使用点における末尾320 msの平均。横軸は経路エネルギーの比。")
    for ax,k,title,unit in zip(axes,("tail_holdout_bz_nmse","tail_holdout_ac_db"),
                ("明側の再現誤差","音響コントラスト"),("BZ NMSE","AC（dB）")):
        for mode,label,c,m in [("ignore","補正なし",navy,"o"),("lag1","32 ms前",blue,"s"),
                               ("lag2","64 ms前",rust,"^"),("truth","現在値・診断",teal,"D")]:
            y=[float(next(r for r in table if r["db"]==db and r["mode"]==("ignore" if db=="off" else mode))[k])
               for db in ("off","-20","-10")]
            ax.plot(range(3),y,color=c,label=label,marker=m,ms=7,lw=1.7,ls="--" if mode=="truth" else "-")
        ax.set_xticks([0,1,2],["直接音のみ","−20 dB","−10 dB"])
        ax.set(title=title,ylabel=unit,xlabel="後期残響と直接音のエネルギー比")
    axes[0].legend(loc="upper left",fontsize=10)
    render(fig,"reverb","後期成分は50〜250 msの指数減衰雑音。直接音のみの点は共通。各経路を独立に生成した数値試験。")


compare()
limits()
levels()
path()
reverb()
