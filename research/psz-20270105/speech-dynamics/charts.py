"""Draw paired responses and diagnostics from the reported data."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from common import read,save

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



means=data("sdT","means")
speakers=data("sdT","speakers")
valid={r["method"]:r for r in means if r["loc"]=="held" and r["split"]=="valid"}


def paired():
    table=data("sdT","paired_vs_base")
    rr=[r for r in table if r["loc"]=="held" and r["method"]=="both"]
    fig,axes=canvas("音量低下と移動を含む4系列で、PESQとSDRがともに上昇",
       "8 kHz・3.84秒   ｜   明側の未使用8点平均。基準に対する併用案の差を示す。V2・V3 は検証2話者、各2系列。")
    for ax,key,title,end in zip(axes,("pesq_nb","sdr"),("狭帯域 PESQ の変化","BSS Eval SDR の変化（dB）"),(1.12,2.65)):
        vals=[float(r[key]) for r in rr]
        ax.barh(range(4),vals,height=.55,color=[blue,blue,teal,teal])
        ax.set_yticks(range(4),[f"V{r['person']}・{int(r['part'])-19}" for r in rr])
        ax.invert_yaxis()
        ax.set(xlim=(0,end),title=title,xlabel="併用案 − 固定 λ 基準"+("（dB）" if key=="sdr" else ""))
        ax.grid(axis="y",visible=False)
        for j,v in enumerate(vals):
            ax.text(v+end*.018,j,f"+{v:.3f}",va="center",color=navy,weight="bold")
    render(fig,"paired","振幅は0.96秒から半分に、両ゾーンは1.92秒で28 cm移動。総出力の条件を満たさないため、採用は保留。")


def comparison():
    fig,axes=canvas("PESQの高さだけでは、音を届ける場所を分けられたか分からない",
        "同一の4系列・未使用点   ｜   等係数固定は音場を制御しない対照。FxLMSは標本ごとに更新し、VSSは真の経路と32 ms分の入力を使う。")
    names=["frozen","rls","ideal","base","both"]
    labels=["等係数固定","FxLMS＋RLS","FxLMS 真値","VSS 基準","VSS 併用"]
    for ax,k,title,end in zip(axes,("pesq_nb","all_ac"),("明側の発話品質","明側と暗側の電力差"),(4.25,9.4)):
        vals=[float(valid[m][k]) for m in names]
        ax.barh(range(5),vals,height=.58,color=["#95a9ba",rust,"#dc956d",blue,teal])
        ax.set_yticks(range(5),labels if k=="pesq_nb" else [])
        ax.invert_yaxis()
        ax.set(xlim=(-.04,end),title=title,xlabel="狭帯域 PESQ" if k=="pesq_nb" else "音響コントラスト AC（dB）")
        ax.grid(axis="y",visible=False)
        for j,v in enumerate(vals):
            ax.text(max(0,v)+end*.018,j,f"{v if abs(v)>.0001 else 0:.3f}",va="center",weight="bold")
    fig.subplots_adjust(left=.13,wspace=.17)
    render(fig,"contrast","各方式の全区間平均。等係数固定とオンライン推定のACはほぼ0 dB。短い発話条件のため、長時間の性能や論文値への一般化はできない。")


def limits():
    fig,axes=canvas("開発条件で抑えられた総出力が、検証話者では上限を超えた",
        "制御点・移動前に振幅を半減   ｜   話者ごとの2系列平均を固定 λ 基準で割った値。1.25倍以下が今回の許容範囲。")
    for ax,k,title in zip(axes,("ratio_output","ratio_all_dz"),("10台の総出力","暗側の残留電力")):
        for i,(m,label,col) in enumerate((("low","小さい固定 λ",grey),("memory","電力連動 λ",rust),("both","併用案",teal))):
            vals=[float(next(r[k] for r in speakers if r["scenario"]=="down" and r["loc"]=="control"
                          and r["method"]==m and r["person"]==str(p))) for p in range(4)]
            ax.scatter(np.arange(4)+(i-1)*.15,vals,color=col,label=label,s=77,zorder=5)
            if m=="both":
                for p,v in enumerate(vals):
                    ax.text(p+.15,v-.042,f"{v:.3f}",ha="center",va="top",fontsize=10,color=teal,weight="bold")
        ax.axhspan(1.25,1.65,color="#fff0e8")
        ax.axhline(1.25,ls="--",color=rust,lw=1.5)
        ax.axhline(1,color=navy,lw=1)
        ax.set(ylim=(.75,1.62),xlim=(-.55,3.55),title=title,ylabel="基準比（倍）")
        ax.set_xticks(range(4),["開発 0","開発 1","検証 2","検証 3"])
        ax.grid(axis="x",visible=False)
    axes[0].legend(ncols=3,loc="upper left",fontsize=10)
    render(fig,"limits","併用案は電力連動 λ に放射電力の罰則と休止中の係数保持を追加。暗側の基準比は検証でも上限内だが、基準より約9%増。")


def transients():
    fig,axes=canvas("音量変化の直後と移動の直後で、明側の波形誤差を比較",
        "未使用点・検証4系列   ｜   各点の誤差電力を合わせ、各320 msの目標電力で正規化してから系列平均。小さいほど良い。")
    for ax,key,title in zip(axes,("change_bz","move_bz"),("振幅半減後  0.96〜1.28 秒","移動後  1.92〜2.24 秒")):
        for j,(name,lab,color) in enumerate((("base","固定 λ 基準",blue),("memory","電力連動 λ",grey),
                                           ("both","併用案",teal),("rls","FxLMS＋RLS",rust))):
            val=float(valid[name][key])
            ax.bar(j,val,width=.58,color=color)
            ax.text(j,val+.025,f"{val:.3f}",ha="center",weight="bold")
        ax.set_ylim(0,1.12)
        ax.set_xticks(range(4),["固定 λ 基準","電力連動 λ","併用案","FxLMS＋RLS"],fontsize=11)
        ax.set(title=title,ylabel="明側 NMSE（無次元）")
        ax.axhline(.35,ls="--",lw=1.4,color=navy)
        ax.grid(axis="x",visible=False)
    render(fig,"transients","破線は連続判定のNMSE基準。判定は32 msごとにACも併せて行う。併用案で移動後に5ブロック連続達成したのは4系列中1系列。")


def trade():
    fig,axes=canvas("小さい声で出力上限を守ると、計算時間が基準の2倍を超えた",
         "追加実験・開発4系列   ｜   主条件の振幅をさらに全区間で半分にした。制御点の2話者平均。累積制限は基準の計算時間を含む。")
    modes=["base","both","budget"]
    dd={r["method"]:r for r in means if r["scenario"]=="quiet" and r["loc"]=="control"}
    for ax,key,title,thr in zip(axes,("worst_output","seconds"),("話者別の総出力比の最大値","平均制御時間の基準比"),(1.25,2.)):
        for j,(m,color) in enumerate(zip(modes,(blue,teal,rust))):
            v=float(dd[m][key])/(float(dd["base"][key]) if key=="seconds" else 1)
            ax.bar(j,v,width=.56,color=color)
            ax.text(j,v+.04,f"{v:.3f}",ha="center",weight="bold")
        ax.axhline(thr,color=navy,lw=1.5,ls="--")
        ax.set_xticks(range(3),["固定 λ 基準","併用案","併用＋累積制限"])
        ax.set(ylim=(0,1.29*thr),ylabel="基準比（倍）",title=title)
        ax.grid(axis="x",visible=False)
    render(fig,"budget","破線は許容上限。累積制限ではPESQが2.850から2.609に低下したが、基準の2.135は上回った。検証話者には未適用。")


paired()
comparison()
limits()
transients()
trade()
