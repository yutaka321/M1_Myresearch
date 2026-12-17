"""Draw paired responses and diagnostics from the reported data."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from bright import read,save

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




means=data("btT2","means")
detail=data("btT2","detail")
tracks=data("btT2","tracking")
names={"base":"固定λ","double":"出力制限","source":"S5追加","rls":"FxLMS＋RLS",
       "early":"移動前のみ","late":"移動後のみ"}
colors={"base":grey,"double":blue,"source":rust,"rls":teal}
modes=["base","double","source"]


def rows(table,m,split="valid",sc="down",loc="held"):
    return [r for r in table if (r["method"],r["split"],r["scenario"],r["loc"])==(m,split,sc,loc)]


def metric(table,k,m,*args):
    r,=rows(table,m,*args)
    return float(r[k])


fig,axes=canvas("明側の再現誤差はどこから来るか","検証 2 話者・4 系列  /  未使用点  /  移動後 1.92 秒  /  各系列の正規化誤差を話者ごとに平均")
ax=axes[0]
ax.set_title("A    振幅のずれと残差に分解")
pos=np.arange(3)
a=np.array([metric(detail,"after_move_scale_loss",m) for m in modes])
b=np.array([metric(detail,"after_move_residual",m) for m in modes])
ax.bar(pos,a,.55,label="目標に対する倍率のずれ",color=blue)
ax.bar(pos,b,.55,bottom=a,label="直交残差",color="#60bca8")
for i,(u,v) in enumerate(zip(a,b)):
    ax.text(i,u/2,f"{u:.3f}",ha="center",color="white",va="center")
    ax.text(i,u+v+.017,f"{u+v:.3f}",ha="center",weight="bold")
ax.set_xticks(pos,[names[m] for m in modes])
ax.set_ylabel("明側 NMSE（無次元）")
ax.set_ylim(0,.82)
ax.legend(ncol=2,loc="upper center",fontsize=10.5)
ax=axes[1]
ax.set_title("B    移動後の高域の不足量")
for i,m in enumerate(modes):
    val=metric(detail,"after_move_high_gain",m)
    ax.bar(i,val,width=.55,color=colors[m])
    ax.text(i,val-1.1,f"{val:.1f}",ha="center",va="top",weight="bold")
ax.set_ylim(-45,0)
ax.set_xticks(pos,[names[m] for m in modes])
ax.set_ylabel("2〜4 kHz の再生電力 / 目標電力（dB）")
render(fig,"error","8 kHz の数字音声、真値直接音。左は各区間で目標方向に射影。右は 32 ms のハン窓を重ねずに使用。再生音の事後補正なし。")

fig,axes=canvas("明側の音質と暗側への漏れを同時に読む","同じ 4 系列・未使用点  /  8 kHz、全 3.84 秒  /  12 時案は「出力制限」、18 時案は「S5追加」")
for ax,(key,title,unit,mult) in zip(axes,[("pesq_nb","A    明側の知覚品質と音の分離","PESQ NB",1),
                                         ("sdr","B    明側の波形と暗側の電力","SDR（dB）",1e7)]):
    ax.set_title(title)
    for m in modes+["rls"]:
        u=metric(means,key,m)
        v=metric(means,"all_ac" if mult==1 else "all_dz",m)*mult
        ax.scatter(u,v,c=colors[m],s=105,zorder=4)
        off={"rls":(-105,8),"source":(-36,-26),"base":(5,10),"double":(8,5)}[m] if mult==1 else {
            "rls":(8,-5),"source":(-28,16),"base":(-60,14),"double":(-70,-20)}[m]
        ax.annotate(names[m],(u,v),xytext=off,textcoords="offset points",color=colors[m],weight="bold",fontsize=11)
    ax.set_ylabel("AC（dB）" if mult==1 else "暗側の平均二乗（1,000 万倍で表示）")
    ax.set_xlabel(unit)
    ax.set_ylim((-1,9.5) if mult==1 else (.70,3.85))
    ax.set_xlim((1.86,3.78) if mult==1 else (.5,8.55))
render(fig,"quality","左は右上、右は右下ほど良い。FxLMS＋RLS は Zhao & Burnett（2022）に基づく移植。真値を使う VSS とは経路情報・処理単位が異なる。")

fig,axes=canvas("移動後に二つの条件を同時に満たせたか","検証 4 系列  /  未使用点  /  移動後 240 ブロックのうち目標電力が十分な 216 件を対象")
ax=axes[0]
ax.set_title("A    条件を満たしたブロック数")
for i,m in enumerate(modes[1:]):
    vals=[sum(int(t[k]) for t in rows(tracks,m)) for k in ("ac","bz","joint")]
    x=pos+(i-.5)*.36
    bars=ax.bar(x,vals,.34,color=colors[m],label=names[m])
    ax.bar_label(bars,padding=3)
ax.set_xticks(pos,["AC ≧ 8 dB","NMSE ≦ 0.35","両方"])
ax.set_ylabel("該当数 / 216")
ax.set_ylim(0,145)
ax.legend()
ax=axes[1]
ax.set_title("B    同時達成が続いた最長の長さ")
for i,m in enumerate(modes[1:]):
    rr=rows(tracks,m)
    vals=[int(r["run_joint"]) for r in rr]
    bars=ax.bar(np.arange(4)+(i-.5)*.36,vals,.34,color=colors[m],label=names[m])
    ax.bar_label(bars,padding=2)
ax.axhline(5,c=grey,ls="--",lw=1.5)
ax.text(3.4,5.18,"達成基準",ha="right",color=grey)
ax.set_xticks(range(4),[r["person"]+" / "+str(int(r["part"])+10) for r in rr])
ax.set_xlabel("話者番号 / 開始録音番号")
ax.set_ylabel("連続ブロック数（1 件 32 ms）")
ax.set_ylim(0,6)
ax.legend(loc="upper left",ncol=2,fontsize=10.5,borderaxespad=0)
render(fig,"tracking","有音判定は目標電力が系列全体の 0.0001 倍超。5 ブロック連続は 160 ms に相当。無音区間を飛び越えて連続とは数えない。")

fig,axes=canvas("移動前に補正を使うと後半はどう変わるか","開発 2 話者・4 系列  /  制御点  /  移動時刻を既知とした原因調査  /  通常も小音量も 0.96 秒時点で振幅半減")
groups=["double","early","late","source"]
ax=axes[0]
ax.set_title("A    移動後の出力制限（小音量）")
vals=[sum(int(t["cap_after"]) for t in rows(tracks,m,"dev","quiet","control")) for m in groups]
ax.bar_label(ax.bar(range(4),vals,.6,color=[blue,grey,teal,rust]),padding=3)
ax.set_ylabel("制限の回数 / 240 ブロック")
ax.set_ylim(0,128)
ax=axes[1]
ax.set_title("B    移動後の明側誤差")
for i,sc in enumerate(["down","quiet"]):
    vals=[metric(detail,"after_move_bz",m,"dev",sc,"control") for m in groups]
    bars=ax.bar(np.arange(4)+(i-.5)*.405,vals,.39,color=[blue,rust][i],label=["通常","小音量"][i])
    ax.bar_label(bars,fmt="%.3f",padding=2,fontsize=9)
ax.legend(ncol=2,loc="upper right",fontsize=10)
ax.set_ylim(0,.73)
ax.set_ylabel("明側 NMSE（無次元）")
for ax in axes:
    ax.set_xticks(range(4),["追加なし","移動前のみ","移動後のみ","全期間"])
    ax.set_xlabel("S5 補正を有効にする期間")
render(fig,"onset","共通の出力上限は固定 λ の累積電力の 1.25 倍。小音量は全体の振幅をさらに半減。補正を入れると残量・過去の出力・係数が同時に変わる。")
