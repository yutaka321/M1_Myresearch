"""Build seminar graphics, keeping all data indexed from zero."""
from pathlib import Path
import csv
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from probe import SEEDS, BLOCKS, table

src, check, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=False)
tr = np.load(src/"traces.npz")
blue, teal, orange, navy, grey = "#2254a5", "#06776f", "#cb512c", "#153047", "#506576"
font_manager.findfont("Noto Sans CJK JP", fallback_to_default=False)
plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":12,"text.color":navy,
    "axes.labelcolor":grey,"xtick.color":grey,"ytick.color":grey,"axes.edgecolor":"#bccbd4",
    "axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,
    "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":12,
    "axes.grid":True,"axes.axisbelow":True,"grid.alpha":.65,"grid.color":"#d9e4ea",
    "axes.unicode_minus":False, "lines.linewidth":2.3})


def canvas(title, sub, figsize=(13,6)):
    fig=plt.figure(figsize=figsize)
    fig.text(.045,.92,title,size=21,weight="bold")
    fig.text(.045,.855,sub,size=12,color=grey)
    return fig


def save(fig, name, caption):
    fig.text(.046,.028,caption,color=grey,size=11)
    fig.savefig(out/name,dpi=145,facecolor="white")
    plt.close(fig)


fig=canvas("先頭タップの曲率が大きいのは、いつか",
           "4 kHz  ・  128タップ  ・  直接音  ・  10台の平均  ｜  縦軸は正則化を含む損失の二階微分")
ax, bx=fig.subplots(1,2,gridspec_kw={"width_ratios":[1.22,1]})
fig.subplots_adjust(left=.095,bottom=.195,right=.965,top=.72,wspace=.29)
H=np.stack([tr[f"diag_{s}"] for s in SEEDS])
for a, lab, col in [(H[:,0],"起動直後",orange),(H[:,1:60],"履歴あり・移動前",blue),
                     (H[:,61:],"履歴あり・移動後",teal)]:
    ax.plot(a.reshape(-1,128).mean(0)*1e3,label=lab,color=col)
ax.set(title="全128タップの平均曲率",xlabel="タップ番号 k",ylabel="曲率 Hkk  ($×10^{-3}$)",xlim=(0,127),ylim=(0,1.5))
ax.set_xticks([0,32,64,96,127])
ax.axhline(.1,color=grey,ls=":",lw=1.3)
ax.legend(loc="lower left",bbox_to_anchor=(.01,.09),fontsize=10.5)
with (check/"paired.csv").open() as f:
    hist=list(csv.DictReader(f))
for pos,dy,col,label in [(0,.16,blue,"移動前"),(1,-.16,teal,"移動後")]:
    v=[int(r["tail_wins"]) for r in hist if int(r["position"])==pos]
    y=np.arange(4)[::-1]+dy
    bx.barh(y,v,height=.29,color=col,label=label)
    for u,n in zip(y,v):
        bx.text(n+1,u,str(n),va="center",fontsize=11,color=col)
bx.set_yticks([3,2,1,0],["履歴なし","連続入力","過去のみ2倍","現在のみ2倍"])
bx.set_xticks([0,16,32,48,64])
bx.set(xlim=(0,72),xlabel="末尾の曲率が先頭を上回った入力数 / 64",title="過去と現在の入力振幅を分けた追試")
bx.grid(axis="y",visible=False)
bx.legend(loc="upper right",ncols=2,fontsize=10.5)
save(fig,"curvature.png","左  4入力。移動境界のブロック60を除外。点線は係数罰則 λ=0.0001。　右  別の64入力。各入力で10台の平均を比較。")

fig=canvas("係数を1つずつ動かすと、損失は放物線を描く",
           "スピーカー S5  ・  seed 20261211  ・  ゲイン上限 2  ・  401点ずつ直接計算  ｜  点は更新前の係数")
axes=fig.subplots(1,3)
fig.subplots_adjust(left=.089,bottom=.205,right=.98,top=.735,wspace=.30)
for ax, idx in zip(axes,[0,2,4]):
    for j, (tap,col) in enumerate(zip([0,64,127],[blue,teal,orange])):
        x,y,_,_=tr["scans_20261211"][idx,1,j]
        ax.plot(x,1e6*y,color=col,label=f"k = {tap}")
        ax.scatter(x[200],1e6*y[200],s=44,color=col,edgecolors="white",zorder=5)
    ax.set(title=f"ブロック {BLOCKS[idx]}　"+{0:"起動",2:"移動直前",4:"終端"}[idx],xlabel="実際の係数値")
    if idx==0:
        ax.set_ylabel("損失 J  ($×10^{-6}$)")
    if idx == 0:
        ax.legend(fontsize=10,loc="upper right")
save(fig,"slices.png","他の係数・過去の放射音・伝達経路を固定。横軸は係数値。各パネルの縦軸範囲は異なる。")

fig=canvas("係数が制約に触れると、更新の経路が変わる",
           "seed 20261211  ・  ブロック 1  ・  4 kHz  ｜  t = 1 が実際の採用点。固定直線の延長は実行可能とは限らない。")
axes=fig.subplots(1,2)
fig.subplots_adjust(left=.095,bottom=.20,right=.97,top=.727,wspace=.21)
for ax,cap in zip(axes,[2,.25]):
    z=tr[f"paths_20261211_{cap:g}"][1]
    for i,col,ls,lab in [(1,blue,"-","勾配方向"),(2,teal,"--","採用変位の直線"),(3,orange,":","各幅で再射影")]:
        ax.plot(z[:,0],z[:,i]*1e6,color=col,ls=ls,label=lab,lw=2.7)
    ax.scatter([1],[z[40,3]*1e6],s=55,c=orange,zorder=5)
    ax.set(title=f"ゲイン上限 {cap:g}",xlabel="ステップ倍率 t")
    ax.legend(fontsize=10)
axes[0].set_ylabel("損失 J  ($×10^{-6}$)")
save(fig,"paths.png","この例の上限2では3曲線が重なる。上限0.25では、各幅で再射影する経路と固定した方向の二次曲線が異なる。")

fig=canvas("真円アレイとマイクの配置",
           "半径 2 m  ・  スピーカー 10台  ・  全点 z = 2 m  ｜  両ゾーンが 1.92 秒後に +y 方向へ 0.28 m 移動", (13,6.4))
with (src/"coordinates.csv").open() as f:
    coords=list(csv.DictReader(f))
axes=fig.subplots(1,3,gridspec_kw={"width_ratios":[1.1,1,1]})
fig.subplots_adjust(left=.064,right=.98,bottom=.18,top=.735,wspace=.27)
for i,ax in enumerate(axes):
    for r in coords:
        if int(r["position"])!=max(i-1,0):
            continue
        x,y=float(r["x_m"]),float(r["y_m"])
        kind=r["kind"]
        if kind=="speaker":
            if not i:
                ax.scatter(x,y,marker="s",s=70,color=navy)
                ax.annotate(r["id"],(x,y),xytext=(0,9),textcoords="offset points",ha="center",fontsize=9)
        else:
            color=blue if r["id"].startswith("B") else orange
            ax.scatter(x,y,s=56 if i else 9,marker="o" if kind=="control" else "x",color=color)
    ax.set_aspect("equal")
    ax.set(xlabel="x (m)",ylabel="y (m)",title=["平面図","移動前","移動後"][i])
    if i:
        ax.set(xlim=(4.28,5.72),ylim=(4.1,5.18))
        ax.set_xticks([4.4,4.8,5.2,5.6])
        for x,l,c in [(4.6,"BZ",blue),(5.4,"DZ",orange)]:
            ax.text(x,4.5+.28*(i-1),l,color=c,ha="center",va="center",weight="bold")
    else:
        ax.set(xlim=(2.45,7.55),ylim=(1.45,6.55))
save(fig,"array.png","青は明ゾーン、橙は暗ゾーン。各円は ● 制御点 8点、× 未使用点 8点。参照スピーカーは S5。室寸法 10 × 8 × 4 m。")

# Export exact examples plotted, and a small multi-source table for all selected taps.
rows=[]
for seed in SEEDS:
    for i,block in enumerate(BLOCKS):
        for s_idx,speaker in enumerate([0,5,9]):
            for j,tap in enumerate([0,64,127]):
                x,jr,z,ji=tr[f"scans_{seed}"][i,s_idx,j]
                rows.append(dict(seed=seed,block=block,speaker=speaker,tap=tap,
                                 w=x[200],J=jr[200],g=(jr[-1]-jr[0])/.4,
                                 curvature=tr[f"diag_{seed}"][block,speaker,tap]))
table(out/"sections.csv",rows)
with (out/"profiles.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(["tap","cold","before","move","after"])
    for t in range(128):
        w.writerow([t,*(float(np.mean(H[:,idx,:,t])) for idx in (0,slice(1,60),60,slice(61,None)))])
fig=canvas("異なるスピーカーでも、初期と移動時で曲率が変わる",
           "seed 20261211  ・  上限 2  ・  横軸は係数値  ・  縦軸は損失 J（百万倍）  ｜  青 k=0　  緑 k=64　  橙 k=127", (13,9.6))
axes=fig.subplots(3,3)
fig.subplots_adjust(left=.085,bottom=.11,right=.98,top=.77,wspace=.24,hspace=.51)
for s_idx, speaker in enumerate((0,5,9)):
    for ax,idx in zip(axes[s_idx],[0,3,4]):
        for j,col in enumerate([blue,teal,orange]):
            x,y,z,imag=tr["scans_20261211"][idx,s_idx,j]
            ax.plot(x,y*1e6,color=col)
            ax.scatter([x[200]],[y[200]*1e6],color=col,s=18)
        if not s_idx:
            ax.set_title(f"ブロック {BLOCKS[idx]}　"+{0:"起動",3:"移動時",4:"終端"}[idx])
        if not idx:
            ax.set_ylabel(f"S{speaker}   損失 J（百万倍）")
        if s_idx==2:
            ax.set_xlabel("実際の係数値")
save(fig,"speakers.png","他の係数を固定して更新前の値から上下0.2の範囲で401点を走査。縦軸の範囲はパネルごとに異なる。")

fig=canvas("実係数と虚数方向を分けて損失の形を確認",
           "S5  ・  seed 20261211  ・  ブロック0  ・  上限 2  ｜  実数FIRを複素空間へ拡張した診断。虚部の更新は行わない。")
axes=fig.subplots(1,3)
fig.subplots_adjust(left=.09,bottom=.20,right=.98,top=.72,wspace=.29)
for j,ax in enumerate(axes):
    x,y,z,imag=tr["scans_20261211"][0,1,j]
    ax.plot(x,y*1e6,color=blue,label="実部を変更")
    ax.plot(z,imag*1e6,color=orange,ls="--",label="虚部を変更")
    ax.set(title=f"タップ k = {[0,64,127][j]}",xlabel="変更した成分の値")
    if not j:
        ax.legend(fontsize=10)
        ax.set_ylabel("損失 J（百万倍）")
save(fig,"complex.png","実数の作用素と目標を使用。虚数方向の一次項はゼロ。末尾では起動時にデータ項が消え、2曲線は一致する。")

print("Rendered six figures. Exported",len(rows),"coordinate sections and 128 tap means.")
