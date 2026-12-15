"""Render four data-driven charts from verified CSV records."""
from pathlib import Path
import csv
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

out,root=map(Path,sys.argv[1:])
out.mkdir(exist_ok=False)
navy,blue,teal,amber,grey="#173046","#2156a5","#00756b","#c64b25","#496478"
font_manager.findfont("Noto Sans CJK JP",fallback_to_default=False)
plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":12,"text.color":navy,
    "axes.labelcolor":grey,"xtick.color":grey,"ytick.color":grey,"axes.edgecolor":"#b3c5d1",
    "axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,
    "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":14,
    "axes.grid":True,"axes.axisbelow":True,"grid.alpha":.62,"grid.color":"#d9e4ea",
    "axes.unicode_minus":False,"lines.linewidth":2.3})


def records(tag, name):
    with (root/tag/"data"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def canvas(title,sub,n=2):
    fig,axes=plt.subplots(1,n,figsize=(13,6.25))
    fig.subplots_adjust(left=.083,right=.969,bottom=.20,top=.714,wspace=.30)
    fig.text(.042,.905,title,weight="bold",fontsize=21)
    fig.text(.043,.83,sub,color=grey,fontsize=12.5)
    return fig,axes


def render(fig,name,caption):
    fig.text(.044,.032,caption,color=grey,fontsize=11)
    fig.savefig(out/f"{name}.png",dpi=140)
    plt.close(fig)


D=records("regD1","dual")
def L(B,a,key):
    return np.array([float(r[key]) for r in D if float(r["amp"])==a and float(r["budget"])==B])


fig,(left,right)=canvas("係数の二乗和に上限を決めると、必要な λ が決まる",
    "4 kHz  ・  4入力 × 4時点  ・  放射済みの音を固定した静的問題  ｜  各点は1入力・1時点。横線は中央値。")
for j,B in enumerate((.05,.1,.2)):
    vals=np.sort(L(B,1.,"lam"))*1e4
    left.scatter(j+np.linspace(-.14,.14,len(vals)),vals,s=37,color=blue,alpha=.72)
    left.hlines(np.median(vals),j-.27,j+.27,color=navy,lw=2.5)
left.axhline(1,color=amber,ls="--",lw=1.8,label="現行の固定値")
left.set(title="予算を緩めるほど λ は小さくなる",ylabel=r"双対変数 λ  ($\times10^{-4}$)",xlabel="二乗和の上限 B（振幅1）",ylim=(0,16))
left.set_xticks([0,1,2],["0.05","0.10","0.20"])
left.legend(loc="upper right")
amps=(.25,1.,4.)
right.plot(range(3),[np.median(L(.1,a,"fixed_norm2")) for a in amps],"o-",color=amber,label="λ 固定")
right.plot(range(3),[np.median(L(.1,a,"norm2")) for a in amps],"s-",color=teal,label="予算 B = 0.10")
right.set_xticks(range(3),["0.25","1","4"])
right.set(title="同じ予算を保つには λ を振幅の二乗に比例",xlabel="入力と目標の振幅倍率",ylabel="係数の二乗和（中央値）",ylim=(0,1.05))
right.legend()
render(fig,"dual","ブロック 0・59・60・119。ゲイン球を外した診断。予算は検証用であり、音質から決めた最適値ではない。")

V=records("regV1","dynamic")
def metric(data,mode,a,cap,key,phase="tail"):
    v=[float(r[key]) for r in data if float(r["amp"])==a and r["policy"]==mode and float(r["cap"])==cap and r["phase"]==phase]
    assert len(v)==4
    return np.mean(v)


fig,axes=canvas("振幅に応じて λ を変えると、再現誤差の変動を抑えられる",
    "ゲイン上限 2  ・  未使用点  ・  末尾10ブロックを入力ごとに平均後、4入力で平均  ｜  4 kHz 帯域雑音")
for ax,(key,title,ylabel,factor) in zip(axes,[("holdout_bz_nmse","明ゾーンの再現誤差","BZ NMSE（小さいほど良い）",1),
                                           ("holdout_dz_normalized","暗ゾーンへの漏洩",r"DZ 平均二乗 / 振幅倍率²  ($\times10^{-5}$)",1e5)]):
    for mode,style,col,label in [("fixed","o-",amber,"固定 λ"),("trace","s-",teal,"平均曲率に比例"),("known","x--",blue,"既知振幅²に比例")]:
        v=[metric(V,mode,a,2.,key)*factor for a in amps]
        ax.plot(range(3),v,style,color=col,label=label,ms=8)
    ax.set_xticks(range(3),["0.25","1","4"])
    ax.set(title=title,ylabel=ylabel,xlabel="入力と目標の振幅倍率")
    ax.set_ylim((.1,.55) if factor==1 else (2,8.3))
    ax.legend(loc="upper right" if factor==1 else "lower right",fontsize=10)
render(fig,"scale","平均曲率は正則化を除いた平均対角成分。振幅1では誤差がわずかに増え、漏洩が減る。2つの補正法はほぼ重なる。")

J=records("regJ1","joint")
fig,axes=canvas("係数予算の効果はゲイン上限によって変わる",
    "別の4入力  ・  振幅1  ・  未使用点  ・  末尾10ブロック平均  ｜  矢印の方向ほど改善。軸の範囲は左右で異なる。")
for ax,cap in zip(axes,(2.,.25)):
    for mode,col,label,mark in [("fixed",navy,"固定 λ","o"),("unregularized",amber,"ゲイン制約のみ","s"),
                                 ("ball10",teal,"B = 0.10","^"),("ball20",blue,"B = 0.20","D")]:
        x=metric(J,mode,1,cap,"holdout_bz_nmse")
        y=metric(J,mode,1,cap,"holdout_dz_normalized")*1e5
        ax.scatter(x,y,s=105,color=col,marker=mark,zorder=3)
        if cap==.25 and mode=="unregularized":
            continue
        if cap==.25 and mode=="ball20":
            label="B = 0.20 とゲイン制約のみが一致"
        offs=(9,-20) if cap==.25 and mode=="ball20" else (8,7)
        if cap==.25 and mode=="fixed":
            offs=(-52,10)
        ax.annotate(label,(x,y),xytext=offs,textcoords="offset points",fontsize=10.5,color=col)
    ax.set(title=f"ゲイン上限 {cap:g}",xlabel="←  BZ NMSE",ylabel=r"DZ 平均二乗  ($\times10^{-5}$)  ↓")
    if cap==2.:
        ax.set_xlim(.138,.36)
        ax.set_ylim(3.4,7.9)
    else:
        ax.set_xlim(.3729,.3758)
        ax.set_ylim(2.875,2.893)
        ax.set_xticks([.373,.374,.375])
render(fig,"joint","上限 0.25・B = 0.20 では二乗和の制約が一度も作動しない。上限 2・B = 0.10 では漏洩が減る一方、再現誤差は増える。")

fig,axes=canvas("暗ゾーンの上限超過を、制御点と未使用点で分ける",
    "ゲイン上限 2  ・  暗側予算 $5 × 10^{-5}$  ・  各3入力 × 120ブロック  ｜  棒は予算を超えたブロック数。")
for ax,grp,title in zip(axes,["regC1","regC3"],["既報の3入力","独立した3入力"]):
    rows=[r for r in records(grp,"dark") if float(r["budget"])==5e-5]
    for delta,col,key,lab in [(-.18,blue,"control","制御点"),(.18,amber,"held","未使用点")]:
        bs=ax.bar(np.arange(4)+delta,[int(r[key]) for r in rows],width=.34,color=col,label=lab)
        ax.bar_label(bs,padding=4,fontsize=11)
    ax.set_xticks(range(4),["補正なし","元の線分","補正2回","補正8回"])
    ax.set(title=title,ylabel="超過数 / 360",ylim=(0,330))
    ax.legend(loc="upper right",fontsize=10.5)
    ax.grid(axis="x",visible=False)
render(fig,"dark","補正は損失非増加の範囲で17方向を探索。未使用点は学習に使わず、各ゾーン8点の平均パワーで判定。")
print("Rendered dual, scale, joint and dark panels")
