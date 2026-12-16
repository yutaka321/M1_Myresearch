"""Check repeats, count true loss increases, and compare lagged corrections."""
from pathlib import Path
import sys
from statistics import mean,stdev
from summary import bucket,read,save

out,work=map(Path,sys.argv[1:])
out.mkdir()
for name in ("by_input.csv","blocks.csv"):
    original=read(work/"obF2/data"/name)
    repeated=read(work/"obR/data"/name)
    assert repeated==[r for r in original if r["seed"]=="261681"]
print("independent repeat verified")
paired=[]
for tag in ("obA2","obF2"):
    source=work/tag/"data"
    blocks=read(source/"blocks.csv")
    assert len(blocks)==7680 and max(float(r["stream"]) for r in blocks)<1e-12
    assert not any(float(r["model_after"])>float(r["model_before"])+1e-13 for r in blocks)
    obs=read(source/"by_input.csv")
    for (cap,mode),rr in bucket(blocks,("cap","mode")).items():
        if mode=="fit":
            assert max(abs(float(r["estimate"])-.8) for r in rr if int(r["block"])>0)<1e-10
        if mode=="fit20":
            last=[float(r["estimate"]) for r in rr if r["block"]=="119"]
            print(tag,cap,mode,"last",min(last),max(last))
        count=sum(float(r["true_after"])>float(r["true_before"])+1e-13 for r in rr)
        if tag=="obA2" and mode in ("matched","direct_only","residual_corrected"):
            assert count==({"2.0":4,"0.25":1}[cap] if mode=="direct_only" else 0)
    for (cap,loc),rows in bucket(obs,("cap","loc")).items():
        index={(r["seed"],r["mode"]):r for r in rows}
        seeds=sorted({r["seed"] for r in rows})
        for a,b in [("lag","residual_corrected"),("fit","lag"),("fit20","fit"),
                    ("fit20","lag"),("current20","residual_corrected"),("current0","residual_corrected")]:
            for key in ("rises","move_bz","tail_ac","tail_bz","tail_dz","peak","move_joint_n"):
                diff=[float(index[s,a][key])-float(index[s,b][key]) for s in seeds]
                paired.append(dict(group=tag,cap=cap,loc=loc,a=a,b=b,variable=key,
                    count=len(diff),mean_diff=mean(diff),sd=stdev(diff),
                    negative=sum(d<0 for d in diff),positive=sum(d>0 for d in diff)))
        if loc=="held":
            for mode in ("lag","fit","fit20"):
                print(tag,cap,mode,*(sum(float(index[s,mode][k]) for s in seeds)/4 for k in
                     ("rises","tail_bz","tail_dz")))
save(out/"paired.csv",paired)
