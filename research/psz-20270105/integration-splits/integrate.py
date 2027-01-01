"""Static integration of archived trajectories; standard library only, no audio or fitting."""
import csv,gzip,io
from pathlib import Path
from statistics import mean
from math import isclose
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
def rows(p):
    with (gzip.open(p,"rt") if str(p).endswith(".gz") else open(p)) as f: return list(csv.DictReader(f))
def emit(name,records):
    with open(OUT/name,"w",newline="") as f:
        w=csv.DictWriter(f,records[0].keys(),lineterminator="\n");w.writeheader();w.writerows(records)
splits=[("development","arrival-frozen-speech",[0,1]),("validation","arrival-validation-speakers",[2,3]),("final","arrival-final-speakers",[4,5])]
records=[]; differences=[]; allperson=[]
for split,folder,persons in splits:
    base=ROOT/folder/"results"; summary=rows(base/"summary.csv"); quality=rows(base/"quality.csv"); blocks=rows(base/"blocks.csv.gz")
    for level in ["down","quiet"]:
        arms={}
        for arm in ["direct","interval","reserve"]:
            q={int(r["person"]):r for r in quality if (r["level"],r["loc"],r["arm"])==(level,"held",arm)}
            assert set(q)==set(persons)
            arms[arm]=q
            b=[r for r in blocks if (r["level"],r["arm"])==(level,arm)]
            assert {(int(r["person"]),int(r["block"])) for r in b}=={(p,j) for p in persons for j in range(240)} and len(b)==480
            s=next(r for r in summary if (r["level"],r["arm"])==(level,arm))
            over=sum(float(r["remaining"]) < -1e-13 for r in b)
            assert over==int(s["over"])
            d=dict(split=split,level=level,arm=arm,speakers=2,blocks=len(b),over=over)
            for m in ["pesq_nb","sdr","si","all_ac","all_dz","peak","output"]:
                av=mean(float(v[m]) for v in q.values())
                if m in s: assert isclose(av,float(s[m]),rel_tol=1e-10,abs_tol=1e-12)
                d[m]=format(av,".10g")
            records.append(d)
        for p in persons:
            assert len({a[p]["source_sha256"] for a in arms.values()})==len({a[p]["target_sha256"] for a in arms.values()})==1
            delta=lambda m:float(arms["reserve"][p][m])-float(arms["interval"][p][m])
            differences.append(dict(split=split,level=level,person=p,pesq_delta=f'{delta("pesq_nb"):.8f}',sdr_delta_db=f'{delta("sdr"):.8f}'))
emit("splits.csv",records);emit("individual.csv",differences)
rates=[]
for folder in ["rate-grid-parity","rate-repeat"]:
    data=rows(ROOT/folder/"short.csv")
    for hz in ["8000","16000"]:
        d,r=[next(x for x in data if x["fs"]==hz and x["arm"]==arm) for arm in ["direct","reserve"]]
        assert d["source_sha256"]==r["source_sha256"] and d["held_target_sha256"]==r["held_target_sha256"] and d["blocks"]==r["blocks"]=="153"
        rates.append(dict(source=folder,hz=hz,mode=d["mode"],seconds=d["seconds"],blocks=153,over_direct=d["over"],over_reserve=r["over"],pesq_delta=f'{float(r["held_pesq"])-float(d["held_pesq"]):.6f}',sdr_delta_db=f'{float(r["held_sdr"])-float(d["held_sdr"]):.6f}'))
emit("short-rates.csv",rates)
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="285" viewBox="0 0 780 285"><rect width="780" height="285" fill="#fff"/><g font-family="sans-serif" fill="#182635"><text x="20" y="28" font-size="19">Quiet speech: cumulative leakage overrun blocks per 480</text><text x="20" y="51" font-size="13">8 kHz • 7.68 s per person • two people per split • single simulated echo (-0.125, 1 ms)</text>']
for i,(sp,_,_) in enumerate(splits):
    y=86+63*i;svg.append(f'<text x="20" y="{y+18}">{sp}</text>')
    for j,(arm,color) in enumerate([("direct","#8e949c"),("interval","#c66a20"),("reserve","#237968")]):
        value=next(x["over"] for x in records if (x["split"],x["level"],x["arm"])==(sp,"quiet",arm))
        svg.append(f'<rect x="125" y="{y+15*j-9}" width="{value}" height="10" fill="{color}"/><text x="{130+value}" y="{y+15*j}" font-size="12">{value}</text>')
svg.append('<text x="20" y="268" font-size="13">Within each split, top to bottom: direct, current-block interval, arrival reserve. Zero is an observed count.</text></g></svg>')
(OUT/"quiet-overruns.svg").write_text("\n".join(svg)+"\n")
print("PASS: 18 arms/levels/splits; 8640 archived block rows; 12 within-person contrasts; 4 within-rate comparisons")
