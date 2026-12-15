"""Verify independent runs and export compact, publishable evidence."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
DIR = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def verify(work):
    a, replica, c, repeat = (work/tag/"data" for tag in ("a2","a3","c1","c2"))
    assert all(sha(f)==sha(replica/f.name) for f in a.iterdir())
    assert sha(c/"per_block.csv")==sha(repeat/"per_block.csv")
    for f in [c/"projected.csv",repeat/"projected.csv"]:
        rows=read(f)
        for r in rows:
            del r["seconds"]
        if f.parent==c:
            reference=rows
        else:
            assert rows==reference
    blocks=read(a/"blocks.csv")
    assert len(blocks)==960 and all(float(r["sufficient_gap"])<=1e-14 for r in blocks)
    diag=[r for r in read(a/"summary.csv") if r["period"]=="history"]
    print("history tail wins / total",sum(int(r["tail_larger"]) for r in diag),sum(int(r["n"]) for r in diag))
    print("identical probe files",len(list(a.iterdir())),"including raw scans")
    print("identical extension blocks",len(read(c/"per_block.csv")),"and summaries except timing")
    for cap in (.25,2.):
        by_cap=[r for r in reference if float(r["cap"])==cap]
        pairs=list(zip(by_cap[::2],by_cap[1::2],strict=True))
        assert all(x["seed"]==y["seed"] and x["method"]=="theoretical" and y["method"]=="extended"
                   for x,y in pairs)
        print("cap",cap,"accepted 1.5x / 2x",*[sum(int(y[k]) for x,y in pairs) for k in ("steps15","steps20")])
        for k,sign in (("holdout_bz_nmse",-1),("holdout_ac_db",1),("holdout_dz_power",-1)):
            x,y=([float(pair[i][k]) for pair in pairs] for i in (0,1))
            print(k,sum(x)/len(x),sum(y)/len(y),"improved",sum(sign*(b-a)>0 for a,b in zip(x,y)))
    assert all(sha(f)==sha(work/"plot3/data"/f.name) for f in (work/"plot2/data").iterdir())
    print("verified plots and sections")


def export(work):
    out=DIR/"results"
    out.mkdir(exist_ok=False)
    for tag in ("a2","b1","c1","plot3"):
        for src in (work/tag/"data").iterdir():
            if src.suffix==".npz":
                continue
            if src.name in ("blocks.csv","per_block.csv"):
                (out/(src.name+".gz")).write_bytes(gzip.compress(src.read_bytes(),mtime=0))
            elif src.name=="checks.csv":
                rows=read(src)
                for row in rows:
                    if float(row["cap"])!=2:
                        for k in ("scan","imag","fd_2","fd_4","fd_6"):
                            row[k]=""
                with (out/src.name).open("w") as f:
                    writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
            else:
                shutil.copyfile(src,out/src.name)
    logs=[]
    for tag in ("a1","a2","a3","b1","c1","c2","plot1","plot2","plot3"):
        run=work/tag
        r=json.loads((run/"run.json").read_text())
        record={k:r[k] for k in ("started_at_utc","git_head","git_status","python","script_sha256",
                                 "elapsed_seconds","status","exit_code","timeout_seconds")}
        record["run"]=tag
        record["packages"]={k:v for k,v in r["packages"].items() if k.lower() in ("numpy","scipy","matplotlib")}
        record["command"]=["python3","research/stage1/run.py","--timeout",str(r["timeout_seconds"]),
                           "../"+tag,*r["command"][2:]]
        for k in ("stdout","stderr"):
            msg=(run/r[k]).read_text().replace(r["cwd"]+"/","")
            record[k]=re.sub(r'File "/[^"]*/ast.py"', 'File "<stdlib>/ast.py"',msg)
        assert r["exit_code"]==(1 if tag=="a1" else 0)
        if tag not in ("a1","plot1","plot2"):
            assert sha(ROOT/r["command"][2])==r["script_sha256"]
        logs.append(record)
    (out/"runs.json").write_text(json.dumps(logs,indent=2,ensure_ascii=False)+"\n")
    paths=list(DIR.glob("*.py"))+[ROOT/"research/vss-fir/compare.py",ROOT/"research/stage1/run.py",
                                    ROOT/"1123_スピーカー真円形.py"]+list(out.iterdir())
    (out/"SHA256SUMS").write_text("".join(f"{sha(f)}  {f.relative_to(ROOT)}\n" for f in sorted(paths)))


if __name__=="__main__":
    work=Path(sys.argv[1])
    verify(work)
    if "--export" in sys.argv:
        export(work)
