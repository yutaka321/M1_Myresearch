"""Compare independent runs, validate the published counts and export compact evidence."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import shutil
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(work):
    for r1,r2 in [("regD1","regD2"),("regV1","regV2"),("regJ1","regJ2"),("regC3","regC4")]:
        a,b=(work/t/"data" for t in (r1,r2))
        assert {f.name for f in a.iterdir()}=={f.name for f in b.iterdir()}
        same=0
        for src in sorted(a.iterdir()):
            dst=b/src.name
            if src.name in ("timing.csv","joint_time.csv"):
                continue
            if src.name=="cases.csv":
                for x,y in zip(rows(src),rows(dst),strict=True):
                    x.pop("seconds")
                    y.pop("seconds")
                    assert x==y
            else:
                assert digest(src)==digest(dst),src
            same+=1
        print(r1,r2,"verified non-timing results",same)
    assert len(rows(work/"regV1/data/blocks.csv"))==8640
    assert len(rows(work/"regJ1/data/steps.csv"))==3840
    assert len(rows(work/"regD1/data/dual.csv"))==144
    primary=rows(work/"regC1/data/dark.csv")
    expected=[(118,229,.19974),(86,222,.20074),(4,77,.22733),(0,72,.23283)]
    for r,(ctrl,held,nmse) in zip(primary[:4],expected,strict=True):
        assert float(r["budget"])==5e-5 and float(r["cap"])==2
        assert (int(r["control"]),int(r["held"]))==(ctrl,held)
        assert round(float(r["bz_nmse"]),5)==nmse
    print("Published control / held counts and BZ NMSE reproduced.")


def export(work,output,labels):
    output.mkdir(exist_ok=False)
    folders={"regD1":"static","regV1":"scale","regJ1":"joint","regX1":"checks",
             "regC1":"dark-base","regC2":"dark-tight","regC3":"dark-fresh",labels[-1]:"figures"}
    for label,name in folders.items():
        dst=output/name
        dst.mkdir()
        for path in sorted((work/label/"data").iterdir()):
            if path.name.startswith(("control_","baseline_")):
                continue
            if path.name in ("blocks.csv","kkt.csv","steps.csv"):
                (dst/(path.name+".gz")).write_bytes(gzip.compress(path.read_bytes(),mtime=0))
            else:
                shutil.copyfile(path,dst/path.name)
    records=[]
    for label in labels:
        folder=work/label
        record=json.loads((folder/"run.json").read_text())
        item={k:record[k] for k in ("started_at_utc","git_head","git_status","python",
              "script_sha256","elapsed_seconds","status","exit_code","timeout_seconds")}
        item.update(trial=label,packages={k:v for k,v in record["packages"].items()
                                         if k.lower() in ("numpy","scipy","matplotlib")})
        item["command"]=["python3","research/stage1/run.py","--timeout","450","../"+label,*record["command"][2:]]
        for k in ("stdout","stderr"):
            item[k]=(folder/record[k]).read_text().replace(record["cwd"]+"/","")
        item["script_matches_current"]=digest(ROOT/record["command"][2])==record["script_sha256"]
        records.append(item)
    (output/"runs.json").write_text(json.dumps(records,indent=2,ensure_ascii=False)+"\n")
    files=list(HERE.glob("*.py"))+[ROOT/"research/stage1/run.py"]
    files+=[ROOT/"research/vss-fir"/(n+".py") for n in
            ("compare","dark_guard","dark_subspace","polar_ablation","polar_benchmark","calibration_benchmark")]
    files+=[p for p in output.rglob("*") if p.is_file()]
    (output/"SHA256SUMS").write_text("".join(f"{digest(f)}  {f.relative_to(ROOT)}\n" for f in sorted(files)))


if __name__=="__main__":
    work=Path(sys.argv[1])
    verify(work)
    if len(sys.argv)>2:
        export(work,HERE/"results",sys.argv[2:])
