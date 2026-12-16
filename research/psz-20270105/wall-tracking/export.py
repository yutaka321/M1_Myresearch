"""Export verified small files and sanitized run manifests, without overwriting results."""
import re
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(work,labels):
    out=HERE/"results"
    assert not out.exists()
    records=[]
    files={}
    for name in labels:
        source=work/name
        rec=json.loads((source/"run.json").read_text())
        target=rec["command"][2]
        r={k:rec[k] for k in ("git_head","git_status","started_at_utc","script_sha256",
                              "python","elapsed_seconds","timeout_seconds","exit_code","status")}
        r["id"]=name
        r["command"]=["python3","research/stage1/run.py","--timeout","420","../"+name,*rec["command"][2:]]
        r["packages"]={p:rec["packages"][p] for p in ("numpy","scipy","matplotlib")}
        r["script_matches_final"]=sha(ROOT/target)==rec["script_sha256"]
        for key in ("stderr","stdout"):
            r[key]=(source/rec[key]).read_text().replace(rec["cwd"]+"/","")
        r["stderr"]=re.sub(r"/opt/[^\"]+/lib/python3.12/", "python3.12/", r["stderr"])
        keep=rec["status"]=="success" and name not in ("twR","twXR","twP")
        r["artifacts"]=[]
        if name=="twP":
            r["difference"]="The final plot caption clarifies the observed counts. Rerendered as twP2."
        else:
            assert r["script_matches_final"]
        r["raw_hashes"]={f.name:sha(f) for f in sorted((source/"data").iterdir())}
        if keep:
            for f in sorted((source/"data").iterdir()):
                if f.name.startswith("seed_"):
                    continue
                assert f.suffix in {".png",".csv"}
                p=out/name/f.name
                data=f.read_bytes()
                r["artifacts"].append(str(p.relative_to(HERE)))
                files[p]=data
        records.append(r)
    manifest=json.dumps(records,indent=2,ensure_ascii=False)+"\n"
    assert not any(t in manifest for t in ("/home/","/opt/","/workspace/","notion.","/tmp/","@users"))
    files[out/"runs.json"]=manifest.encode()
    for f,data in files.items():
        f.parent.mkdir(exist_ok=True,parents=True)
        f.write_bytes(data)
    source=list(HERE.glob("*.py"))+[HERE/"README.md",ROOT/"research/stage1/run.py",
           HERE.parent/"curvature/results/coordinates.csv",
           HERE.parent/"gain-ridge/results/obF2/blocks.csv.gz",
           HERE.parent/"gain-ridge/factorial.py",HERE.parent/"gain-ridge/summary.py"]
    source.extend(HERE.parent/"regularization"/n for n in ("dynamic.py","dual.py"))
    source.extend(ROOT/"research/vss-fir"/(n+".py") for n in ("compare","plant_mismatch",
        "polar_ablation","polar_benchmark","replicate_week","calibration_benchmark",
        "robust_calibration","reflection_sensitivity"))
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n"
                                   for p in sorted(source+list(files))))
    print("archived",len(records),"runs,",len(files),"result files")


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:])
