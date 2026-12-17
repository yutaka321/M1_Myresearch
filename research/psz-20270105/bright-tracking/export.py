"""Export verified small files and sanitized run manifests, without overwriting results."""
import re
import difflib
import gzip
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
    v3=(HERE/"bright.py").read_text()
    v2=v3.replace("cap,dark,target=None):","cap,dark):").replace("direct,cap,dark,target)","direct,cap,dark)")
    v1=v2.replace(",raw_error=None,relative=None","")
    v1=v1[:v1.index("    raw=abs")]+"""    assert ident<1.e-8
    return dict(beta=beta,scale_loss=scale,residual=res,identity=ident)


"""+v1[v1.index("def spectrum"):]
    v1=v1[:v1.index("    for loc,(_,ref)")]+v1[v1.index("    return record,table,elapsed"):]
    v1=v1.replace('            assert vals["identity"]<1.e-8\n','')
    g2=(HERE/"guarded.py").read_text().splitlines(True)
    g2[1],g2[2]=g2[2],g2[1]
    g1="".join(g2)
    agg=(HERE/"report.py").read_text()
    fig=(HERE/"charts.py").read_text()
    versions={"btG":g1,"btT":agg.replace("and v for r,v in zip(after,ok))))","and v for r,v in zip(after,ok)))))"),
              "btP":fig.replace("暗側の平均二乗（1,000 万倍で表示）","暗側の平均二乗 × 10⁷")}
    for label,old,new,fn in [("btT",versions["btT"],agg,"report.py"),("btP",versions["btP"],fig,"charts.py"),("btD",v1,v3,"bright.py"),("btD2",v2,v3,"bright.py"),
                             ("btG",g1,(HERE/"guarded.py").read_text(),"guarded.py")]:
        diff=difflib.unified_diff(new.splitlines(True),old.splitlines(True),fn,fn,n=0)
        files[out/(label+"-initial.patch")]="".join(diff).encode()
    for name in labels:
        source=work/name
        rec=json.loads((source/"run.json").read_text())
        target=rec["command"][2]
        r={k:rec[k] for k in ("git_head","git_status","started_at_utc","script_sha256",
                              "python","elapsed_seconds","timeout_seconds","exit_code","status")}
        r["id"]=name
        r["command"]=["../speech-env/bin/python","research/stage1/run.py","--timeout",
                      "420","../"+name,*rec["command"][2:]]
        r["packages"]={p:rec["packages"][p] for p in
                       ("numpy","scipy","matplotlib","pesq","mir_eval","pystoi","decorator")}
        r["script_matches_final"]=sha(ROOT/target)==rec["script_sha256"]
        for key in ("stderr","stdout"):
            r[key]=(source/rec[key]).read_text().replace(rec["cwd"]+"/","")
        r["stderr"]=re.sub(r"/opt/[^\"]+/lib/python3.12/", "python3.12/", r["stderr"])
        keep=name not in ("btR","btG","btD","btT","btP")
        r["artifacts"]=[]
        r["bright_sha256"]=hashlib.sha256({"btD":v1,"btD2":v2}.get(name,v3).encode()).hexdigest()
        if name in versions:
            assert hashlib.sha256(versions[name].encode()).hexdigest()==rec["script_sha256"]
        else:
            assert r["script_matches_final"]
        assert rec["status"]==("failure" if name in ("btD","btG","btT") else "success")
        r["raw_hashes"]={f.name:sha(f) for f in sorted((source/"data").glob("*"))}
        if keep:
            for f in sorted((source/"data").iterdir()):
                assert f.suffix in {".png",".csv"}
                p=out/name/f.name
                data=f.read_bytes()
                if f.name=="blocks.csv":
                    p=p.with_suffix(".csv.gz")
                    data=gzip.compress(data,mtime=0)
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
           HERE.parent/"wall-tracking/engine.py",HERE.parent/"wall-tracking/online.py",
           HERE.parent/"gain-ridge/factorial.py",HERE.parent/"gain-ridge/summary.py"]
    source.extend(HERE.parent/"path-diversity"/n for n in ("speech.py","probes.py",
           "results/pdS/sources.csv","results/pdV/sources.csv","results/pdA2/sources.csv"))
    source.append(HERE.parent/"power-step/controller.py")
    source.extend(HERE.parent/"power-step/results"/n/"summary.csv" for n in ("cbN2","cbA","cbV","cbI"))
    old=HERE.parent/"speech-dynamics"
    source.extend(old/n for n in ("common.py","vss.py"))
    source.extend(old/"results"/n/"summary.csv" for n in ("sdB","sdD","sdE","sdV","sdEV",
                   "sdZ2a","sdZ2b","sdZ3a","sdZ3b"))
    source.extend(old/"results"/n/"sources.csv" for n in ("sdD","sdV"))
    source.extend(HERE.parent/"regularization"/n for n in ("dynamic.py","dual.py"))
    source.extend(ROOT/"research/vss-fir"/(n+".py") for n in ("compare","plant_mismatch",
        "polar_ablation","polar_benchmark","replicate_week","calibration_benchmark",
        "robust_calibration","reflection_sensitivity"))
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n"
                                   for p in sorted(source+list(files))))
    print("archived",len(records),"runs,",len(files),"result files")


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:])
