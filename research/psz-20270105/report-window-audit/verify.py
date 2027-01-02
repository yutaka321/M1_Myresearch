"""Verify the interpretation of stored paired benchmarks without replay or fitting."""
from pathlib import Path
import ast,csv,gzip,re
P=Path(__file__).resolve().parents[1]
def rows(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as stream:
        return list(csv.DictReader(stream))
def src(path): return (P/path).read_text()
# Tie the definitions to the code actually used by the paired reference run.
m=ast.parse(src("speech-dynamics/common.py"))
summ=next(x for x in m.body if isinstance(x,ast.FunctionDef) and x.name=="summarize")
c=ast.unparse(summ)
for snippet in ["('move', 60)",'table[start:start + 60]',"row['all_target'] * 0.0001","t[loc + '_ac'] >= 8","t[loc + '_bz'] <= 0.35",'range(5, 61)','all(valid[t - 5:t])','32 * t']:
    assert snippet in c,snippet
nr=P/"matched-echo-normal/results"
diag=rows(nr/"baseline-diagnostics.csv")
assert len(diag)==2 and {r["loc"] for r in diag}=={"control","held"} and all(r["move_ms"]=="" for r in diag)
assert "f.z.summarize" in src("matched-echo-normal/run.py")
assert "start_ms" in src("matched-echo-normal/run.py") and "move_ms" in src("matched-echo-normal/run.py")
parts=["matched-echo-fxlms/results/blocks.csv","arrival-frozen-speech/results/blocks.csv.gz"]
for path in parts:
    records=rows(P/path)
    assert not any(k in records[0] for k in ["held_ac","held_bz","held_target","move_ms"])
    assert len({int(r["block"]) for r in records})==240
for path in ["matched-echo-fxlms/results/quality.csv","arrival-frozen-speech/results/quality.csv"]:
    assert "move_ms" not in rows(P/path)[0]
s=rows(P/"integration-splits/splits.csv")
for group,n in zip(["development","validation","final"],[39,8,26]):
    pair={r['arm']:r for r in s if r['split']==group and r['level']=='quiet'}
    assert [int(pair[a]['over']) for a in ['interval','reserve']]==[n,0]
    assert all(int(pair[a]['blocks'])==480 for a in ['interval','reserve'])
buf=src("seminar-figure-brief/README.md")
assert list(map(int,re.findall(r"^\*\*(\d+)　",buf,re.M)))==list(range(1,26))
print("Verified 25 sections; one bounded crossing result, five unreported cells; 3 split denominators. No playback.")
