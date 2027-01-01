"""Read-only provenance checks for the seminar method note. Python standard library."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent

def rows(path):
    with (root / path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))

body = (here / "README.md").read_text(encoding="utf-8")
mapped = (here / "report-map.md").read_text(encoding="utf-8")
assert [int(n) for n in re.findall(r"^\|(\d+) ", mapped, re.M)] == list(range(1,26))
body += "\n" + mapped
links = re.findall(r"\]\(([^)]+)\)", body)
for loc in links:
    if "://" not in loc:
        assert (here / loc).exists(), loc
raw = (root.parent / "vss-fir/subspace-comparison.md").read_bytes()
assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == "d708aa57a65e980d625e878875c45ad96f4d21b1"
curves = rows("curvature/results/summary.csv")
for name, field, target, cases in [("cold", "head_larger", 40, 40), ("history", "tail_larger", 2436, 4760)]:
    subset = [r for r in curves if r["period"] == name]
    assert (sum(int(r[field]) for r in subset), sum(int(r["n"]) for r in subset)) == (target, cases)
geo = rows("curvature/results/coordinates.csv")
for pos in ["0", "1"]:
    at = [r for r in geo if r["position"] == pos]
    assert [sum(r["kind"] == k for r in at) for k in ("speaker", "control", "held")] == [10, 16, 16]
    assert all(float(r["z_m"]) == 2 for r in at)
    for zone, x in [("B",4.6),("D",5.4)]:
        for kind in ("control","held"):
            ring = [r for r in at if r["kind"] == kind and r["id"].startswith(zone)]
            assert len(ring) == 8
            assert all(abs(math.hypot(float(r["x_m"])-x, float(r["y_m"])-4.5-int(pos)*.28)-.2)<1e-10 for r in ring)
static = rows("regularization/results/static/dual.csv")
assert len(static) == 144
assert max(abs(float(r[k])) for r in static for k in ("stationarity","relative_budget","relative_scaling")) < 1e-7
dark = rows("regularization/results/dark-base/dark.csv")
for method, control, held in [("theoretical",118,229),("repair2",4,77),("repair8",0,72)]:
    r, = [r for r in dark if r["method"] == method and float(r["cap"])==2 and float(r["budget"])==5e-5]
    assert (int(r["control"]),int(r["held"])) == (control,held)
pairs = rows("matched-echo-normal/results/level-comparison.csv")
expected = {("quiet","fxrls"):(3.655,-1.363,-16.744,0,-.00013,6.57e-8,.102,240),
            ("quiet","reserve"):(2.426,6.715,1.928,0,7.628,2.19e-8,.337,0),
            ("normal","fxrls"):(3.642,-1.348,-16.703,0,-.000012,2.62e-7,.120,240),
            ("normal","reserve"):(3.542,9.371,3.885,0,7.608,1.21e-7,.394,0)}
assert len(pairs) == 4
for r in pairs:
    p,s,si,_,ac,dz,g,count = expected[r["level"],r["method"]]
    for k,v in [("pesq_nb",p),("sdr",s),("si",si),("all_ac",ac),("peak",g)]:
        assert abs(float(r[k])-v) < .00051
    assert math.isclose(float(r["all_dz"]),dz,rel_tol=.005)
    assert int(r["over"]) == count and int(r["blocks"])==240
diag = rows("matched-echo-normal/results/baseline-diagnostics.csv")
assert all(r["start_ms"] == r["move_ms"] == "" and abs(float(r["seconds"])-267.89) < .01 for r in diag)
print(f"OK: pinned original, {len(links)} links, both coordinate sets, cold/history counts, 144 KKT rows, 3 dark arms, 4 reference rows and censored convergence; no acoustic simulation.")
