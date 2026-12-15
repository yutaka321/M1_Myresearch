"""One-coordinate and projected-path audit of the causal FIR objective."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "vss-fir"))
import compare as ref

SEEDS = (20261211, 20261216, 20261226, 20261306)
BLOCKS = (0, 1, 59, 60, 119)
S, K, N, M = ref.SPEAKERS, ref.TAPS, ref.BLOCK, ref.MICS
RIDGE = ref.RIDGE
assert (S, K, N, M, RIDGE, ref.ALPHA) == (10, 128, 128, 8, 1e-4, 2.5)
GRID = np.linspace(-.2, .2, 401)
T = np.linspace(0, 2, 81)


def table(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def geometry(out):
    # Execute only the numeric array definitions in the baseline, with no imports or I/O.
    import ast
    src = (HERE.parents[2] / "1123_スピーカー真円形.py").read_text(encoding="utf-8-sig")
    defs = [v for v in ast.parse(src).body if 25 <= v.lineno <= 92 and isinstance(v, ast.Assign)]
    env = {"np": np, "__builtins__": {}}
    exec(compile(ast.Module(defs, type_ignores=[]), "<array-definitions>", "exec"), env)
    sp = env["speaker_positions"]
    assert env["room_dim"] == [10, 8, 4] and env["speaker_radius"] == 2.
    assert env["fs"] == 4000 and env["c"] == 343 and env["pos2_shift"] == .28
    assert np.allclose(np.linalg.norm(sp - [5, 4, 2], axis=1), 2)
    rows = []
    for pos, dy in enumerate([0, .28]):
        for j, (x, y, z) in enumerate(sp):
            rows.append(dict(position=pos, kind="speaker", id=f"S{j}", x_m=x, y_m=y, z_m=z))
        for kind, phi in [("control", 0), ("held", np.pi / M)]:
            pts = []
            for zone, x0 in zip("BD", (4.6, 5.4)):
                a = np.arange(M) * 2 * np.pi / M + phi
                ring = np.c_[x0+.2*np.cos(a), 4.5+dy+.2*np.sin(a), np.full(M, 2.)]
                if kind == "control":
                    np.testing.assert_allclose(ring, env["points_" + ("A" if zone == "B" else "B") + str(pos+1)])
                for j, (x, y, z) in enumerate(ring):
                    rows.append(dict(position=pos, kind=kind, id=zone+kind[0]+str(j), x_m=x, y_m=y, z_m=z))
                pts.extend(ring)
            dist = np.linalg.norm(np.array(pts)[:, None] - sp, axis=-1)
            (d, h), (e, k) = ref.plant(dy, phi)
            np.testing.assert_allclose(h+k, 1/(4*np.pi*dist))
            np.testing.assert_allclose((h*d+k*e)/(h+k), dist*4000/343)
    table(out/"coordinates.csv", rows)
    (out/"setup.json").write_text(json.dumps(dict(room_m=[10,8,4], center_m=[5,4,2],
        radius_m=2, zone_radius_m=.2, centers_m=[[4.6,4.5,2],[5.4,4.5,2]], shift_m=[0,.28,0],
        fs=4000, speed_m_s=343, rir="direct, floor and ceil distance*fs/c, linear interpolation / (4*pi*r)",
        reference=5, change_after_samples=60*N, blocks=120, taps=K, block=N, initial_tap0=.1,
        alpha=ref.ALPHA, ridge=RIDGE, seeds=SEEDS, caps=[2,.25], speakers=S,
        source="Gaussian noise, causal Butterworth order 6, 100-1000 Hz, zero left history",
        units="SI, sample index from 0", original="ShoeBox max_order=0, 30 s shift, geometry only"),
        indent=2)+"\n")


class Audit:
    preserve_loss = True

    def __init__(self, seed, cap):
        self.seed, self.cap = seed, cap
        self.rows, self.diag, self.scans, self.lines = [], [], [], []
        self.check = dict(scan=0., imag=0., direct_line=0., chord=0., fd_2=0., fd_4=0., fd_6=0.)

    def __call__(self, w, candidate, A, b, matrix, offset, cap):
        i = len(self.rows)
        r = A @ w - b
        g = A.T @ r + RIDGE*w
        ag = A @ g
        gg = g @ g
        assert gg > 0
        mu = gg / (ag @ ag + RIDGE*gg)
        loss = lambda v: .5*(np.sum((A@v-b)**2) + RIDGE*(v@v))
        before = loss(w)
        step = mu
        for k in range(41):
            v = ref.project(w - step*g, cap)
            p = v-w
            gap = loss(v)-before + .25*(p@p)/step
            if gap <= 1e-14:
                break
            step /= 2
        assert gap <= 1e-14 and np.max(np.abs(v-candidate)) < 1e-13
        ap = A @ p
        self.rows.append(dict(seed=self.seed, cap=cap, block=i, loss=before, after=loss(v),
            mu=mu, used=step, backtracks=k, sufficient_gap=gap,
            grad_curvature=1/mu, chord_curvature=(ap@ap)/(p@p)+RIDGE if p@p else 0.,
            projection_change=np.linalg.norm(v-(w-step*g))))
        if cap == 2:
            diag = np.einsum("ij,ij->j", A, A) + RIDGE
            self.diag.append(diag.reshape(S, K))
        if i in BLOCKS:
            # Direct recomputation of both fixed rays and the nonlinear projected path.
            for t in T:
                free = w-t*mu*g
                chord = w+t*p
                J, C, P = loss(free), loss(chord), loss(ref.project(free.copy(), cap))
                pred = before + gg*mu*(t*t/2-t)
                pred_c = before + t*(g@p) + .5*t*t*((ap@ap)+RIDGE*(p@p))
                self.check["direct_line"] = max(self.check["direct_line"], abs(J-pred))
                self.check["chord"] = max(self.check["chord"], abs(C-pred_c))
                self.lines.append([t,J,C,P])
            if cap == 2:
                for s in (0,5,9):
                    for j in (0,64,127):
                        col = K*s+j
                        a = A[:,col]
                        # Compute residuals, not a polynomial fit. Imaginary axis is a diagnostic lift.
                        base = RIDGE*(w@w-w[col]**2)
                        real = .5*(np.sum((r[:,None]+a[:,None]*GRID)**2, axis=0)
                                   + base + RIDGE*(w[col]+GRID)**2)
                        imag = .5*(np.sum(np.abs(r[:,None]+1j*a[:,None]*GRID)**2, axis=0)
                                   + RIDGE*((w@w)+GRID**2))
                        pred = before + .5*diag[col]*GRID**2
                        self.check["scan"] = max(self.check["scan"], float(np.max(abs(real-pred-g[col]*GRID))))
                        self.check["imag"] = max(self.check["imag"], float(np.max(abs(imag-pred))))
                        self.scans.append(np.stack((w[col]+GRID,real,GRID,imag)))
                        for power in (2,4,6):
                            h = 10.**(-power)
                            plus, minus = w.copy(), w.copy()
                            plus[col] += h
                            minus[col] -= h
                            num = (loss(plus)-2*before+loss(minus))/h**2
                            err = abs(num-diag[col])
                            key = f"fd_{power}"
                            self.check[key] = max(self.check[key], err)
                            self.check[key+"_rel"] = max(self.check.get(key+"_rel",0.), err/diag[col])
        return candidate, {}


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    geometry(out)
    checks, all_rows, stats, diagnostics, arrays = [], [], [], [], {}
    for seed in SEEDS:
        for cap in (2., .25):
            a = Audit(seed, cap)
            result = ref.run(cap, 16., seed=seed, initial_gain=.1, evaluate_holdout=True,
                       precomputed_fixed_step=1., base_methods=("theoretical",),
                       theoretical_refiners={"audit":a})
            base, audited = (result["blocks"][m] for m in ("theoretical","audit"))
            assert base == audited
            assert len(base)==120
            assert max(a.check[k] for k in ("scan","imag","direct_line","chord")) <= 1e-11
            assert a.check["fd_2"] <= 1e-10
            checks.append(dict(seed=seed,cap=cap,stream_error=result["stream_max_abs_error"],**a.check))
            for row, orig in zip(a.rows,base):
                assert row["backtracks"]==orig["backtracks"]
                row.update({k:orig[k] for k in ("ac_db","bz_nmse","dz_power","holdout_ac_db",
                                                "holdout_bz_nmse","holdout_dz_power","peak_gain","l1_bound")})
            all_rows.extend(a.rows)
            lines=np.array(a.lines).reshape(len(BLOCKS),len(T),4)
            arrays[f"paths_{seed}_{cap:g}"] = lines
            if cap==2:
                H=np.array(a.diag)
                arrays[f"diag_{seed}"]=H
                arrays[f"scans_{seed}"]=np.array(a.scans).reshape(len(BLOCKS),3,3,4,len(GRID))
                for label, sl in [("cold",slice(0,1)),("before",slice(1,60)),
                                  ("move",slice(60,61)),("after",slice(61,120)),("history",slice(1,120))]:
                    z=H[sl]
                    delta=z[:,:,0]-z[:,:,-1]
                    stats.append(dict(seed=seed,period=label,n=delta.size,
                        tail_larger=int(np.sum(delta < -1e-12)),head_larger=int(np.sum(delta > 1e-12)),
                        mean_first=z[:,:,0].mean(),mean_mid=z[:,:,64].mean(),mean_last=z[:,:,-1].mean(),
                        monotone=int(np.sum(np.all(np.diff(z,axis=2)<=1e-12,axis=2)))))
                d=H[1:,:,-1]-H[1:,:,0]
                i,s=np.unravel_index(d.argmax(),d.shape)
                diagnostics.append(dict(seed=seed, block=int(i+1), speaker=int(s),
                    first=H[i+1,s,0],mid=H[i+1,s,64],last=H[i+1,s,-1]))
            print(seed,cap,"reference matched",len(base),"blocks",flush=True)
    table(out/"blocks.csv",all_rows)
    table(out/"checks.csv",checks)
    table(out/"summary.csv",stats)
    table(out/"counterexamples.csv",diagnostics)
    # FP64 raw values stay in scratch. Publish rounded representative and full profiles.
    np.savez_compressed(out/"traces.npz",**arrays)
    print("max errors", {k:float(max(x[k] for x in checks)) for k in a.check.keys() | {"fd_2","scan","imag"}})


if __name__=="__main__":
    main(Path(sys.argv[1]))
