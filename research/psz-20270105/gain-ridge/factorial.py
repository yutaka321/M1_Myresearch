"""Gain limits crossed with ridge weights on a fixed causal FIR benchmark."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "regularization"))
from dual import ref, save, S, M, N, K
from dynamic import step, run_seed

LAM = {"none": 0., "base": 1e-4, "x4": 4e-4, "x16": 1.6e-3}
CAP = (2., 1., .5, .25)
SEEDS = {"early": range(261661, 261665), "later": range(261665, 261669),
         "repeat": (261661,)}
PROBE = (0, 59, 60, 119)


def geometry():
    with (HERE.parent / "curvature/results/coordinates.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    for i in (0, 1):
        def points(kind):
            return np.array([[float(r[q]) for q in ("x_m", "y_m", "z_m")] for r in rows
                             if int(r["position"]) == i and r["kind"] == kind])
        speakers = points("speaker")
        assert speakers.shape == (10, 3)
        np.testing.assert_allclose(np.linalg.norm(speakers - [5,4,2], axis=1), 2., atol=1e-14)
        for kind, theta in (("control", 0.), ("held", np.pi/M)):
            mics = points(kind)
            assert mics.shape == (16, 3)
            distance = np.linalg.norm(mics[:, None, :] - speakers[None, :, :], axis=2)
            (t1,h1),(t2,h2) = ref.plant(i*.28, theta)
            assert np.max(abs(h1+h2 - 1/(4*np.pi*distance))) < 1e-13
            assert np.max(abs((t1*h1+t2*h2)/(h1+h2) - distance*ref.FS/343)) < 1e-11


class Sweep:
    def __init__(self, seed):
        self.seed = seed
        self.count = {}
        self.probes = []
        self.coef = []

    def __call__(self, mode, w, A, b, cap):
        key = (cap, mode)
        i = self.count.get(key, 0)
        self.count[key] = i + 1
        lam = LAM[mode]
        v, meta = step(w, A, b, cap, lam)
        l1 = abs(v.reshape(S, K)).sum(axis=1)
        meta["active_speakers"] = int((l1 >= cap - 1e-12).sum())
        meta["motion"] = np.linalg.norm(v - w)
        if key == (2., "base"):
            self.coef.append(v.copy())
        if key == (.25, "base") and i in PROBE:
            # Common reference is feasible in both balls. Only compare one step.
            free, _ = step(w, A, b, 2., lam)
            for other in (4e-4, 1.6e-3):
                strong, _ = step(w, A, b, 2., other)
                x, y = v-free, strong-free
                denom = np.linalg.norm(x) * np.linalg.norm(y)
                cosine = x@y/denom if denom > 1e-24 else ""
                self.probes.append(dict(seed=self.seed, block=i, ridge=other, cosine=cosine,
                    cap_effect=np.linalg.norm(x), ridge_effect=np.linalg.norm(y),
                    candidate_gap=np.linalg.norm(v-strong),
                    peak_cap=np.max(abs(np.fft.rfft(v.reshape(S,K), 4096))),
                    peak_ridge=np.max(abs(np.fft.rfft(strong.reshape(S,K), 4096)))))
        return v, meta, lam


def audit(seed, coefs, blocks):
    # Compare with the original projected update on one complete input per group.
    trace = []
    def keep(w, candidate, *args):
        trace.append(candidate.copy())
        return candidate, {}
    keep.preserve_loss = True
    control = ref.run(2., 1., seed=seed, initial_gain=.1, evaluate_holdout=True,
                      base_methods=("theoretical",), precomputed_fixed_step=1.,
                      theoretical_refiners={"capture":keep})
    rows = [r for r in blocks if r["policy"] == "base" and r["cap"] == 2.]
    delta = np.max(abs(np.array(coefs)-np.array(trace)))
    err = max(abs(r[k.replace("dz_power","dz_normalized")]-s[k])
              for r,s in zip(rows,control["blocks"]["theoretical"],strict=True)
              for k in ("bz_nmse","ac_db","dz_power","holdout_bz_nmse","holdout_ac_db","holdout_dz_power"))
    assert len(trace) == 120 and max(delta,err) < 1e-8
    print("reference",seed,"coefficient error",delta,"metric error",err)


def main(out, group):
    out.mkdir()
    geometry()
    blocks, probes, times = [], [], []
    for seed in SEEDS[group]:
        sweep = Sweep(seed)
        _, data, time = run_seed(seed, 1., None, policies=tuple(LAM), custom=sweep,
                                 caps=CAP, amps=(1.,))
        assert len(data) == 1920 and len(sweep.probes) == 8
        if seed == SEEDS[group][0]:
            audit(seed, sweep.coef, data)
        for t in time:
            t.pop("shared_trace_s")
        blocks.extend(data)
        probes.extend(sweep.probes)
        times.extend(time)
        print("validated",seed,"max gap",max(r["gap"] for r in data),
              "halvings",sum(r["backtracks"] for r in data))
    save(out/"blocks.csv",blocks)
    save(out/"probes.csv",probes)
    save(out/"timing.csv",times)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
