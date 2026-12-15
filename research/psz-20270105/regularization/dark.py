"""Reproduce the DZ ray search and test three independent source sequences."""
from pathlib import Path
from functools import partial
import sys
import numpy as np
from dual import ref,save,CAPS
from dark_guard import guard_step
from dark_subspace import DarkSubspace, POWER_TOL, FAN_EDGES
from polar_benchmark import CALIBRATION_SEED,EVAL_SEEDS,INITIAL_GAIN
from calibration_benchmark import NOMINAL_MULTIPLIER
from polar_ablation import si_sdr

FRESH=(261651,261652,261653)
KEYS=("control","held","repair_used","loss_rises","lower_bound")
METRICS=("bz_nmse","ac_db","dz_power","holdout_bz_nmse","holdout_ac_db","holdout_dz_power")
assert FAN_EDGES==17 and POWER_TOL==1e-14 and INITIAL_GAIN==.1
assert CALIBRATION_SEED==20261219 and tuple(EVAL_SEEDS)==(20261211,20261221,20261231)


def main(out,group):
    out.mkdir(exist_ok=False)
    assert group in ("base","tight","fresh")
    cap=.25 if group=="tight" else 2.
    seeds=FRESH if group=="fresh" else EVAL_SEEDS
    budgets=(5e-5,) if group=="fresh" else (5e-5,3e-5)
    stats,per_input,logs=[],[],[]
    step=ref.calibrated_step(CALIBRATION_SEED,NOMINAL_MULTIPLIER)
    for seed in seeds:
        guards={f"line_{i}":partial(guard_step,budget=b) for i,b in enumerate(budgets)}
        refiners={f"repair{k}_{i}":DarkSubspace(b,True,k) for i,b in enumerate(budgets) for k in (2,8)}
        case=ref.run(cap,NOMINAL_MULTIPLIER,seed=seed,calibration_seed=CALIBRATION_SEED,
            initial_gain=INITIAL_GAIN,evaluate_holdout=True,base_methods=("theoretical",),
            precomputed_fixed_step=step,theoretical_guards=guards,theoretical_refiners=refiners)
        for i,b in enumerate(budgets):
            for method in ("theoretical","line","repair2","repair8"):
                name=method if method=="theoretical" else f"{method}_{i}"
                data=case["blocks"][name]
                assert len(data)==120
                meta=dict(group=group,seed=seed,cap=cap,budget=b,method=method)
                rows=[]
                for t,r in enumerate(data):
                    rows.append(dict(**meta,block=t,control=int(r["dz_power"]>b+POWER_TOL),
                        held=int(r["holdout_dz_power"]>b+POWER_TOL),
                        repair_used=int(r.get("repair_coefficient",0)>1e-8),
                        loss_rises=int(r["loss_after"]>r["loss_before"]+1e-13),
                        lower_bound=int(r.get("unavoidable_dz_lower_bound",0)>b+POWER_TOL),
                        excess=max(0.,r["dz_power"]-b),held_excess=max(0.,r["holdout_dz_power"]-b),
                        **{k:r[k] for k in METRICS}))
                logs.extend(rows)
                per_input.append(dict(**meta,**{key:sum(row[key] for row in rows) for key in KEYS},
                    **{k:np.mean([r[k] for r in data[-10:]]) for k in METRICS},
                    si_sdr_db=si_sdr(data[-10:]),mean_excess=np.mean([r["excess"] for r in rows]),
                    mean_held_excess=np.mean([r["held_excess"] for r in rows]),
                    seconds=case["method_elapsed_seconds"][name]))
        print(group,seed,"done",flush=True)
    for b in budgets:
        for method in ("theoretical","line","repair2","repair8"):
            sub=[r for r in per_input if r["method"]==method and r["budget"]==b]
            assert len(sub)==3
            summary=dict(group=group,cap=cap,budget=b,method=method,
                **{k:sum(r[k] for r in sub) for k in KEYS},
                **{k:np.mean([r[k] for r in sub]) for k in (*METRICS,"si_sdr_db","mean_excess","mean_held_excess")})
            stats.append(summary)
            assert summary["loss_rises"]==0
            print(group,b,method,*[summary[k] for k in KEYS],
                  "%.6f %.6f %.4f"%(summary["bz_nmse"],summary["holdout_bz_nmse"],summary["si_sdr_db"]))
    save(out/"dark.csv",stats)
    save(out/"cases.csv",per_input)
    save(out/"blocks.csv",logs)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
