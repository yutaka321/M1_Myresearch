"""Re-evaluate frozen robust-calibration choices on previously unused inputs."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from calibration_benchmark import NOMINAL_MULTIPLIER
from compare import calibrated_step
from polar_ablation import si_sdr
from polar_benchmark import CALIBRATION_SEED, optuna_parameters, summarize
from robust_calibration import evaluate

NEW_SEEDS = (20261251, 20261261, 20261271, 20261281)
METRICS = ("holdout_ac_db", "holdout_bz_nmse", "holdout_dz_power")


def per_seed(cases):
    rows = []
    for case in cases:
        results = {}
        for method, trace in case["blocks"].items():
            tail = trace[-10:]
            results[method] = {key: float(np.mean([row[key] for row in tail]))
                               for key in METRICS}
            results[method]["control_si_sdr_db"] = si_sdr(tail)
        rows.append({"seed": case["settings"]["seed"], "methods": results})
    return rows


def replicate(path, step):
    data = json.loads(gzip.decompress(path.read_bytes()))
    cap = data["runs"][0]["settings"]["gain_cap"]
    previous_seeds = set(data["calibration_seeds"]) | set(data["evaluation_seeds"])
    assert previous_seeds.isdisjoint(NEW_SEEDS)
    assert np.isclose(data["runs"][0]["settings"]["fixed_step"], step, rtol=1e-14)
    cases = evaluate(cap, step, optuna_parameters(), data["selected_factors"],
                     seeds=NEW_SEEDS)
    comparison = {
        "gain_cap": cap,
        "source_trace": str(path),
        "selected_factors": data["selected_factors"],
        "prior_per_seed": per_seed(data["runs"]),
        "new_per_seed": per_seed(cases),
        "prior_summary": data["summary"],
        "new_summary": summarize(cases),
    }
    return comparison, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gain2", type=Path)
    parser.add_argument("gain025", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixed_step = calibrated_step(CALIBRATION_SEED, NOMINAL_MULTIPLIER)
    summary, traces = zip(*(replicate(path, fixed_step) for path in (args.gain2, args.gain025)))
    assert [row["gain_cap"] for row in summary] == [2, .25]
    result = {"new_evaluation_seeds": NEW_SEEDS, "optuna_reference_parameters": optuna_parameters(), "comparison": summary, "traces": traces}
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"comparison": summary}, indent=2, allow_nan=False))
