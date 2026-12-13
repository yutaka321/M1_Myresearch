"""Select fixed and polar baseline steps using multiple independent calibration inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from calibration_benchmark import FACTORS, NOMINAL_MULTIPLIER, SharedPower, TAIL, fixed_update, trials
from compare import calibrated_step, run
from polar_benchmark import CALIBRATION_SEED, EVAL_SEEDS, INITIAL_GAIN, PolarUpdate, optuna_parameters, summarize

CALIBRATION_SEEDS = (CALIBRATION_SEED, 20261229, 20261239)
CANDIDATES = (*FACTORS, 8.0, 16.0)
MAX_INCREASE_RATE = 0.05


def collect_calibration(cap, step, parameters):
    scores = {method: {factor: [] for factor in CANDIDATES} for method in ("fixed", "polar")}
    traces = []
    for seed in CALIBRATION_SEEDS:
        power = SharedPower()

        def polar(factor):
            return PolarUpdate(parameters, step_scale=factor, power_function=power)

        result, _, _ = trials(cap, step, polar, CANDIDATES, seed=seed)
        traces.append(result)
        for method, candidates in scores.items():
            for factor, samples in candidates.items():
                trace = result["blocks"][f"{method}:{factor}"]
                increases = sum(row["loss_after"] > row["loss_before"] + 1e-13 for row in trace)
                samples.append({
                    "seed": seed,
                    "mean_tail_loss": float(np.mean([row["loss_after"] for row in trace[-TAIL:]])),
                    "increase_count": increases,
                    "increase_rate": increases / len(trace),
                })
    return scores, traces


def rank_candidates(candidates):
    rows = []
    for factor, samples in candidates.items():
        max_loss = max(sample["mean_tail_loss"] for sample in samples)
        max_rate = max(sample["increase_rate"] for sample in samples)
        rows.append({"factor": factor, "worst_tail_loss": max_loss,
                     "worst_increase_rate": max_rate,
                     "passes": max_rate <= MAX_INCREASE_RATE, "per_seed": samples})

    def key(row):
        violation_rate = 0 if row["passes"] else row["worst_increase_rate"]
        return (not row["passes"], violation_rate, row["worst_tail_loss"], row["factor"])

    return sorted(rows, key=key)


def evaluate(cap, step, parameters, selected, *, seeds=EVAL_SEEDS):
    results = []
    for seed in seeds:
        power = SharedPower()
        updates = {
            "fixed_robust": fixed_update(step * selected["fixed"]),
            "polar_robust": PolarUpdate(parameters, step_scale=selected["polar"], power_function=power),
        }
        results.append(run(cap, NOMINAL_MULTIPLIER, seed=seed,
                           calibration_seed=CALIBRATION_SEED, initial_gain=INITIAL_GAIN,
                           evaluate_holdout=True, base_methods=("theoretical",),
                           precomputed_fixed_step=step, extra_updates=updates))
    return results


def benchmark(cap):
    assert not set(CALIBRATION_SEEDS).intersection(EVAL_SEEDS)
    parameters = optuna_parameters()
    step = calibrated_step(CALIBRATION_SEED, NOMINAL_MULTIPLIER)
    scores, calibration = collect_calibration(cap, step, parameters)
    ranks = {method: rank_candidates(candidates) for method, candidates in scores.items()}
    selected = {method: rows[0]["factor"] for method, rows in ranks.items()}
    results = evaluate(cap, step, parameters, selected)
    return {"calibration_seeds": CALIBRATION_SEEDS, "evaluation_seeds": EVAL_SEEDS,
            "selection_tail_blocks": TAIL, "maximum_allowed_increase_rate": MAX_INCREASE_RATE,
            "candidate_ranks": ranks, "selected_factors": selected, "calibration_traces": calibration,
            "summary": summarize(results), "runs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain-cap", type=float, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.gain_cap) or args.gain_cap < INITIAL_GAIN:
        parser.error("Gain cap must be finite and at least the initial gain")
    result = benchmark(args.gain_cap)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("selected_factors", "candidate_ranks", "summary")},
                     indent=2, allow_nan=False))
