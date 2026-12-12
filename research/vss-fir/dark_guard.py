"""Stress-test a dark-zone power bound along the projected VSS update segment."""

import argparse
from functools import partial
import json
import math
from pathlib import Path

import numpy as np

from calibration_benchmark import NOMINAL_MULTIPLIER
from compare import calibrated_step, run
from polar_benchmark import CALIBRATION_SEED, EVAL_SEEDS, INITIAL_GAIN, summarize

BUDGETS = (3e-5, 5e-5)
FEASIBILITY_TOL = 1e-14


def guard_step(before, after, *, budget):
    """Use the largest feasible fraction of the update, or minimize leakage on the segment."""
    if np.mean(after ** 2) <= budget:
        return 1.0, True
    delta = after - before
    curvature = np.mean(delta ** 2)
    if curvature == 0:
        return 0.0, False
    cross = np.mean(before * delta)
    minimum = float(np.clip(-cross / curvature, 0, 1))
    minimum_power = np.mean((before + minimum * delta) ** 2)
    if minimum_power > budget:
        return minimum, False

    # From the minimizer to t=1 the convex quadratic is nondecreasing.
    low, high = minimum, 1.0
    for _ in range(32):
        middle = (low + high) / 2
        if np.mean((before + middle * delta) ** 2) <= budget:
            low = middle
        else:
            high = middle
    return low, True


def benchmark(cap):
    step = calibrated_step(CALIBRATION_SEED, NOMINAL_MULTIPLIER)
    guards = {f"dark_guard_{i}": partial(guard_step, budget=budget)
              for i, budget in enumerate(BUDGETS)}
    results = [
        run(cap, NOMINAL_MULTIPLIER, seed=seed, calibration_seed=CALIBRATION_SEED,
            initial_gain=INITIAL_GAIN, evaluate_holdout=True, base_methods=("theoretical",),
            precomputed_fixed_step=step, theoretical_guards=guards)
        for seed in EVAL_SEEDS
    ]
    extra = {}
    for name, budget in zip(guards, BUDGETS):
        traces = [row for result in results for row in result["blocks"][name]]
        infeasible = sum(not row["dark_guard_feasible"] for row in traces)
        over = sum(row["dz_power"] > budget + FEASIBILITY_TOL for row in traces)
        held_over = sum(row["holdout_dz_power"] > budget + FEASIBILITY_TOL for row in traces)
        assert infeasible == over
        extra[name] = {"budget": budget, "projection_segment_infeasible": infeasible,
                       "control_violations": over, "holdout_violations": held_over,
                       "shortened_updates": sum(row["dark_guard_fraction"] < 1 for row in traces)}
    return {"budgets": extra, "summary": summarize(results), "runs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain-cap", type=float, default=2.0)
    args = parser.parse_args()
    if not math.isfinite(args.gain_cap) or args.gain_cap < INITIAL_GAIN:
        parser.error("Gain cap must be finite and at least the initial gain")
    result = benchmark(args.gain_cap)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("budgets", "summary")},
                     indent=2, allow_nan=False))
