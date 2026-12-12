"""Calibrate the baseline steps on separate input, then evaluate all methods."""

import argparse
import json
from pathlib import Path

import numpy as np

from compare import calibrated_step, run
from polar_benchmark import (
    CALIBRATION_SEED, EVAL_SEEDS, INITIAL_GAIN, PolarUpdate, optuna_parameters,
    spectral_power, summarize,
)

FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)
TAIL = 10
NOMINAL_MULTIPLIER = 16.0


class SharedPower:
    """Reuse the input-dependent spectrum once per design matrix."""

    def __init__(self):
        self.operator = None
        self.power = None

    def __call__(self, operator):
        if operator is not self.operator:
            self.power = spectral_power(operator)
            self.operator = operator
        return self.power


def fixed_update(step):
    def update(weights, gradient, operator, target, output):
        return weights - step * gradient, step

    return update


def trials(cap, nominal_step, polar, factors, *, seed=CALIBRATION_SEED):
    candidates = {
        "fixed": {factor: fixed_update(nominal_step * factor) for factor in factors},
        "polar": {factor: polar(factor) for factor in factors},
    }
    callbacks = {f"{method}:{factor}": update
                 for method, group in candidates.items() for factor, update in group.items()}
    result = run(cap, NOMINAL_MULTIPLIER, seed=seed, calibration_seed=CALIBRATION_SEED,
                 initial_gain=INITIAL_GAIN,
                 extra_updates=callbacks, base_methods=(), precomputed_fixed_step=nominal_step)
    scores = {}
    for method in candidates:
        scores[method] = [
            {"factor": factor,
             "mean_tail_loss": float(np.mean([r["loss_after"]
                                              for r in result["blocks"][f"{method}:{factor}"][-TAIL:]]))}
            for factor in factors
        ]
    selected = {method: min(rows, key=lambda row: row["mean_tail_loss"])["factor"]
                for method, rows in scores.items()}
    return result, scores, selected


def benchmark(cap, factors):
    assert CALIBRATION_SEED not in EVAL_SEEDS
    parameters = optuna_parameters()
    nominal_step = calibrated_step(CALIBRATION_SEED, NOMINAL_MULTIPLIER)

    def polar(factor):
        return PolarUpdate(parameters, step_scale=factor, power_function=shared_power)

    shared_power = SharedPower()
    calibration, scores, selected = trials(cap, nominal_step, polar, factors)
    results = []
    for seed in EVAL_SEEDS:
        shared_power = SharedPower()
        updates = {
            "fixed_calibrated": fixed_update(nominal_step * selected["fixed"]),
            "polar_calibrated": polar(selected["polar"]),
            "polar_default": polar(1.0),
        }
        results.append(run(cap, NOMINAL_MULTIPLIER, seed=seed,
                           calibration_seed=CALIBRATION_SEED, initial_gain=INITIAL_GAIN,
                           evaluate_holdout=True, base_methods=("fixed", "theoretical"),
                           precomputed_fixed_step=nominal_step, extra_updates=updates))
    for evaluation in results:
        traces = evaluation["blocks"]
        if selected["fixed"] == 1.0:
            assert traces["fixed"] == traces["fixed_calibrated"]
        if selected["polar"] == 1.0:
            assert traces["polar_default"] == traces["polar_calibrated"]
    return {"calibration_seed": CALIBRATION_SEED, "evaluation_seeds": EVAL_SEEDS,
            "selection_tail_blocks": TAIL, "calibration_scores": scores,
            "selected_factors": selected, "calibration_trace": calibration,
            "optuna_reference_parameters": parameters,
            "summary": summarize(results), "runs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain-cap", type=float, required=True)
    parser.add_argument("--extend-grid", action="store_true", help="Add 8x and 16x to each baseline")
    args = parser.parse_args()
    if not np.isfinite(args.gain_cap) or args.gain_cap < INITIAL_GAIN:
        parser.error("Gain cap must be finite and at least the initial gain")
    factors = (*FACTORS, 8.0, 16.0) if args.extend_grid else FACTORS
    result = benchmark(args.gain_cap, factors)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("selected_factors", "calibration_scores", "summary")},
                     indent=2, allow_nan=False))
