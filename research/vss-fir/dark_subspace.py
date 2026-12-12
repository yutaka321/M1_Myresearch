"""Search outside the original projected VSS segment for a dark-budget update."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from calibration_benchmark import NOMINAL_MULTIPLIER
from compare import BLOCK, MICS, RIDGE, SPEAKERS, TAPS, calibrated_step, project, run
from dark_guard import BUDGETS, guard_step
from polar_benchmark import CALIBRATION_SEED, EVAL_SEEDS, INITIAL_GAIN, summarize

DARK_SCALE = np.sqrt(MICS * BLOCK)
POWER_TOL = 1e-14
LOSS_TOL = 5e-14
FAN_EDGES = 17
DARK_STEPS = 2


def minimizing_parameter(a, b, lo=0.0, hi=1.0):
    if a > 0:
        return float(np.clip(-b / a, lo, hi))
    return hi if b < 0 else lo


def sublevel_interval(a, b, c, threshold, lo, hi):
    """Intersect a convex quadratic a*t*t+2*b*t+c with a closed interval."""
    center = minimizing_parameter(a, b, lo, hi)

    def value(t):
        return (a * t + 2 * b) * t + c

    if value(center) > threshold:
        return None
    edges = []
    for endpoint in (lo, hi):
        if value(endpoint) <= threshold:
            edges.append(endpoint)
            continue
        inside, outside = center, endpoint
        for _ in range(36):
            middle = (inside + outside) / 2
            if value(middle) <= threshold:
                inside = middle
            else:
                outside = middle
        edges.append(inside)
    return edges[0], edges[1]


def descent_repair(candidate, D, d, cap, iterations):
    repaired = candidate
    for _ in range(iterations):
        residual = D @ repaired + d
        gradient = D.T @ residual
        curvature = np.linalg.norm(D @ gradient) ** 2
        if curvature == 0:
            break
        step = (gradient @ gradient) / curvature
        current = residual @ residual
        for _ in range(12):
            proposal = project(repaired - step * gradient, cap)
            if np.linalg.norm(D @ proposal + d) ** 2 <= current:
                repaired = proposal
                break
            step *= 0.5
    return repaired


class DarkSubspace:
    """Lexicographic budget/slack selection on sampled rays of a feasible gain triangle."""

    def __init__(self, budget, preserve_loss, repair_steps):
        self.budget = budget
        self.preserve_loss = preserve_loss
        self.repair_steps = repair_steps

    def __call__(self, w, candidate, A, b, matrix, offset, cap):
        D = matrix[MICS * BLOCK:] / DARK_SCALE
        d = offset[MICS:].ravel() / DARK_SCALE
        repaired = descent_repair(candidate, D, d, cap, self.repair_steps)
        old_dark = D @ w + d
        old_error = A @ w - b
        loss0 = 0.5 * (old_error @ old_error + RIDGE * (w @ w))
        dark0 = old_dark @ old_dark

        # Compute actions for the two triangle generators once per block.
        vectors = np.column_stack((candidate - w, repaired - w))
        dark_delta, loss_delta = D @ vectors, A @ vectors
        best = None
        for mix in np.linspace(0, 1, FAN_EDGES):
            blend = np.array([1 - mix, mix])
            dw, dd, dl = (v @ blend for v in (vectors, dark_delta, loss_delta))
            da, db = dd @ dd, old_dark @ dd
            la = 0.5 * (dl @ dl + RIDGE * (dw @ dw))
            lb = 0.5 * (old_error @ dl + RIDGE * (w @ dw))
            allowed = ((0.0, 1.0) if not self.preserve_loss else
                       sublevel_interval(la, lb, loss0, loss0 + LOSS_TOL, 0.0, 1.0))
            assert allowed is not None
            feasible = sublevel_interval(da, db, dark0, self.budget, *allowed)
            if feasible is None:
                t = minimizing_parameter(da, db, *allowed)
            else:
                t = minimizing_parameter(la, lb, *feasible)
            dark_power = (da * t + 2 * db) * t + dark0
            loss = (la * t + 2 * lb) * t + loss0
            score = (feasible is None, 0.0 if feasible is not None else dark_power, loss)
            if best is None or score < best[0]:
                best = score, t, mix, dw
        score, t, mix, dw = best
        updated = w + t * dw
        measured = float(np.linalg.norm(D @ updated + d) ** 2)
        assert score[0] or measured <= self.budget + POWER_TOL
        diagnostics = {}
        if measured > self.budget + POWER_TOL:
            # Per-row amplitude bound for any gain-feasible FIR, even outside the rays.
            max_correction = cap * np.max(np.abs(D.reshape(-1, SPEAKERS, TAPS)), axis=2).sum(axis=1)
            unavoidable = np.maximum(np.abs(d) - max_correction, 0)
            diagnostics["unavoidable_dz_lower_bound"] = float(unavoidable @ unavoidable)
        return updated, {
            "subspace_budget": self.budget,
            "subspace_slack": max(0.0, measured - self.budget),
            "subspace_feasible": measured <= self.budget + POWER_TOL,
            "repair_coefficient": float(t * mix),
            **diagnostics,
        }


def benchmark(cap, repair_steps):
    step = calibrated_step(CALIBRATION_SEED, NOMINAL_MULTIPLIER)
    guards = {f"line_{i}": partial(guard_step, budget=budget) for i, budget in enumerate(BUDGETS)}
    refiners = {f"{mode}_{i}": DarkSubspace(budget, preserve_loss, repair_steps)
                for i, budget in enumerate(BUDGETS)
                for mode, preserve_loss in (("monotone", True), ("budget_first", False))}
    cases = [
        run(cap, NOMINAL_MULTIPLIER, seed=seed, calibration_seed=CALIBRATION_SEED,
            initial_gain=INITIAL_GAIN, evaluate_holdout=True, base_methods=("theoretical",),
            precomputed_fixed_step=step, theoretical_guards=guards, theoretical_refiners=refiners)
        for seed in EVAL_SEEDS
    ]
    stats = {}
    for i, budget in enumerate(BUDGETS):
        stats[str(budget)] = {}
        for method in ("theoretical", f"line_{i}", f"monotone_{i}", f"budget_first_{i}"):
            trace = [r for case in cases for r in case["blocks"][method]]
            excess = np.maximum(0, [r["dz_power"] - budget for r in trace])
            stats[str(budget)][method] = {
                "control_violations": int(np.count_nonzero(excess > POWER_TOL)),
                "holdout_violations": sum(r["holdout_dz_power"] > budget + POWER_TOL for r in trace),
                "mean_control_slack": float(np.mean(excess)),
                "max_control_slack": float(np.max(excess)),
                "repair_used": sum(r.get("repair_coefficient", 0) > 1e-8 for r in trace),
                "violations_certified_by_lower_bound": sum(
                    r.get("unavoidable_dz_lower_bound", 0) > budget + POWER_TOL for r in trace
                ),
            }
    return {"budgets": stats, "summary": summarize(cases), "runs": cases,
            "fan_edges": FAN_EDGES, "dark_repair_steps": repair_steps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain-cap", type=float, required=True)
    parser.add_argument("--repair-steps", type=int, default=DARK_STEPS)
    args = parser.parse_args()
    if not np.isfinite(args.gain_cap) or args.gain_cap < INITIAL_GAIN:
        parser.error("Gain cap must be finite and at least the initial gain")
    if args.repair_steps < 1:
        parser.error("At least one repair step is required")
    result = benchmark(args.gain_cap, args.repair_steps)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("budgets", "summary")}, indent=2, allow_nan=False))
