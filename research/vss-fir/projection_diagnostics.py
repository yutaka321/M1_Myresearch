"""Compare frequency updates under a common proposal displacement bound."""

import argparse
import json
from pathlib import Path

import numpy as np

from calibration_benchmark import NOMINAL_MULTIPLIER
from compare import RIDGE, calibrated_step, project, run
from polar_ablation import BAND, MAX_PHASE_STEP, MODES, WEIGHT, causal, components, si_sdr, spectrum
from polar_benchmark import CALIBRATION_SEED, EVAL_SEEDS, INITIAL_GAIN, summarize

STAGES = ("proposal", "causal", "projected")


def bounded_polar(amplitude, direction, dr, dtheta, bound):
    """Limit the complex chord while keeping a phase-only proposal on its circle."""
    radius = np.maximum(amplitude + np.clip(dr, -bound, bound), 0)
    remaining = np.maximum(bound**2 - (radius - amplitude)**2, 0)
    product = 4 * radius * amplitude
    fraction = np.divide(remaining, product, out=np.ones_like(remaining), where=product > 0)
    phase_bound = np.minimum(MAX_PHASE_STEP, 2 * np.arcsin(np.sqrt(np.clip(fraction, 0, 1))))
    return radius * direction * np.exp(1j * np.clip(dtheta, -phase_bound, phase_bound))


def change_metrics(first, second):
    delta = second - first
    power = np.abs(delta)**2
    total = np.sum(power)
    radius0, radius1 = np.abs(first), np.abs(second)
    radial = radius1 - radius0
    angle = np.angle(second * first.conj())
    phase_chord = 2 * np.sqrt(radius0 * radius1) * np.sin(angle / 2)
    return {
        "amplitude_rms": float(np.sqrt(np.mean(radial**2))),
        "phase_chord_rms": float(np.sqrt(np.mean(phase_chord**2))),
        "max_chord": float(np.max(np.abs(delta))),
        "out_of_band_fraction": float(np.sum(power[:, ~BAND]) / total) if total > 1e-26 else 0.0,
    }


class BoundedUpdate:
    def __init__(self, mode, cap, bound, enforce_final=False):
        self.mode = mode
        self.cap = cap
        self.bound = bound
        self.enforce_final = enforce_final
        self.trace = []

    def __call__(self, w, gradient, A, target, prior):
        residual = (prior - target).ravel() * WEIGHT
        cost0 = 0.5 * (residual @ residual + RIDGE * (w @ w))
        before = spectrum(w)
        descent = np.where(BAND, -spectrum(gradient), 0)
        radius, direction, radial, phase_rate = components(before, descent)
        if self.mode == "polar_radial":
            phase_rate = np.zeros_like(phase_rate)
        elif self.mode == "polar_phase":
            radial = np.zeros_like(radial)
        if self.mode == "band_cartesian":
            tangent = causal(descent)

            def trial(step):
                change = step * descent
                scale = np.minimum(1, self.bound / np.maximum(np.abs(change), 1e-30))
                return before + change * scale
        else:
            tangent = causal(direction * (radial + 1j * radius * phase_rate))

            def trial(step):
                bins = bounded_polar(radius, direction, step * radial, step * phase_rate, self.bound)
                return np.where(BAND, bins, before)

        slope = gradient @ tangent
        curvature = np.linalg.norm(A @ tangent) ** 2 + RIDGE * (tangent @ tangent)
        step = max(0, -slope / curvature) if curvature > 0 else 0.0
        proposal, truncated, projected = before, before, before
        accepted = w.copy()
        shrink = 1.0
        for rejects in range(32):
            if step == 0:
                break
            proposed = trial(step)
            assert np.max(np.abs(proposed - before)) <= self.bound + 1e-12
            finite = causal(proposed)
            constrained = project(finite.copy(), self.cap)
            delta = constrained - w
            max_change = float(np.max(np.abs(spectrum(delta))))
            alpha = min(1.0, self.bound / max_change) if self.enforce_final and max_change else 1.0
            applied = w + alpha * delta if alpha < 1.0 else constrained
            error = residual + A @ (applied - w)
            cost = 0.5 * (error @ error + RIDGE * (applied @ applied))
            if cost <= cost0 + 1e-14:
                proposal, truncated, projected = proposed, spectrum(finite), spectrum(constrained)
                accepted = applied
                shrink = alpha
                break
            step *= 0.5
        else:
            step = 0.0
            rejects = 32
        applied_max_chord = float(np.max(np.abs(spectrum(accepted - w))))
        if self.enforce_final:
            assert applied_max_chord <= self.bound + 1e-12
        self.trace.append({
            "backtracks": rejects,
            "final_interpolation": shrink,
            "applied_max_chord": applied_max_chord,
            **{name: change_metrics(before, bins)
               for name, bins in zip(STAGES, (proposal, truncated, projected))},
            "projection_correction_rms": float(np.sqrt(np.mean(np.abs(projected-truncated)**2))),
        })
        return accepted, float(step)


def benchmark(cap, bound, enforce_final):
    step = calibrated_step(CALIBRATION_SEED, NOMINAL_MULTIPLIER)
    cases = []
    diagnostics = []
    for seed in EVAL_SEEDS:
        callbacks = {mode: BoundedUpdate(mode, cap, bound, enforce_final) for mode in MODES}
        case = run(cap, NOMINAL_MULTIPLIER, seed=seed, calibration_seed=CALIBRATION_SEED,
                   initial_gain=INITIAL_GAIN, evaluate_holdout=True, base_methods=("theoretical",),
                   precomputed_fixed_step=step, extra_updates=callbacks)
        diagnostics.append({name: update.trace for name, update in callbacks.items()})
        cases.append(case)
    summary = summarize(cases)
    distortions = {}
    for name in MODES:
        rows = [row for case in diagnostics for row in case[name]]
        distortions[name] = {
            stage: {key: float(np.mean([row[stage][key] for row in rows]))
                    for key in rows[0][stage]}
            for stage in STAGES
        }
        distortions[name]["projection_blocks"] = sum(r["projection_correction_rms"] > 1e-12 for r in rows)
        distortions[name]["backtracks"] = sum(r["backtracks"] for r in rows)
        distortions[name]["final_bound_blocks"] = sum(r["final_interpolation"] < 1 for r in rows)
        distortions[name]["maximum_applied_chord"] = max(r["applied_max_chord"] for r in rows)
        assert max(r["proposal"]["max_chord"] for r in rows) <= bound + 1e-12
    for mode, values in summary["methods"].items():
        assert values["loss_increases"] == 0
        values["mean_tail_si_sdr_db"] = float(np.mean([si_sdr(c["blocks"][mode][-10:]) for c in cases]))
    return {"proposal_chord_bound": bound, "enforce_final_bound": enforce_final, "summary": summary, "distortions": distortions,
            "runs": cases, "update_diagnostics": diagnostics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain-cap", type=float, required=True)
    parser.add_argument("--chord-bound", type=float, default=0.02)
    parser.add_argument("--enforce-final-bound", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.gain_cap) or args.gain_cap < INITIAL_GAIN:
        parser.error("Gain cap must be finite and at least the initial gain")
    if not np.isfinite(args.chord_bound) or args.chord_bound <= 0:
        parser.error("Chord bound must be positive and finite")
    data = benchmark(args.gain_cap, args.chord_bound, args.enforce_final_bound)
    args.output.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({key: data[key] for key in ("proposal_chord_bound", "summary", "distortions")},
                     indent=2, allow_nan=False))
