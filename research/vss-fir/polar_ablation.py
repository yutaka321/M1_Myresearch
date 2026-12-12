"""Separate radial and phase updates on the shared causal FIR benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np

from calibration_benchmark import NOMINAL_MULTIPLIER
from compare import ALPHA, BLOCK, FS, MICS, RIDGE, SPEAKERS, TAPS, calibrated_step, project, run
from polar_benchmark import CALIBRATION_SEED, EVAL_SEEDS, INITIAL_GAIN, summarize

FFT_SIZE = 2 * TAPS
PHASE_FLOOR = 1e-8
MAX_PHASE_STEP = 0.5
MODES = ("band_cartesian", "polar_radial", "polar_phase", "polar_both")
FREQ = np.fft.rfftfreq(FFT_SIZE, 1 / FS)
BAND = (FREQ >= 100) & (FREQ <= 1000)
WEIGHT = np.repeat(np.repeat([1, np.sqrt(ALPHA)], MICS), BLOCK) / np.sqrt(2 * MICS * BLOCK)


def spectrum(vector):
    return np.fft.rfft(vector.reshape(SPEAKERS, TAPS), n=FFT_SIZE)


def causal(bins):
    return np.fft.irfft(bins, n=FFT_SIZE)[:, :TAPS].ravel()


def components(bins, descent):
    amplitude = np.abs(bins)
    direction = np.exp(1j * np.angle(bins))
    aligned = descent * direction.conj()
    radial = aligned.real
    phase_rate = np.divide(aligned.imag, amplitude, out=np.zeros_like(amplitude),
                           where=amplitude >= PHASE_FLOOR)
    radial = np.where(BAND, radial, 0)
    phase_rate = np.where(BAND, phase_rate, 0)
    return amplitude, direction, radial, phase_rate


class BandUpdate:
    def __init__(self, mode, cap, phase_policy):
        self.mode = mode
        self.cap = cap
        self.phase_policy = phase_policy
        self.phase_limited = 0
        self.backtracks = []
        self.frozen = 0
        self.slope_errors = []

    def __call__(self, w, gradient, A, target, prior):
        residual = (prior - target).ravel() * WEIGHT
        cost0 = 0.5 * (residual @ residual + RIDGE * (w @ w))
        bins = spectrum(w)
        descent = np.where(BAND, -spectrum(gradient), 0)
        amplitude, direction, radial, phase_rate = components(bins, descent)
        if self.mode == "polar_radial":
            phase_rate = np.zeros_like(phase_rate)
        elif self.mode == "polar_phase":
            radial = np.zeros_like(radial)
        if self.mode == "band_cartesian":
            tangent = causal(descent)

            def trial(step):
                return w + step * tangent
        else:
            tangent = causal(direction * (radial + 1j * amplitude * phase_rate))

            def trial(step):
                angle = step * phase_rate
                if self.phase_policy == "local":
                    angle = np.clip(angle, -MAX_PHASE_STEP, MAX_PHASE_STEP)
                polar = direction * np.maximum(amplitude + step * radial, 0) * np.exp(1j * angle)
                return causal(np.where(BAND, polar, bins))

        def cost(v):
            difference = v - w
            error = residual + A @ difference
            return 0.5 * (error @ error + RIDGE * (v @ v))

        slope = gradient @ tangent
        if len(self.backtracks) in (0, 60):
            h = 1e-7
            fd = (cost(trial(h)) - cost(trial(-h))) / (2 * h)
            self.slope_errors.append(float(abs(fd - slope) / max(abs(fd), abs(slope), 1e-12)))
        curvature = np.linalg.norm(A @ tangent) ** 2 + RIDGE * (tangent @ tangent)
        if slope >= 0 or curvature == 0:
            self.backtracks.append(0)
            self.frozen += 1
            return w.copy(), 0.0
        step = -slope / curvature
        max_rate = np.max(np.abs(phase_rate))
        if self.mode != "band_cartesian" and max_rate * step > MAX_PHASE_STEP:
            self.phase_limited += 1
            if self.phase_policy == "global":
                step = MAX_PHASE_STEP / max_rate

        for n in range(32):
            proposal = project(trial(step), self.cap)
            if cost(proposal) <= cost0 + 1e-14:
                self.backtracks.append(n)
                return proposal, float(step)
            step *= 0.5
        self.frozen += 1
        self.backtracks.append(32)
        return w.copy(), 0.0


def si_sdr(rows):
    power = sum(row["bright_power"] for row in rows)
    target = sum(row["target_power"] for row in rows)
    projection = sum(row["bright_target_cross"] for row in rows) ** 2 / target
    return float(10 * np.log10(projection / (power - projection)))


def benchmark(cap, phase_policy):
    step = calibrated_step(CALIBRATION_SEED, NOMINAL_MULTIPLIER)
    cases = []
    diagnostics = []
    for seed in EVAL_SEEDS:
        callbacks = {mode: BandUpdate(mode, cap, phase_policy) for mode in MODES}
        case = run(cap, NOMINAL_MULTIPLIER, seed=seed, calibration_seed=CALIBRATION_SEED,
                   initial_gain=INITIAL_GAIN, evaluate_holdout=True, base_methods=("theoretical",),
                   precomputed_fixed_step=step, extra_updates=callbacks)
        diagnostics.append({mode: {"slope_relative_errors": callback.slope_errors,
                                   "backtracks": sum(callback.backtracks),
                                   "initial_phase_limited_blocks": callback.phase_limited,
                                   "rejected_or_stationary_blocks": callback.frozen}
                            for mode, callback in callbacks.items()})
        cases.append(case)
    summary = summarize(cases)
    for mode, values in summary["methods"].items():
        assert values["loss_increases"] == 0
        values["mean_tail_si_sdr_db"] = float(np.mean([si_sdr(c["blocks"][mode][-10:]) for c in cases]))
    return {"phase_policy": phase_policy, "phase_floor": PHASE_FLOOR, "phase_step_limit_rad": MAX_PHASE_STEP,
            "frequency_band_hz": [100, 1000], "diagnostics": diagnostics,
            "summary": summary, "runs": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain-cap", type=float, required=True)
    parser.add_argument("--phase-policy", choices=("global", "local"), default="global")
    args = parser.parse_args()
    if not np.isfinite(args.gain_cap) or args.gain_cap < INITIAL_GAIN:
        parser.error("Gain cap must be finite and at least the initial gain")
    result = benchmark(args.gain_cap, args.phase_policy)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("diagnostics", "summary")},
                     indent=2, allow_nan=False))
