"""Apply the legacy polar rule to the exact causal gradient and common FIR constraint."""

import argparse
import ast
import json
from pathlib import Path

import numpy as np

from compare import BLOCK, CHANGE, FS, MICS, SPEAKERS, TAPS, run

FFT_SIZE = 2 * TAPS
INITIAL_GAIN = 0.10
CALIBRATION_SEED = 20261219
EVAL_SEEDS = (20261211, 20261221, 20261231)


def optuna_parameters():
    original = Path(__file__).resolve().parents[2] / "1123_スピーカー真円形_optuna.py"
    syntax = ast.parse(original.read_text(encoding="utf-8"))
    return next(ast.literal_eval(node.value) for node in ast.walk(syntax)
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "known_params"
                        for target in node.targets))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def spectral_power(operator):
    """Sum weighted FIR design power along cosine and sine directions."""
    response = np.fft.rfft(operator.reshape(-1, SPEAKERS, TAPS), n=FFT_SIZE)
    return np.sum(response.real ** 2 + response.imag ** 2, axis=(0, 1)) / TAPS


class PolarUpdate:
    """Legacy amplitude/phase equations with a true FIR-gradient interface."""

    def __init__(self, parameters, *, step_scale=1.0, power_function=spectral_power):
        self.p = parameters
        self.step_scale = step_scale
        self.spectral_power = power_function
        freq = np.fft.rfftfreq(FFT_SIZE, 1 / FS)
        self.band = (freq >= 100) & (freq <= 1000)
        self.nominal = np.linspace(parameters["mu_amplitude_low"],
                                   parameters["mu_amplitude_high"], np.count_nonzero(self.band))
        self.ratios = []
        self.phase_ratio = parameters["phase_ratio_initial"]
        self.amp = self.nominal.copy()
        self.power = np.zeros(FFT_SIZE // 2 + 1)
        self.period = max(1, int(0.1 * FS / BLOCK))

    def __call__(self, weights, gradient, operator, target, output):
        p = self.p
        if len(self.ratios) and len(self.ratios) % self.period == 0:
            bright_ratio, dark_ratio, _ = np.mean(self.ratios[-self.period:], axis=0)
            ac = self.ratios[-1][2]
            alignment = (bright_ratio + p["alpha"] * dark_ratio) / (1 + p["alpha"])
            scale_start = 0.3 + p["alignment_sensitivity"] * (alignment - p["target_alignment_ratio"])
            blend = sigmoid((ac - p["scale_factor_ac_center"]) / p["scale_factor_ac_width"])
            scale = np.clip(scale_start * (1 - blend) + p["converged_scale_target"] * blend,
                            p["scale_factor_min"], p["scale_factor_max"])
            self.amp = np.clip(self.nominal * scale,
                               p["mu_amplitude_high"] * p["scale_factor_min"],
                               p["mu_amplitude_low"] * p["scale_factor_max"])
            phase_blend = sigmoid((ac - p["phase_ratio_ac_center"]) / p["phase_ratio_ac_width"])
            phase_target = (p["phase_ratio_initial"] * (1 - phase_blend)
                            + p["phase_ratio_converged"] * phase_blend)
            smooth = p["phase_ratio_smoothing"]
            self.phase_ratio = smooth * self.phase_ratio + (1 - smooth) * phase_target

        bright, dark = (np.sum(part ** 2) for part in np.split(output, 2))
        floor = 1e-12
        self.ratios.append((bright / max(np.sum(target[:MICS] ** 2), floor),
                            dark / max(bright, floor),
                            float(10 * np.log10((bright + floor) / (dark + floor)))))
        power = self.spectral_power(operator)
        forgetting = p["forgetting_factor"]
        self.power = forgetting * self.power + (1 - forgetting) * power
        multiplier = self.step_scale * self.amp / (1e-5 + self.power[self.band])

        spectrum = np.fft.rfft(weights.reshape(SPEAKERS, TAPS), n=FFT_SIZE)
        descent = -np.fft.rfft(gradient.reshape(SPEAKERS, TAPS), n=FFT_SIZE)
        in_band = spectrum[:, self.band]
        amplitude = np.abs(in_band)
        phase = np.angle(in_band)
        direction = in_band / (amplitude + floor)
        rotated = descent[:, self.band] * direction.conj()
        amplitude = np.clip(amplitude + multiplier * rotated.real, floor, p["max_gain"])
        phase += multiplier * self.phase_ratio * rotated.imag
        spectrum[:, self.band] = amplitude * np.exp(1j * phase)
        # irfft imposes conjugate symmetry. Discard taps outside the causal interval.
        proposal = np.fft.irfft(spectrum, n=FFT_SIZE)[:, :TAPS].ravel()
        return proposal, float(np.mean(multiplier))


def summarize(results):
    summaries = {}
    for method in results[0]["blocks"]:
        samples = [result["blocks"][method][-10:] for result in results]
        flat = [row for sample in samples for row in sample]
        summary = {key: float(np.mean([row[key] for row in flat]))
                   for key in ("ac_db", "bz_nmse", "dz_power",
                               "holdout_ac_db", "holdout_bz_nmse", "holdout_dz_power")}
        summary["gain_max"] = max(row["peak_gain"] for result in results
                                  for row in result["blocks"][method])
        cap = results[0]["settings"]["gain_cap"]
        summary["active_gain_blocks"] = sum(row["l1_bound"] >= cap - 1e-12
                                            for result in results for row in result["blocks"][method])
        summary["loss_increases"] = sum(row["loss_after"] > row["loss_before"] + 1e-13
                                        for result in results for row in result["blocks"][method])
        summary["recovery_seconds"] = [
            next(((i + 5 - CHANGE) * BLOCK / FS for i in range(CHANGE, len(trace) - 4)
                  if all(row["ac_db"] >= 8 and row["bz_nmse"] <= 0.35 for row in trace[i:i + 5])),
                 None)
            for trace in (result["blocks"][method] for result in results)
        ]
        summary["method_elapsed_seconds"] = [result["method_elapsed_seconds"][method]
                                             for result in results]
        summaries[method] = summary

    # Apply one frozen scalar per method to match the lowest of the measured DZ powers.
    # Using the same scalar on both zones leaves AC unchanged and exposes level tradeoffs.
    common_dz = min(summary["dz_power"] for summary in summaries.values())
    for method, summary in summaries.items():
        factor = np.sqrt(common_dz / summary["dz_power"])
        samples = [result["blocks"][method][-10:] for result in results]
        summary["matched_dz_scale"] = float(factor)
        summary["matched_dz_bz_nmse"] = float(np.mean([
            (factor**2 * row["bright_power"] - 2 * factor * row["bright_target_cross"]
             + row["target_power"]) / row["target_power"]
            for sample in samples for row in sample
        ]))
    return {"methods": summaries, "matched_dz_power": common_dz}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain-cap", type=float, default=2.0)
    args = parser.parse_args()
    if not np.isfinite(args.gain_cap) or args.gain_cap < INITIAL_GAIN:
        parser.error("Gain cap must be finite and at least the initial gain")
    parameters = optuna_parameters()
    results = [
        run(args.gain_cap, 16.0, seed=seed, calibration_seed=CALIBRATION_SEED,
            initial_gain=INITIAL_GAIN, evaluate_holdout=True,
            extra_updates={"polar_vss_adapted": PolarUpdate(parameters)})
        for seed in EVAL_SEEDS
    ]
    summary = summarize(results)
    args.output.write_text(json.dumps({"optuna_reference_parameters": parameters,
                                       "summary": summary, "runs": results},
                                      separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
