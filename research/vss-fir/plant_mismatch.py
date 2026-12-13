"""Measure projected VSS when its plant model omits a known wall reflection."""

import argparse
import gzip
import json
from functools import partial
from itertools import chain
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

import compare
from compare import ALPHA, BLOCK, BLOCKS, CHANGE, FS, MICS, RIDGE, SPEAKERS, TAPS
from polar_ablation import si_sdr
from polar_benchmark import INITIAL_GAIN
from reflection_sensitivity import REFLECTION, wall_plant
from replicate_week import NEW_SEEDS

MODES = ("matched", "direct_only", "residual_corrected")
SPEAKER_INDEX = np.arange(SPEAKERS)[None, :, None]
WEIGHT = np.repeat(np.repeat([1, np.sqrt(ALPHA)], MICS), BLOCK) / np.sqrt(BLOCK * 2 * MICS)
TOLERANCE = 1e-13


def microphone_pressure(paths, history, *, past_only=False):
    pressure = np.zeros((2 * MICS, BLOCK))
    for relative, index, gain in paths:
        valid = index >= 0
        if past_only:
            valid &= relative < 0
        pressure += np.sum(gain[..., None] * history[SPEAKER_INDEX, np.maximum(index, 0)] * valid, axis=1)
    return pressure


def loss(operator, target, weights):
    residual = operator @ weights - target
    return 0.5 * (residual @ residual + RIDGE * (weights @ weights))


def update(operator, target, weights, cap):
    gradient = operator.T @ (operator @ weights - target) + RIDGE * weights
    norm = gradient @ gradient
    before = loss(operator, target, weights)
    if norm == 0:
        return weights, before, before, 0.0, 0
    response = operator @ gradient
    step = norm / (response @ response + RIDGE * norm)
    for backtracks in range(41):
        candidate = compare.project(weights - step * gradient, cap)
        after = loss(operator, target, candidate)
        if after <= before - 0.25 * np.sum((candidate - weights) ** 2) / step + 1e-14:
            return candidate, before, after, step, backtracks
        step *= 0.5
    raise RuntimeError("Projected line search failed")


def held_geometry(start, windows, reflected_plant):
    shift = 0.28 if start >= CHANGE * BLOCK else 0.0
    times = np.arange(BLOCK)[None, None, :]
    paths = []
    reference = np.zeros((MICS, BLOCK))
    for delays, gain in reflected_plant(shift, np.pi / MICS):
        relative = times - delays[..., None]
        index = start + relative
        paths.append((relative, index, gain))
        reference += (gain[:MICS, 5, None] * (index[:MICS, 5] >= 0)
                      * windows[np.maximum(index[:MICS, 5], 0), 0])
    return paths, reference


def metrics(output, reference):
    bright, dark = np.split(output, 2)
    bz = np.mean(bright ** 2)
    dz = np.mean(dark ** 2)
    power = np.mean(reference ** 2)
    return {
        "ac_db": float(10 * np.log10((bz + 1e-15) / (dz + 1e-15))),
        "bz_nmse": float(np.mean((bright - reference) ** 2) / power),
        "dz_power": float(dz),
        "bright_power": float(bz),
        "target_power": float(power),
        "bright_target_cross": float(np.mean(bright * reference)),
    }


def evaluate(seed, caps, reflected_plant):
    states = {}
    for cap in caps:
        for mode in MODES:
            w = np.zeros((SPEAKERS, TAPS))
            w[:, 0] = INITIAL_GAIN
            states[cap, mode] = (w.ravel(), np.zeros((SPEAKERS, BLOCK * BLOCKS)), [])

    # Create each generator under its own plant selection. Advancing it once pins
    # the pre/post path arrays inside that generator, without changing compare.py.
    direct = compare.prepare(seed)
    first_direct = next(direct)
    truth = compare.prepare(seed)
    with patch.object(compare, "plant", reflected_plant):
        first_truth = next(truth)

    paired = zip(chain((first_direct,), direct), chain((first_truth,), truth), strict=True)
    for (start, direct_matrix, _, direct_paths, _), (t, matrix, target, paths, windows) in paired:
        assert start == t
        true_operator = matrix * WEIGHT[:, None]
        direct_operator = direct_matrix * WEIGHT[:, None]
        held_paths, held_target = held_geometry(start, windows, reflected_plant)
        for (cap, mode), (w, history, trace) in states.items():
            true_offset = microphone_pressure(paths, history, past_only=True)
            b_true = (target - true_offset).ravel() * WEIGHT
            if mode == "matched":
                operator, b = true_operator, b_true
            elif mode == "direct_only":
                operator = direct_operator
                offset = microphone_pressure(direct_paths, history, past_only=True)
                b = (target - offset).ravel() * WEIGHT
            else:
                # Anchor the prediction at the true pressure under the current
                # coefficients, then predict coefficient changes with direct sound.
                operator = direct_operator
                b = b_true + (operator - true_operator) @ w

            candidate, before, after, step, backtracks = update(operator, b, w, cap)
            true_before = loss(true_operator, b_true, w)
            true_after = loss(true_operator, b_true, candidate)
            fir = candidate.reshape(SPEAKERS, TAPS)
            history[:, start:start + BLOCK] = fir @ windows[start:start + BLOCK].T
            output = microphone_pressure(paths, history)
            stream_error = np.max(np.abs(output - (matrix @ candidate).reshape(target.shape) - true_offset))
            l1 = np.max(np.sum(np.abs(fir), axis=1))
            assert stream_error < 1e-12 and l1 <= cap + 1e-12 and after <= before + TOLERANCE
            if mode == "residual_corrected":
                np.testing.assert_allclose(before, true_before, rtol=1e-12, atol=1e-15)
            holdout = metrics(microphone_pressure(held_paths, history), held_target)
            trace.append({
                **metrics(output, target[:MICS]),
                **{f"holdout_{key}": holdout[key] for key in ("ac_db", "bz_nmse", "dz_power")},
                "peak_gain": float(np.max(np.abs(np.fft.rfft(fir, n=4096)))),
                "l1_bound": float(l1), "step": float(step), "backtracks": backtracks,
                "model_before": float(before), "model_after": float(after),
                "true_before": float(true_before), "true_after": float(true_after),
                "stream_max_abs_error": float(stream_error),
            })
            states[cap, mode] = candidate, history, trace
    return {(cap, mode): trace for (cap, mode), (_, _, trace) in states.items()}


def summarize(trace):
    tail = trace[-10:]
    keys = ("holdout_ac_db", "holdout_bz_nmse", "holdout_dz_power")
    increases = [i for i, row in enumerate(trace) if row["true_after"] > row["true_before"] + TOLERANCE]
    recovery = next(((i + 5 - CHANGE) * BLOCK / FS for i in range(CHANGE, len(trace) - 4)
                     if all(row["ac_db"] >= 8 and row["bz_nmse"] <= 0.35 for row in trace[i:i + 5])), None)
    return {
        **{key: float(np.mean([row[key] for row in tail])) for key in keys},
        "control_si_sdr_db": si_sdr(tail), "true_increases": len(increases),
        "true_increases_after_move": sum(i >= CHANGE for i in increases),
        "model_increases": sum(row["model_after"] > row["model_before"] + TOLERANCE for row in trace),
        "largest_true_increase": max(0.0, max(row["true_after"] - row["true_before"] for row in trace)),
        "maximum_gain": max(row["peak_gain"] for row in trace), "recovery_seconds": recovery,
    }


def run(archive, coefficient):
    caps = tuple(c["gain_cap"] for c in archive["conditions"])
    assert tuple(archive["seeds"]) == NEW_SEEDS and archive["reflection_pressure_coefficient"] == REFLECTION
    reflected_plant = partial(wall_plant, coefficient=coefficient)
    cases = []
    for index, seed in enumerate(NEW_SEEDS):
        traces = evaluate(seed, caps, reflected_plant)
        for condition in archive["conditions"]:
            cap = condition["gain_cap"]
            if coefficient == REFLECTION:
                expected = condition["reflection_traces"][index]["blocks"]["theoretical"]
                for old, new in zip(expected, traces[cap, "matched"], strict=True):
                    fields = {key: key for key in ("ac_db", "bz_nmse", "dz_power", "holdout_ac_db",
                                                   "holdout_bz_nmse", "holdout_dz_power", "peak_gain", "step")}
                    fields.update(loss_before="true_before", loss_after="true_after")
                    np.testing.assert_allclose([old[k] for k in fields], [new[k] for k in fields.values()],
                                               rtol=1e-10, atol=1e-14)
                    assert old["backtracks"] == new["backtracks"]
            modes = {mode: {"summary": summarize(traces[cap, mode]), "blocks": traces[cap, mode]}
                     for mode in MODES}
            cases.append({"gain_cap": cap, "seed": seed, "modes": modes})
    return {"cases": cases, "reflection_pressure_coefficient": coefficient,
            "true_loss_tolerance": TOLERANCE, "wall": "y=0 m",
            "settings": {key: archive["conditions"][0]["reflection_traces"][0]["settings"][key]
                         for key in ("fs", "block", "blocks", "change_block", "shift_m", "taps",
                                     "speakers", "microphones_per_zone", "alpha", "ridge", "initial_gain")}}


def plot(result, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    fig.suptitle(f"Wall pressure reflection coefficient {result['reflection_pressure_coefficient']:g}")
    labels = ("Matched", "Direct only", "Residual corrected")
    for cap, (left, right) in zip((2.0, 0.25), axes, strict=True):
        cases = [case for case in result["cases"] if case["gain_cap"] == cap]
        x = np.arange(len(cases))
        for i, (mode, label) in enumerate(zip(MODES, labels, strict=True)):
            scores = [case["modes"][mode]["summary"] for case in cases]
            left.bar(x + (i - 1) * .24, [s["true_increases"] for s in scores], .24, label=label)
            right.plot(x, [s["holdout_bz_nmse"] for s in scores], "o-", label=label)
        for axis in (left, right):
            axis.set_xticks(x, [str(case["seed"])[-2:] for case in cases])
            axis.set(xlabel="Input seed (last two digits)", title=f"Gain limit {cap:g}")
            axis.grid(alpha=.2)
        left.set_ylabel("True loss increases / 120 blocks")
        right.set_ylabel("Unused microphones: BZ NMSE")
    axes[0, 0].legend()
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "plant-mismatch"}):
        fig.savefig(output, metadata={"Date": None})
    plt.close(fig)
    output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("--reflection-coefficient", type=float, default=REFLECTION)
    args = parser.parse_args()
    if not 0 <= args.reflection_coefficient <= 1:
        parser.error("Reflection coefficient must be between 0 and 1")
    result = run(json.loads(gzip.decompress(args.archive.read_bytes())), args.reflection_coefficient)
    plot(result, args.figure)
    args.trace.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":"), allow_nan=False).encode(),
                                        mtime=0))
    print(json.dumps([{**case, "modes": {k: v["summary"] for k, v in case["modes"].items()}}
                      for case in result["cases"]], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
