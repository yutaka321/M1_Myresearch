"""Compare projected updates on causal block FIR control with a known plant."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfilt

FS, BLOCK, TAPS, SPEAKERS, MICS = 4000, 128, 128, 10, 8
SEED, BLOCKS, CHANGE = 20261211, 120, 60
ALPHA, RIDGE = 2.5, 1e-4
METHODS = ("fixed", "legacy_scale_proxy", "theoretical")


def plant(shift):
    a = 2 * np.pi * np.arange(SPEAKERS) / SPEAKERS
    speakers = np.column_stack((5 + 2 * np.cos(a), 4 + 2 * np.sin(a)))
    a = 2 * np.pi * np.arange(MICS) / MICS
    ring = 0.2 * np.column_stack((np.cos(a), np.sin(a)))
    mics = np.vstack((ring + [4.6, 4.5 + shift], ring + [5.4, 4.5 + shift]))
    distance = np.linalg.norm(mics[:, None] - speakers, axis=2)
    delay = distance * FS / 343
    whole = delay.astype(int)
    fraction = delay - whole
    return ((whole, (1 - fraction) / (4 * np.pi * distance)),
            (whole + 1, fraction / (4 * np.pi * distance)))


def project(w, cap):
    # Per-speaker Euclidean projection onto an l1 ball; bounds |W(e^jw)| everywhere.
    w = w.reshape(SPEAKERS, TAPS)
    abs_w = np.abs(w)
    for s in np.flatnonzero(abs_w.sum(axis=1) > cap):
        ordered = np.sort(abs_w[s])[::-1]
        excess = (np.cumsum(ordered) - cap) / np.arange(1, TAPS + 1)
        cutoff = excess[ordered > excess][-1]
        w[s] = np.sign(w[s]) * np.maximum(abs_w[s] - cutoff, 0)
    return w.ravel()


def prepare():
    rng = np.random.default_rng(SEED)
    source = sosfilt(butter(6, [100, 1000], fs=FS, btype="bandpass", output="sos"),
                     rng.standard_normal(BLOCKS * BLOCK))
    windows = sliding_window_view(np.pad(source, (TAPS - 1, 0)), TAPS)[:, ::-1]
    plants = [plant(0), plant(0.28)]
    times = np.arange(BLOCK)[None, None, :]
    for b in range(BLOCKS):
        start = b * BLOCK
        rows = np.zeros((2 * MICS, SPEAKERS, BLOCK, TAPS))
        target = np.zeros((2 * MICS, BLOCK))
        paths = []
        for delay, h in plants[b >= CHANGE]:
            relative = times - delay[..., None]
            index = start + relative
            rows += (h[..., None, None] * windows[np.maximum(index, 0)]
                     * (relative >= 0)[..., None])
            target[:MICS] += (h[:MICS, 5, None] * source[np.maximum(index[:MICS, 5], 0)]
                              * (index[:MICS, 5] >= 0))
            paths.append((relative, index, h))
        yield start, rows.transpose(0, 2, 1, 3).reshape(2 * MICS * BLOCK, -1), target, paths, windows


def proxy_scale(residual, target, output):
    level = np.mean(np.abs(target[:MICS])) + 1e-12
    balance = (np.mean(np.abs(residual[:MICS])) + ALPHA * np.mean(np.abs(residual[MICS:])))
    alignment = balance / ((1 + ALPHA) * level)
    ac = 10 * np.log10((np.mean(output[:MICS] ** 2) + 1e-15) /
                       (np.mean(output[MICS:] ** 2) + 1e-15))
    blend = 1 / (1 + np.exp(-np.clip((ac - 4.5) / 0.5, -60, 60)))
    return np.clip((0.3 + 4.5 * (alignment - 0.02)) * (1 - blend) + 0.5 * blend, 0.8, 5)


def run(cap, fixed_multiplier):
    weights = {m: np.zeros(SPEAKERS * TAPS) for m in METHODS}
    emitted = {m: np.zeros((SPEAKERS, BLOCKS * BLOCK)) for m in METHODS}
    records = {m: [] for m in METHODS}
    timing = dict.fromkeys(METHODS, 0.0)
    zone_weight = np.repeat(np.repeat([1, np.sqrt(ALPHA)], MICS), BLOCK)
    taps = np.arange(SPEAKERS)[None, :, None]
    rng = np.random.default_rng(SEED + 1)
    grad_errors = []
    stream_error = 0.0
    probe = project(np.full(SPEAKERS * TAPS, cap), cap).reshape(SPEAKERS, TAPS)
    assert np.allclose(np.sum(np.abs(probe), axis=1), cap)
    # Use the same precomputed step in every block of the fixed comparator.
    max_trace = max(np.linalg.norm(matrix * zone_weight[:, None] /
                                  np.sqrt(BLOCK * 2 * MICS), "fro") ** 2
                    for _, matrix, _, _, _ in prepare())
    fixed_step = fixed_multiplier / (max_trace + RIDGE)
    for start, matrix, target, paths, windows in prepare():
        A = matrix * (zone_weight / np.sqrt(BLOCK * 2 * MICS))[:, None]
        for method in METHODS:
            begin = perf_counter()
            w, history = weights[method], emitted[method]
            offset = np.zeros_like(target)
            for rel, idx, h in paths:
                offset += np.sum(h[..., None] * history[taps, np.maximum(idx, 0)]
                                 * (rel < 0) * (idx >= 0), axis=1)
            b = (target - offset).ravel() * zone_weight / np.sqrt(BLOCK * 2 * MICS)

            def loss(v):
                err = A @ v - b
                return 0.5 * (err @ err + RIDGE * (v @ v))

            residual = A @ w - b
            gradient = A.T @ residual + RIDGE * w
            before = 0.5 * (residual @ residual + RIDGE * (w @ w))
            prior = (matrix @ w).reshape(target.shape) + offset
            step = fixed_step
            rejects = 0
            if method == "legacy_scale_proxy":
                step *= proxy_scale(prior - target, target, prior)
            if method == "theoretical":
                ag = A @ gradient
                norm = gradient @ gradient
                if norm:
                    step = norm / (ag @ ag + RIDGE * norm)
                if start in (0, CHANGE * BLOCK):
                    direction = rng.standard_normal(w.size)
                    direction /= np.linalg.norm(direction)
                    fd = (loss(w + 1e-5 * direction) - loss(w - 1e-5 * direction)) / 2e-5
                    grad_errors.append(abs(fd - gradient @ direction) /
                                       max(abs(fd), abs(gradient @ direction), 1e-12))
            candidate = project(w - step * gradient, cap)
            after = loss(candidate)
            if method == "theoretical":
                while after > before - 0.25 * np.sum((candidate - w) ** 2) / step + 1e-14:
                    if rejects >= 40:
                        raise RuntimeError("Projected line search failed")
                    step *= 0.5
                    rejects += 1
                    candidate = project(w - step * gradient, cap)
                    after = loss(candidate)
            weights[method] = candidate
            history[:, start:start + BLOCK] = candidate.reshape(SPEAKERS, TAPS) @ windows[start:start + BLOCK].T
            output = np.zeros_like(target)
            for _, idx, h in paths:
                output += np.sum(h[..., None] * history[taps, np.maximum(idx, 0)] * (idx >= 0), axis=1)
            predicted = (matrix @ candidate).reshape(target.shape) + offset
            stream_error = max(stream_error, float(np.max(np.abs(output - predicted))))
            bright, dark = np.split(output, 2)
            desired = target[:MICS]
            bz = np.mean(bright ** 2)
            dz = np.mean(dark ** 2)
            nmse = np.mean((bright - desired) ** 2) / np.mean(desired ** 2)
            l1 = np.max(np.sum(np.abs(candidate.reshape(SPEAKERS, TAPS)), axis=1))
            peak = np.max(np.abs(np.fft.rfft(candidate.reshape(SPEAKERS, TAPS), n=4096)))
            timing[method] += perf_counter() - begin
            records[method].append(dict(ac_db=float(10 * np.log10((bz + 1e-15) / (dz + 1e-15))),
                                        bz_nmse=float(nmse), dz_power=float(dz), peak_gain=float(peak),
                                        l1_bound=float(l1), step=float(step), loss_before=float(before),
                                        loss_after=float(after), backtracks=rejects))
    assert max(grad_errors) < 1e-5 and stream_error < 1e-12
    assert all(r["l1_bound"] <= cap + 1e-12 for rows in records.values() for r in rows)
    assert all(r["loss_after"] <= r["loss_before"] + 1e-13 for r in records["theoretical"])
    return {"settings": dict(fs=FS, block=BLOCK, taps=TAPS, speakers=SPEAKERS, microphones_per_zone=MICS,
                             seed=SEED, blocks=BLOCKS, change_block=CHANGE, shift_m=0.28,
                             alpha=ALPHA, ridge=RIDGE, gain_cap=cap, fixed_step=fixed_step,
                             fixed_multiplier=fixed_multiplier),
            "gradient_relative_errors": grad_errors, "stream_max_abs_error": stream_error,
            "method_elapsed_seconds": timing, "blocks": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain-cap", type=float, default=2.0)
    parser.add_argument("--fixed-multiplier", type=float, default=16.0)
    args = parser.parse_args()
    if not all(np.isfinite(value) and value > 0
               for value in (args.gain_cap, args.fixed_multiplier)):
        parser.error("Gain cap and fixed multiplier must be positive and finite")
    args.output.write_text(json.dumps(run(args.gain_cap, args.fixed_multiplier),
                                      indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Completed 120 blocks for three methods")
