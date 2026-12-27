# Early-reflection omission audit — 2026-12-28 06:00 JST

The physical plant is direct sound plus one synthetic coherent echo (extra 8 samples at 8 kHz, linear amplitude +0.25 relative to nominal direct paths). The two controllers either model it exactly or omit it. Both use the same fixed **dry** target, input, movement, nominal gain, reference budgets and net-descent correction. Matched means model-matched, not necessarily feasible. This controlled echo is not a measured room or a statistical room model.

Development only: two speakers × two fixed spoken-digit sequences × two levels, 3.84 s each, movement at 1.92 s. No final speakers; no audio or personal filenames here. The source helper checks the externally supplied fixed speech checkout and the script checks source and reference hashes against the archive. Random seed 827 is only for independent verification of echo delay across block boundaries. No random tuning. Decision criterion, set before execution: zero model misses plus no decrease in held-out PESQ NB and BSS Eval SDR at either volume. Outcomes do not meet it.

| Level | Modeled / physical / missed cumulative overruns, matched | Same, reflection omitted | Held PESQ NB, matched → omitted | Held BSS Eval SDR (dB) |
|---|---|---|---|---|
| Normal (down) | 8 / 8 / 0 | 1 / 9 / 8 | 3.352 → 3.310 | 10.851 → 10.343 |
| Quiet | 6 / 6 / 0 | 4 / 7 / 4 | 2.699 → 2.938 | 8.555 → 8.830 |

Every group has 480 dependent blocks. A miss is a true remaining budget below -1e-13 while estimated remaining budget is at least -1e-13. Counts are not probabilities. Reserve threshold is not a physical exposure limit. Gain error from the earlier separate experiment is absent; no new method adopted.

## Reproduce
Start with the parent revision and the archive dependencies in the same checkout; use an empty output path. Supply the existing local FSDD checkout pinned to 26eb9aaf76e81b692f806f9140c2d2777410d7a1. Use Python, NumPy 2.3.5, SciPy 1.17.0, PESQ 0.0.4, mir_eval 0.8.2, pystoi 0.4.1. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1. Run `python run.py <FSDD-checkout> <empty-output-directory>`. The included verify_figure.py operates on results/, regenerates the SVG, and independently checks all group counts and means. SHA256SUMS covers numerical tables, figure, README and both scripts. Timings vary by machine.

