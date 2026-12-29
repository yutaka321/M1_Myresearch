# Phase-aware endpoint guard for one uncertain early echo
Simulation only, 2026-12-29 noon JST. Keep the original input, target and shadow allocations from the [archived direct-predictor control](../long-onset-audit/README.md). The dry adaptive update and earned-loss bright correction form a proposed drive. For each current 32 ms block and each signed delayed-path endpoint (known 1 ms echo, unknown fixed amplitude in [-0.25,0.25]), retain past physical drive and evaluate its cumulative dark energy. Each candidate block cost is A t² + 2 H t + C for radial drive scale t; intersect both endpoint sublevel intervals and [0,1]. Choose the largest feasible t. When empty, choose zero as a fallback, not as a feasibility guarantee. Apply t to the current coefficients and drive before saving history, with no change to previous radiation. Convexity in echo amplitude makes an endpoint maximum sufficient in this restricted fixed-amplitude model. No future audio, movement time, measured truth or held points used in the guard. The nominal controller remains direct-path only; the guard knows the current geometry, delay and magnitude bound, not the actual sign. The simulated truth is +0.25 (an endpoint). This is not a room-robustness guarantee.

| Level (480 blocks each) | True overrun direct → guarded | Missed direct → guarded | Guard’s full-drive warnings / unnecessary at +0.25 | Scaled blocks | No exact feasible intersection |
|---|---:|---:|---:|---:|---:|
| Normal | 2 → 0 | 2 → 0 | 196 / 195 | 205 | 44 |
| Quiet | 9 → 0 | 6 → 0 | 428 / 421 | 465 | 112 |

Unused bright-point quality, pairwise means of two development streams:

| Level | PESQ-NB | BSS Eval SDR, dB | SI-SDR, dB | AC, dB |
|---|---:|---:|---:|---:|
| Normal | 3.419 → 2.836 | 10.426 → 9.359 | 3.806 → 3.432 | 8.397 → 8.309 |
| Quiet | 2.336 → 2.078 | 7.192 → 6.658 | 2.021 → 1.755 | 8.331 → 8.136 |

![Counts](results/comparison.svg)

The negative endpoint often drives suppression even when the simulated positive endpoint would fit. Warning counts use remaining balance < -1e-13; scaling counts use t < 1-1e-10; the solver uses exact computed feasibility, so counts need not match. Among empty intersections, zero drive still violated the opposite endpoint beyond tolerance in 32 normal and 74 quiet blocks; other nominally empty cases may be roundoff-sized. Old sound cannot be stopped retroactively. “Unnecessary” is a one-block counterfactual at the *guarded* pre-block state, not a full unguarded trajectory. Four new trajectories, no held-out speaker tuning. Two clip-free 7.68 s development streams per level, 8 evaluation points each. Mean measured control time (seconds per trajectory, not machine-independent): normal .211→.263, quiet .239→.269. This guard is not adopted. Next test if a sign estimate obtained from independent past observations reduces false intervention without future or evaluator information; a known-sign oracle alone is not evidence for deployability.

## Reproduce
Previous tree a0162416ac1e87d067c99d7486a2964bbeb5ae13; unchanged 8 kHz, 10-speaker 2 m ring, movement at 1.92 s, 8 control/8 held points per zone, FSDD license and pinned dependency versions in [long-onset audit](../long-onset-audit/README.md) and [startup crossing](../onset-credit-cross/README.md). Same two original part-32 streams, no fade change or monitor credit. Deterministic simulation, path sanity-check seed 827. Target and source digests matched in both arms, all clip counts zero, each quality measure scored all 8 pairs. BSS Eval with 512 taps, no permutation, not SI-SDR. Copy to a fresh directory without output; set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1, run python run.py <pinned-FSDD> results, then python verify.py. Archived blocks are gzip-compressed losslessly (gzip -n); verifier accepts either CSV or CSV.GZ. Archived baseline not rerun. Validate saved files with sha256sum -c SHA256SUMS.

First attempt stopped at metric assembly (column name collision); changed only the new log field's name. Attempt 2 simulation 12:06:36.182–12:06:49.437 JST, exit 0, stderr empty. Existing simulator emitted a diagnostic about a near-silent held point, below its silence floor, without removing samples. Full verification included the independently rendered physical energy versus endpoint predictor for 960 blocks, per-point output/target alignment, output cap and gain limit. No speech redistributed.
