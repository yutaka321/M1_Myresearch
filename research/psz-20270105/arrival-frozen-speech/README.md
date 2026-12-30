# Frozen arrival reserve on a different development take
2026-12-31 00:00 JST. The only experimental change relative to the reserve design data is the speech take: two previously used development speakers, new part 33 (takes beginning at 43; no clip-hash overlap with archived source manifests). Not new people, a final holdout, or real-room data. The reserve guard is unchanged from [arrival-reserve](../arrival-reserve/README.md); baseline [interval method](../interior-echo-interval/README.md). Same original speech, reference, clipping rules, cap rule and per-block allocations across methods within each volume. Each stream lasts 7.68 s at native 8 kHz. Move at 1.92 s, 32 ms per block, 1 ms single reflection -0.125, bounded simulated sensor noise; seeds 827/828. Direct-only does not add drive scaling. The other arms use only past control-point observations to constrain the reflection strength. Reserve additionally includes the next-block tail of current emission at current geometry with no new drive or future credit. No future target, movement time or held microphone enters the guard.

Predeclared comparison: reserve vs interval, lower actual cumulative overrun count (or retain zero), with no decrease in held-point mean PESQ or BSS Eval SDR at either volume. No tuning or excluded trajectories. Below: counts per 480 blocks, true cumulative dark balance below -1e-13; quality averages over held microphones and both development speakers.

| Volume | Arm | Overruns | Additional scaling | PESQ NB | SDR (dB) |
|---|---|---:|---:|---:|---:|
| Normal | Direct | 1 | 0 | 3.517 | 10.571 |
| Normal | Interval | 0 | 2 | 3.509 | 10.558 |
| Normal | Reserve | 0 | 6 | 3.503 | 10.438 |
| Quiet | Direct | 194 | 0 | 2.450 | 7.459 |
| Quiet | Interval | 39 | 214 | 2.284 | 7.244 |
| Quiet | Reserve | 0 | 142 | 2.571 | 7.574 |

![Overruns and extra scaling by condition](results/comparison.svg)

The quiet tradeoff reproduces on distinct recordings at the same geometry and negative reflection. Normal SDR falls by 0.120 dB with a small PESQ decrease, so the joint criterion fails. No claim about audibility, occurrence probability, new speakers, unknown delays, room-wide leakage or superiority to Zhao2022. Next prioritize a matched Zhao2022 comparison on development data with identical reference, plant, evaluation sites, and explicit differences in controller information/constraints. If not feasible, document precisely which parts are not comparable; 16 kHz remains unmeasured. Do not use final speakers to change the method.

Reproduce from this directory: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run.py /path/to/pinned-FSDD fresh-results. Corpus pinned to 26eb9aaf76e81b692f806f9140c2d2777410d7a1, Python 3.12, NumPy 2.3.5, SciPy 1.17.0, PESQ 0.0.4, mir_eval 0.8.2. Compare numeric files except runtime. verify.py independently reaggregates block/quality results and draws the figure. Frozen source tree d0fd9e80bd3168d939e53e8611d7eb93faf4a9b5; attempt 1 from 00:04:09.466 to 00:05:03.662 JST, exit 0, stderr empty. Only aggregate technical outputs, clip hashes and reproduction code are included.
