# Budgeting for the arrival of an already committed acoustic tail
2026-12-30 18:00 JST, development simulation, attempt 1, clean base tree 99f14ff813b58243482b889d6995eb33c4a22b1f. The previous negative-echo diagnostic found 11 starts where no radial scaling of that block could avoid the overrun. Test a one-block provision: before emitting a block, retain enough budget for its delayed energy at the current control geometry, assuming no new next-block emission. No future target, movement information, future allowance or held microphones are supplied to this guard. It does not alter the physical cumulative limit. This is a drive scaling guard, not the original adaptive-filter dark correction.

For every endpoint of the previous-observation gain interval, require (||A tu + B past||² + ||B tu||²)/n ≤ available. Here B is the preceding-drive operator evaluated at present geometry, n is the dark microphone-sample count, and 0 ≤ t ≤ 1 is the largest common feasible scale. At the next step record only the true current cost in the audit: the reserved tail is not billed twice. The predicted tail is a zero-next-drive counterfactual, not actual energy after superposition. No future credit is borrowed. Changed geometry, modeling errors and a different geometry in the next block need not satisfy this bound.

Same pinned FSDD development streams, 2 speakers × 2 volumes, 7.68 s, 8 kHz, 32 ms blocks and move at 1.92 s. Single negative echo -0.125, known 1 ms delay, simulated bounded sensor noise ±1e-5, seeds 827/828. [Archived comparisons](../negative-interior-echo/README.md) matched by input/target hashes; only the four new reserve trajectories executed, no final speech or tuning. Per level 480 blocks. Expected: fewer physical overruns without sacrificing held quality. Goal not met across both levels.

| Volume, method | Actual overrun blocks | Extra scaled blocks | Held PESQ NB | Held BSS Eval SDR (dB) |
|---|---:|---:|---:|---:|
| Normal, observed interval | 0 | 2 | 3.518 | 10.448 |
| Normal, with provision | 0 | 5 | 3.517 | 10.323 |
| Quiet, direct-only | 328 | 0 | 2.511 | 7.382 |
| Quiet, fixed endpoints | 0 | 465 | 2.200 | 6.890 |
| Quiet, observed interval | 54 | 330 | 2.309 | 7.172 |
| Quiet, with provision | 0 | 252 | 2.632 | 7.606 |

Quiet improved on average while adhering to the cap in this failure case; normal retained zero observed overrun but lost 0.125 dB SDR vs the unreserved interval method. Not an independent validation: the negative-gain data motivated the repair. Do not infer universal feasibility, auditory perception or real-room safety. Next freeze the new guard and test a separately reserved development take with unchanged caps, without final-speaker tuning. No 16 kHz or matched Zhao2022 comparison yet.

![Quiet condition comparison](results/comparison.svg)

From this directory run OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py /path/to/pinned-FSDD fresh-results; compare to results excluding runtime. See the negative-echo README for the pinned corpus and paired conditions. Python 3.12, NumPy 2.3.5, SciPy 1.17.0, PESQ 0.0.4, mir_eval 0.8.2. verify.py reaggregates counts, checks pairing and renders the diagram. Experiment 18:04:52.718–18:05:13.467 JST exit 0, stderr empty, no clipping or excluded trajectories; runtime is not a complete real-time benchmark. sha256sum -c SHA256SUMS verifies the export. No recordings included.
