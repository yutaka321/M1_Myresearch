# Continuous echo interval on an interior plant
Development simulation, 2026-12-30 00:00 JST. Isolate one changed plant parameter relative to the [previous two-point test](../past-sign-guard/README.md): known delay 1 ms, actual static amplitude +0.125 rather than +0.25. Same development pair, natural speech, original reference and caps; no final speakers. 8 kHz, two 7.68 s streams at each level; 8 held and 8 control locations per zone, 10 speakers on 2 m ring, 32 ms blocks. Identical source and target hashes checked for all arms, no clipping. The data test interpolation within one specific simulated echo family, not unknown delays, multiple reflections, changing strengths or real-room robustness.

Start with gain interval [-0.25,+0.25]. For each finished dark-mic sample use |y-d-g*e| <= 1e-5 (+1e-13 numerical slack), where d is direct, e is the modeled unit delayed path and y includes bounded uniform noise (seed 827 + development stream index). Intersect the sample intervals with the prior interval; use the result only for the next block. Ignore |e|<=1e-14 samples when constraining g. Past cumulative energy at any retained gain is P+2gQ+g²R, recomputed from physical drive history, NOT the sum of per-block worst-case energies. For each current drive scale, cumulative energy is convex in g, so check both surviving endpoints with the archived radial projection. The positive amplitude is used only to render and audit the actual plant, not supplied to the estimator. Verify true energy from an independent rendering and check truth belongs to the inferred interval at every step. Cases without a feasible drive scale do not establish a general hard guarantee.

| Per 480 blocks per level | Direct only | Both fixed endpoints | Past interval |
|---|---:|---:|---:|
| Normal: actual cumulative leakage overruns | 0 | 0 | 0 |
| Quiet: actual cumulative leakage overruns | 4 | 0 | 0 |
| Normal: extra scaled blocks | 0 | 205 | 0 |
| Quiet: extra scaled blocks | 0 | 465 | 3 |
| Normal: held PESQ NB | 3.454 | 2.885 | 3.454 |
| Quiet: held PESQ NB | 2.412 | 2.118 | 2.414 |
| Normal: held BSS Eval SDR, dB | 10.425 | 9.383 | 10.425 |
| Quiet: held BSS Eval SDR, dB | 7.255 | 6.737 | 7.253 |

All four development trajectories ruled out both discrete hypotheses after the first 32 ms. Direct-only did not exceed the physical cap at normal volume so there is no incremental leakage benefit there. Quiet actual overruns decreased 4 to 0 with three extra scaled blocks; PESQ +0.00195 but BSS Eval SDR -0.00202 dB. Thus an interior example supports near-baseline quality, not an across-the-board improvement or final adoption. One signed amplitude and a known delay with model-consistent bounded noise. No held-out speaker test yet. No perceptual listening or end-to-end timing claim; inherited seconds exclude parts of monitoring. Next: freeze this candidate and test previously unused development speech under an opposite-sign interior reflection before escalation to final evaluation. Re-evaluate 16 kHz inputs and same-condition conventional reference separately.

![Drive-suppression count by controller and level](results/comparison.svg)

## Reproduction
Parent tree b8051a040b86f8f5c6743627792192f044241dc9. See linked prior README for pinned speech corpus and dependencies. From this folder run OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py /path/to/pinned-FSDD fresh-results. compare with results/ (do not overwrite), then python verify.py in a separate copy containing results/ or sha256sum -c SHA256SUMS. No audio retained. Attempt 1 (00:01:43 JST) stopped at inherited gain-bound assertion: a new variable shadowed the original speaker gain limit. Only the variable name was isolated; the original bound and comparison conditions were preserved. Attempt 2 ran 00:02:09.254–00:02:49.813, exit 0; one inherited near-silence ratio audit, no excluded stream. 12 new trajectories, 2,880 blocks. CSV seconds are measured, not bitwise portable.
