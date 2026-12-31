# Frozen guard on prespecified validation speakers
The only change from the [frozen development test](../arrival-frozen-speech) is to run the two designated validation people (indices 2/3) instead of development indices 0/1. Final indices 4/5 were not opened. These validation people have appeared in older studies of other methods: they are not pristine final holdouts. Clip hashes for this part-33 evaluation were checked against previously archived sources.csv files. No selecting a favorable speaker, changing parameters, or excluding a trajectory. Simulated physical single reflection -0.125 at known 1 ms delay. Previous-block noisy observations only, seeds 829/830 per established 827+speaker rule. Same move at 1.92 s, same 7.68 s original 8 kHz speech, 240 blocks per person, 2 amplitudes, paired inputs, target, plant, allocation and evaluation points across arms. No raw waveform is redistributed. Frozen code and data lineage: prior whole tree 37174d23a675ecb66802c06070fdbe59e07f9783.

Predeclared criterion: reserve vs interval must avoid increasing true cumulative dark overs and lowering either held-site mean PESQ NB or BSS Eval SDR at either level. The true ledger audits control microphones, not entire rooms. An actual overrun is remaining allocation below -1e-13; additional scaling means factor below 1-1e-12. Means over 8 held bright points, then two speakers. There are 480 evaluated blocks per arm and volume.

| Level | Arm | Overs | Scaled | PESQ | SDR (dB) |
|---|---|---:|---:|---:|---:|
| Normal | Direct | 0 | 0 | 2.913 | 7.019 |
| Normal | Interval | 0 | 0 | 2.913 | 7.019 |
| Normal | Reserve | 0 | 3 | 2.841 | 6.998 |
| Quiet | Direct | 93 | 0 | 2.052 | 4.138 |
| Quiet | Interval | 8 | 100 | 2.046 | 4.129 |
| Quiet | Reserve | 0 | 7 | 2.066 | 4.231 |

Quiet: on average better and zero observed overs. Reserve minus interval by validation speaker: PESQ -0.0062 and +0.0471; SDR -0.0017 and +0.2062 dB. Unlike the previous development recordings, neither metric improved for both individuals. Normal: both measures worse on one recording, unchanged on the other. Joint success criterion not met. Two speakers, one simulated echo, paired levels; no population-level inference. No test at native 16 kHz, no final-speaker or real-room evaluation, no new FxLMS comparator here. Future: check suitable authorized native 16 kHz speech and matched physical/discrete-time setup before any wideband comparison; upsampling is not new wideband evidence.

![Cumulative overrun and extra drive-scaling block counts](results/comparison.svg)

Reproduction: Python 3.12, numpy 2.3.5, scipy 1.17.0, mir_eval 0.8.2, pesq 0.0.4. Pinned FSDD commit 26eb9aaf76e81b692f806f9140c2d2777410d7a1. From this directory set OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1 and OMP_NUM_THREADS=1; run python run.py /path/to/pinned-FSDD fresh-results. verify.py uses results/, independently aggregates 2,880 blocks, checks quality rows and draws the chart. Metric/point counts, input and target hashes and ledger closure checked; no clipping or missing metric. Runtime diagnostic only, not full real-time cost. Simulation started 2026-12-31 18:00:35.544 and ended 18:01:21.842 JST, attempt 1, exit 0, no stderr. Repository contains aggregate metrics and clip hashes only.
