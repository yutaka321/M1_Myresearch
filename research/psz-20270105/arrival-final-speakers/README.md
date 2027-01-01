# Frozen arrival reserve on previously unopened final FSDD speakers

**One preregistered final test; do not tune on these speakers.** [Pre-existing split](../path-diversity/README.md): development indices 0–1, validation 2–3, final 4–5. Repeated the [frozen validation study](../arrival-validation-speakers/README.md) with both final persons, part 33, original 8 kHz, 7.68 seconds each, two levels (down and quiet). No speaker, clip, scenario, comparator, parameter, or metric selected based on scores. The development loader refused final indices before reading any audio in attempt 1; the separate final-only reader in attempt 2 is identical preprocessing and restricts input to persons 4 and 5, part 33. Legacy loader unchanged. No raw speech or private identifiers in results. [FSDD at pinned revision](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1), CC BY-SA 4.0.

Frozen single simulated reflection −0.125, known 1 ms delay; control only from previous observations (bounded noise ±1e-5, fixed seeds 827 + person); 10 loudspeakers, eight bright and eight dark control points; separately rotated eight held-out points per zone. Move at 1.92 s; FIR and block length 256 samples (32 ms), 240 blocks per trajectory. Three paired arms per input: direct (no extra reflection guard), interval (current emission only), reserve (budget also for committed delayed arrival). No future geometry, observations, or credit. Cumulative true budget accounts only actual dark control point cost; lower than −1e-13 = overrun. Drive scale below 1−1e-12 = scaled. See [the guard equation](../arrival-reserve/README.md); it is not a replacement for the original adaptive-filter dark correction.

**Fixed criterion:** reserve vs interval must not increase overrun count and must not lower the two-speaker means of either held-site PESQ NB or BSS Eval SDR at either volume. Independent units are people (n=2); 480 correlated blocks per arm and level. Higher quality metrics are better. Scores are equal-weight means of eight held microphones per person then of the two people.

|Level|Arm|Over /480|Scaled /480|PESQ NB|SDR dB|SI-SDR dB|AC dB|
|---|---|---:|---:|---:|---:|---:|---:|
|down|direct|0|0|3.3301|8.4550|3.8653|7.6842|
|down|interval|0|0|3.3301|8.4550|3.8653|7.6842|
|down|reserve|0|1|3.3309|8.4792|3.8940|7.6992|
|quiet|direct|416|0|2.3207|6.1843|1.8096|7.5050|
|quiet|interval|26|265|2.3352|6.3312|2.1117|7.4832|
|quiet|reserve|0|128|2.3748|6.3255|2.1039|7.7304|

|Level|Final person|Reserve − interval PESQ NB|Reserve − interval SDR dB|
|---|---:|---:|---:|
|down|4|+0.00000|+0.00000|
|down|5|+0.00167|+0.04834|
|quiet|4|+0.03507|+0.00843|
|quiet|5|+0.04424|-0.01975|

Joint criterion: **not met**. Do not infer population effects, whole-room quietness, listener preference, real-room safety, long native 16 kHz, or superiority over Zhao2022. Do not use these final cases for method development.

![True overs and guard actions](results/comparison.svg)

Python 3.12, numpy 2.3.5, scipy 1.17.0, mir_eval 0.8.2, pesq 0.0.4. Set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1; run python run.py /path/to/pinned-FSDD /new/result/dir then point verify.py at that output. The verification independently rebuilds six summaries from 2880 blocks and 24 site-group quality rows. sha256sum -c SHA256SUMS verifies the committed artifacts. Runtime and gzip headers are incidental.

Run metadata: numerical simulation 2027-01-01 18:06:20.699–18:07:19.770 JST, exit 0, stderr empty. First execution attempt at 18:05:22 stopped before opening any final waveform or computing a metric. The corrected final-only input path did not change the frozen comparison. At low volume reserve reduced overrun blocks from 26/480 to 0/480 versus interval, but SDR changed from 6.3312 to 6.3255 dB. Not a uniform audio-quality improvement; no audibility inference for the small difference.
