# Same-recording normal-level test: sample FxLMS + online RLS vs arrival reserve

This extends the [small-level comparison](../matched-echo-fxlms/README.md) at the registered normal level, not an additional subject. Trial 1, 2026-12-31 12:00 JST. Base verified remote commit 6522ba61f7c41458d7b5d257b659d9cc0322f6b5. The input is native 8 kHz development speech (person index 0, take set 33, duration 7.68 s), with the original amplitude envelope, including a fall at 0.96 s. It has twice the amplitude of the morning stream. Same 10 speakers on a circle, 16 control sites and disjoint 16 test sites, dry bright reference, actual signed single reflection -0.125 after 1 ms, both zones move at 1.92 s. Same starting controller and model/update order, no fitted changes. No final speakers or posted audio.

Predeclared test: measure the second level only. Check exact same input and same 11-decimal-rounded targets at both rings against the frozen reserve archive; check sample propagation at each block against independent sparse convolution; stop for invalid numerical states, report all observed results. Reuse the corresponding [frozen reserve](../arrival-frozen-speech) arm; no need to rerun that controller. Do not infer superiority over the published paper from this simulation. The baseline does not know the plant at initialization and has no prescribed cumulative dark-zone budget; reserve starts with a nominal direct plant, known fixed delay and explicit budgets. High PESQ at intended listeners says nothing about leakage at separate dark sites. Measured AC uses pooled bright-to-dark pressure energy. Unused bright positions (n=8) are averaged within one recording; they are not independent speakers. The 240 consecutive 32 ms budget checks are not independent incidents.

The implementation source and equations are documented in the [comparison audit](../speech-dynamics/README.md) and [reference solver](../speech-dynamics/reference.py). Existing updates: equal bright/dark weights, fixed mu=.001, forgetting rho=sqrt(.99995), initial delta=1e-5, model initialized to zero and estimated using actual past drive and current observations. The 2,560-dimensional covariance is updated at every sample (61,440 updates); no decimation. Both methods use the same physical stream and test positions, not identical internal information, constraints or update rate.

**Reproduction.** Use the pinned FSDD revision and Python dependencies from the [input study](../arrival-frozen-speech/README.md). From this directory:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run.py /path/to/pinned-FSDD fresh-results
python verify.py
sha256sum -c SHA256SUMS
```
The first command writes to a new nonexisting output directory; the second audits the archived data in results/ and renders its figure. No data-dependent normalization, parameter tuning or post hoc realignment. The control/propagation loop time includes test microphone rendering and is not a matched speed benchmark for the archived block method. Native 16 kHz, independent final speakers and real-room data are not measured here.

## Measured normal-level result

| Held bright microphone mean or stated measure | Sample FxLMS + RLS | Frozen arrival reserve |
|---|---:|---:|
| PESQ NB | 3.64229 | 3.54215 |
| BSS Eval SDR (dB) | -1.34811 | 9.37062 |
| SI-SDR (dB) | -16.7029 | 3.88476 |
| Whole-stream held contrast (dB) | -1.24623e-05 | 7.60772 |
| True cumulative leakage overrun blocks / 240 | 240 | 0 |
| Held dark mean square | 2.61929e-07 | 1.20981e-07 |
| Normalized total drive power | 0.000162609 | 0.000130685 |
| Peak filter gain | 0.120336 | 0.393751 |

See [two-level matched summary](results/level-comparison.csv) and the [block count chart](results/comparison.svg). Only one speaker/recording at two levels; no population inference. See results/baseline-diagnostics.csv for the measured sample loop time (seconds); blank crossing times mean that five qualifying successive active blocks were never seen in the corresponding evaluation window. Do not equate this time with the block control-only runtime.

Measured runner log (JST; output overrun is the separate drive ledger):
```
start 2026-12-31T12:00:06.175359+09:00
rls 0 seconds 0.86
rls 19 seconds 25.71
rls 59 seconds 71.71
rls 119 seconds 138.45
rls 179 seconds 206.53
rls 239 seconds 267.89
dark overrun 240 output overrun 76 max_check 5.204170427930421e-18
end 2026-12-31T12:04:36.455230+09:00
```

For this single recording at both amplitudes, FxLMS+RLS scored higher on held-point PESQ despite near-zero acoustic contrast and worse SDR. Its PESQ advantage narrowed from 1.228 to 0.100 as the extra global half-amplitude factor was removed. These paired levels are not independent speech samples. At normal level the reserve method used less average drive power but had a larger peak filter gain; aggregate power is not an upper bound on each filter gain. Both methods' control information and cost scopes differ. A fair next validation is to freeze the guard and test other speakers without tuning; a native 16 kHz evaluation still requires a valid source, not upsampled 8 kHz speech.
