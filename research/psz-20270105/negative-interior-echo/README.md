# Frozen interval guard at opposite interior amplitude
2026-12-30 06:00 JST, Stage 3 development simulation, attempt 1. Hold the [previous estimator, projection, tolerances and stream set](../interior-echo-interval/README.md) fixed. Change **only the plant and audit gain** from +0.125 to -0.125, not the estimator bounds. The wrapper imports the same module in a fresh process with an empty path cache. Expected benefit: maintain zero true overruns and near-direct held-point quality with fewer extra scaled blocks than fixed endpoint protection. No further tuning or final speakers. This is an independent sign condition, not independent speech, complex reverberation or real-room validation.

Two development speakers, 7.68 s apiece at both levels, 8 kHz, 32 ms blocks; move after 1.92 s. One static echo, known 1 ms delay. Same truth-independent target and source hashes, seeds 827/828 and bounded measurement noise ±1e-5. Initial coefficient interval [-0.25,0.25]; use completed dark control microphone observations only for the next drive. Prior drive is physically immutable. Direct-only, two fixed endpoints, and observation-narrowed interval run on the same input/reference and per-block output/leakage allowances. Audit uses independently rendered true cumulative residual with cutoff -1e-13 (not the estimated balance); all 2,880 ledger entries retained true gain in the observation interval. No clipping or excluded series.

| Per 480 blocks at each level | Direct | Both fixed ends | Past interval |
|---|---:|---:|---:|
| Normal actual cumulative overrun blocks | 2 | 0 | 0 |
| Quiet actual cumulative overrun blocks | 328 | 0 | 54 |
| Normal extra drive scaling blocks | 0 | 205 | 2 |
| Quiet extra drive scaling blocks | 0 | 465 | 330 |
| Normal held PESQ NB | 3.51788 | 2.97013 | 3.51772 |
| Quiet held PESQ NB | 2.51057 | 2.20004 | 2.30850 |
| Normal held BSS Eval SDR, dB | 10.45593 | 9.45197 | 10.44827 |
| Quiet held BSS Eval SDR, dB | 7.38200 | 6.88965 | 7.17237 |

Each stream excluded both discrete endpoints after the first block. But identifying the sign and retaining the true gain do not imply zero physical overrun: the quiet interval arm exceeded in 37 and 17 blocks for its two streams. All 54 had current drive scaled to zero, 53 after movement; consecutive exceedances are not independent events. The recorded fallback did not undo previous emissions. The interval arm reduced both overruns vs direct and suppressions vs endpoint protection, but it did **not** meet the joint zero-overrun and preserved-quality objective. Do not conclude every possible controller would fail, or that the observed counts reflect an incidence rate. Next audit the *first* block of each episode on the saved history: separate carried balance, past emission within the current block, and attainable reduction by scaling current drive. No retuning the independent test and no need to rerun it for the ledger-level comparisons. More complex paths, novel audio, 16 kHz and matched conventional reference not yet tested here. Timing excludes some observation processing.

![Extra drive suppression count per level](results/comparison.svg)

## Reproduction
Use the previous README's pinned corpus/environment and parent tree 28f03b09f9ee53ae1507fe0a6b5ad1ad9fa655e7; frozen module SHA256 0697e1e665a0ff3a6074f2add25b0579888427e19536351d97910f486ed62c88. From here use OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py /path/to/pinned-FSDD fresh-results. Compare numeric fields excluding runtime; python verify.py reaggregates the provided results and makes the SVG. sha256sum -c SHA256SUMS verifies archived bytes. Actual experiment 06:04:43.583–06:05:23.371 JST, exit 0. No speech files archived.
