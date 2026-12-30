# Matched sample-FxLMS + online RLS and arrival reserve: one quiet stream

Predeclared: developer 0, take set 33, quiet only, fixed solver parameters; source and targets must match the frozen reserve arm. This is an 8 kHz simulation of a full 7.68 s recording, not reproduction of a published numeric score. 10 loudspeakers, two 8-mic control rings and disjoint 8-mic test rings, 1.92 s move, true echo -0.125 at 1 ms, dry reference, identical input scale. No final speakers, 16 kHz input or subjective scores. The frozen design is unmodified; its archived output from the preceding paired study is reused.

[Reference implementation](../speech-dynamics/reference.py) is the project's documented interpretation of Zhao & Burnett, ICA 2022. It uses per-sample multichannel FxLMS, mu=.001, equal zone weights, uniform leading controller taps, and full online multioutput RLS with zero channel initialization, forgetting sqrt(.99995), delta=1e-5. Control uses the previous path estimate; then the estimate is updated from emitted histories and model residuals. No decimation, shortening, oracle path or fitted model for this run. run.py adapts the existing runner only for the longer stream, true reflection and direct target; each block's physical pressure and reference are independently checked with sparse convolution across block boundaries. The dry targets are hashed at 11 decimals to match the reference archive. No audio is saved.

The controller information, update order, acoustic-model initialization and constraints are NOT identical. Sample FxLMS identifies paths from ideal simulated control pressures and does not enforce the proposed cumulative budgets or assume a known echo delay. The proposed block method uses a nominal direct model and a known delayed single-reflection family, past bounded-noise controls and explicit output/dark budgets. Counts for FxLMS apply the same dark-budget ledger *after* playback and are not a violation of a guarantee claimed by the paper. No author-code equivalence, equal information, paper-wide superiority, or runtime speedup is claimed.

Reproduce with one BLAS thread: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run.py /path/to/pinned-FSDD fresh-results`. Use Python 3.12 and the pinned dependencies and corpus of [the source study](../arrival-frozen-speech/README.md). From this directory run `python verify.py` against the archived measured outputs: it checks per-mic metrics, per-block agreement and renders the overview. No final tuning. Runtime includes propagation and sample updates and must not be benchmarked against block-control-only timing.

Reference: S. Zhao and I. S. Burnett (ICA 2022), as audited against the project's prior reference implementation; this adaptation uses the 12/17 settings rather than refitting for this negative echo or quiet stream. Observed PESQ and BSS Eval SDR average the eight unused bright sites within one recording; acoustic contrast (AC) is based on the pooled bright:dark energy ratio. Aggregate emitted power is a sum of ten channels in normalized units, not watts. Duplicate the frozen stream/level and physical controls if extending this comparison; do not treat the eight microphones as independent subjects.

## Result (06:00 slot, trial 1)
| Quiet, one recording; 8 held bright points | FxLMS + online RLS | Frozen arrival reserve |
|---|---:|---:|
| PESQ NB | 3.655 | 2.426 |
| BSS Eval SDR (dB) | -1.363 | 6.715 |
| SI-SDR (dB) | -16.744 | 1.928 |
| Whole-stream held acoustic contrast (dB) | -0.00013 | 7.628 |
| True cumulative control-zone overrun blocks / 240 | 240 | 0 |
| Total emitted power, normalized | 4.074e-5 | 2.204e-5 |

Higher PESQ did not imply spatial separation. The baseline had essentially equal held bright/dark mean power, while reserve achieved stronger contrast and SDR at lower PESQ. Counts are *blocks* below the cumulative budget, not separate events. This short, one-recording comparison does not establish superiority over the original paper or equally informed controllers. Next: freeze the settings and run the normal level on the same development recording; consider another speaker separately. 16 kHz / final-speaker tests are outstanding.

![Overrun counts](results/comparison.svg)

Start 06:06:38.017, finish 06:11:35.299 JST; 61,440 full sample updates, positive RLS denominators; block-wise dense vs sparse max discrepancy 2.17e-18. Per-block balances, point scores and source/target hashes are tabulated. Scope of the 294.49 s loop includes reference control and evaluation propagation; not a matched runtime test.
