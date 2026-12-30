# Onset vs carryover of cumulative dark-zone overruns
Simulation diagnosis, 2026-12-30 12:00 JST. Reuse the frozen [negative interior echo trial](../negative-interior-echo/README.md), 8 kHz, static amplitude -0.125 at 1 ms, 2 development speech streams, quiet level, 240 blocks of 32 ms per stream. No new speech, algorithm, threshold selection or final evaluation. Prior 3-arm scores remain unchanged. We replay **only the two interval-arm trajectories** to recover the unavailable within-block quadratic and per-block allowance; verify all 480 chosen scales and independent physical end balances against the archived compressed ledger (absolute tolerances 1e-12 and 1e-13 respectively).

Define opening balance S, new allowance L=1.25 times baseline dark control-point block power, and scaled current drive t in [0,1]. True cost q(t)=A t²+2 H t+C with C from just past emissions arriving now. True end balance is S+L-q(t). Independently minimize q over the scalar interval (clip -H/A; if no current response, t=0). Actual plant knowledge here is diagnostic ONLY. Count contiguous blocks whose true end balance is below -1e-13; episodes are not independent samples. This is cumulative power in block-sum units, not instantaneous pressure.

| Category | Blocks | Opening balance negative | Balance after new allowance negative | Past-only cost positive | No scalar t feasible at true path |
|---|---:|---:|---:|---:|---:|
| Episode starts | 11 | 0 | 0 | 11 | 11 |
| Within-episode carryover | 43 | 43 | 43 | 0 | 43 |

Streams have 9 and 2 episodes. Starts: all have a positive opening balance but arriving previously emitted sound alone overspends the remaining balance plus new allowance. In 6 starts the best scalar is positive (partial cancellation possible), yet none meet the cap within tolerance. Minimum start shortfall even at optimal scale: 5.136e-13. Continuations: with actual current drive zero, past-only sound also zero; the deficit persists because the fresh allowance does not repay the opening debt. Longest episode 10 blocks (320 ms). One pre-movement and ten post-movement starts. The 54 blocks are neither 54 independent failures nor 54 new leakage bursts. These restricted scalar results do NOT establish infeasibility over all multichannel drives or over different earlier trajectories. Next: check whether a causal one-block reserve for the delayed tail can prevent onset at the original cap, and the cost in held-point quality. Final speakers and same-condition Zhao2022 / 16 kHz remain untested here.

![Onset and continuation by development stream](results/episodes.svg)

Run from here in the pinned prior speech environment: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python audit.py /path/to/pinned-FSDD fresh-results. Verify the two CSV outputs against results/. No audio saved. Attempt 1, 12:03:18.152 to 12:03:27.022 JST, exit 0; standard error empty. See source asserts and SHA256SUMS.
