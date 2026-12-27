# Current-block objective gate for source correction

Paired deterministic development simulation; no acoustic measurement. Reuse the archived always-on source correction (btG2 and btQ) as comparator, and test only a new guarded arm. From the full proposal reject (set t=0) only when J(pre+t*e5)-J(pre)>0. The scalar expansion in run.py includes weighted pressure error, present and anchored coefficient penalties and output-energy penalty. It uses the current controlled microphones, filter and past coefficients, known current direct plant and frame, not movement time, future blocks or evaluation microphones. Base update and dark/output budgets unchanged. No half-reserve applied. Independent full objective recomputation must confirm after <= inter + 1e-13.

8 kHz direct path, 3.84 seconds, movement at 1.92 seconds, 10 sources, 8 controlled and 8 held points per zone. FSDD at 26eb9aaf76e81b692f806f9140c2d2777410d7a1, development 2 speakers x 2 source sequences (20,21) x 2 volumes. No new tuning, no final speakers. Earlier conditions, quality metrics and estimators: ../bright-tracking and ../causal-reserve. Post-move early window 5 blocks, later 55; active target energy weighted across blocks and results then equally averaged across four series. NB PESQ and BSS Eval SDR full-signal per point; SI-SDR separate. Corr_rises and rejected are full-run totals /480 for each level; rises and limited are post-move /240. Reused historical timing is not a controlled speed benchmark.

Predeclared continuation criterion: no additional correction-induced objective rises >1e-13, and no decrease of full PESQ or SDR nor increase in later held-point NMSE at either volume. Recompute output ledger independently, check source/target hashes against comparator, zero clipping and all eight microphone metrics finite. The rule eliminated correction rises (normal 200 to 0, quiet 121 to 0). At quiet volume early NMSE worsened, but later NMSE, PESQ and SDR improved. At normal volume PESQ and SDR fell. Reject as a general-purpose replacement. Next test a net descent budget relative to the start-of-block coefficients rather than forbidding every increase from the intermediate update.

From the checkout root, use the existing speech Python environment, uniform single-thread BLAS (set by wrapper) and provisioned FSDD checkout:

    PYTHONDONTWRITEBYTECODE=1 python research/stage1/run.py --timeout 240 /fresh/run research/psz-20270105/loss-gate/run.py /path/to/fsdd /fresh/run/data
    python research/psz-20270105/loss-gate/audit.py /fresh/run/data
    python research/psz-20270105/loss-gate/figure.py /fresh/run/data

Only derived numbers, code and figure are included. No original audio. No 16 kHz/reverberant/estimated-plant/held-speaker or matched timing claim.
