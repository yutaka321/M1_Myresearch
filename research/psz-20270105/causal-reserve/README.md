# Fractional reserve in causal bright-zone correction

Development-only, paired numerical simulation; no physical measurements. Starting from the always-active bounded S5 correction in ../bright-tracking/guarded.py, reduce the output limit only for that correction to p + 0.5 (C-p) when p <= C. Here p is the current tentative output power and C the available ledger after this block's baseline credit. The base update and dark ledger are unchanged. No future sample, movement flag, clock or held microphones enter the correction. The simulated plant still moves at the specified time and the block controller knows its current direct-sound operator; this is not online secondary-path estimation. The reserve is a bound on each correction, not a guarantee of more output budget at a later block.

Predeclared development test: both volume conditions must avoid reductions in full-interval NB PESQ and BSS Eval SDR, any increase in active-target 1.76-s later NMSE and any increase in post-move output-limited blocks. The fraction was fixed (no search). No final or validation speakers. Baseline source-policy statistics and current-block shadow credits are read from immutable btG2/btQ results; source and target hashes checked. No re-run of already measured arms.

Conditions, geometry, reference signal, dataset license and code dependencies: see ../bright-tracking/README.md. 8 kHz direct-path, 10 speakers, 8 control and 8 held microphones per zone, 2 development speakers x 2 sequences x 2 volumes. 120 blocks x 32 ms, 0.28 m move at 1.92 s. Early = first 5 post-move blocks; later = remaining 55. Energy-weight active targets in each window (threshold 1e-4 times each series mean target power); average the four series equally. Quality scores cover 3.84 s and average per-microphone scores, not concatenations. Counts in means.csv are totals for 4 series (240 post-move blocks); other columns are means. Development data do not support unrestricted generalization. No 16 kHz, estimated-path, reverberant, long-input, compute-speed superiority or final-speaker claim.

Run from checkout root with the existing FSDD corpus and speech Python environment:

    PYTHONDONTWRITEBYTECODE=1 python research/stage1/run.py --timeout 240 /fresh/run research/psz-20270105/causal-reserve/run.py /path/to/fsdd /fresh/run/data
    python research/psz-20270105/causal-reserve/figure.py /fresh/run/data

Only code and derived tables/figure are distributed; no audio. Results directory includes the paired values, condition means, control diagnostics, reproducibility manifest, and summary figure.

Observed held-point results: at quiet volume the first-160-ms NMSE improved 0.4546 to 0.4309 and limited blocks fell from 105 to 89 of 240. The later NMSE worsened 0.5327 to 0.5342; PESQ rose 2.6941 to 2.7182 but SDR fell 8.6636 to 8.6436 dB. At normal volume PESQ fell 3.4039 to 3.3955 and SDR fell 11.0198 to 10.9691 dB; neither arm hit the post-move base-update output constraint. The fixed half allowance fails the advance criterion; it is not an adopted method. Next distinguish loss-increasing corrections from beneficial corrections using only the currently observable block objective. Keep both the early and later windows.

After each fresh run execute audit.py with the fresh data directory before plotting. The independent running-output ledger check passed within 2.1e-17 across the eight sequences. No numerical replicate counts treat microphones or overlapping windows as independent.
