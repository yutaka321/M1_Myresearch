# True sound-field evaluation under an incorrect controller path gain

This is a development diagnostic, not a proposed gain-calibration method. The physical direct-path plant, speech input, target waveform, motion, output/dark budget allocations and net-descent correction rule are held fixed. In the mismatch arm only, the controller sees loudspeaker gains of 1.1/0.9 alternating by 0-based index in its current and history operators. Scoring uses the unchanged physical plant. Archived matched-path cases are paired by level, speaker, sequence and location. Baseline-derived budget allocations are shared for diagnosis; deployable calibration and estimation are not established.

- 8 kHz; two development speakers x two sequences x two levels. Each case has 120 blocks. Source and target hashes equal the paired reference; zero clipping; all eight metric channels valid.
- Normal-volume held-out means, matched -> mismatch: PESQ-NB 3.391 -> 3.426; BSS Eval SDR 10.751 -> 10.746 dB; acoustic contrast 8.227 -> 8.127 dB.
- Quiet held-out means: PESQ 3.033 -> 3.081; SDR 9.211 -> 9.324 dB; contrast 8.132 -> 8.117 dB. Early normalized mean-square error (NMSE) and later NMSE both increased (0.493 -> 0.505 and 0.505 -> 0.515).
- Negative cumulative dark-zone reserve at control points, threshold -1e-13: predicted/true/true-only counts are 3/2/0 out of 480 blocks at normal level, 6/6/1 out of 480 quiet. Quiet case p0, sequence 21, block 10 has predicted +2.427e-9 and physical -9.546e-9. Equal marginal counts do not imply equal blocks. This is a cumulative quantity, not an instantaneous or spatial worst-case limit.
- Repeated blocks are correlated, not independent trials. No untouched speakers, measured room, unseen reflection, online estimator, long-duration evaluation or deployment claim. Timing fields are descriptive. Additional reflection/mismatch tests should retain a matched comparator and separate plant-side evaluation.

Reproduce from this repository with the earlier net-descent and reference artifacts and a licensed local FSDD checkout at 26eb9aaf76e81b692f806f9140c2d2777410d7a1. Use the matching project Python/SciPy/PESQ environment. Run `python run.py /path/to/fsdd /path/to/new-output` (output must not exist). No speech is distributed. The script regenerates paired.csv, means.csv and budget.csv; seconds depend on hardware. To regenerate the graphic from the published budget table run `python figure.py`. Check file integrity with `sha256sum -c SHA256SUMS`.

![Predicted and true negative cumulative reserves by level](results/debt.svg)
