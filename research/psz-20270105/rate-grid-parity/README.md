# Explicit acoustic/control grid and a native wideband test
Stage 3. First, isolate rate-sensitive code without changing old files: block and FIR = 32 ms (256/512 taps at 8/16 kHz), move at 1.92 s, reflection delay 1 ms (8/16 samples), 320 ms level-memory time constant, regeneration of fractional propagation at each rate, drive power per time sample and dark power per microphone/sample. FFT used for the filter-gain audit has the same frequency spacing. Discrete coefficient regularization and seed are frozen, not retuned or claimed discretization invariant.

**8 kHz regression.** Against [arrival-frozen-speech](../arrival-frozen-speech), one development speaker/part 33 at quiet level, arrival reserve, 7.68 s. Reproduced all 240 scale decisions and actual cumulative dark balances exactly, and the two locations' seven numerical metrics (except runtime, excluded rather than tested) and source/target hashes. New and frozen drivers produced array-equal outputs and targets at both locations. This is a regression, not new evidence of effectiveness. [Numerical check](parity.csv).

**Separate short trial.** Source: [OpenSLR 12](https://www.openslr.org/12/), LibriSpeech dev-clean, V. Panayotov, G. Chen, D. Povey and S. Khudanpur (2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reuse the first complete recording and processing from [native-rate-audit](../native-rate-audit/README.md), with the same native hash; do not use the final test split or redistribute audio. First 4.896 s (=153 full blocks) of 4.920 s, mono. Normalize once before downsampling by 2 with Kaiser beta 8.6; no independent re-leveling, padding, or cross-rate PESQ ranking. No tuning, no point selection by outcome. Within each rate, both arms use identical dry source/target, initial state, even block allocation from the same base trajectory, actual negative reflection (-0.125), bounded observation noise and geometry. Direct here means no additional drive scaling for reflection uncertainty, not a reflection-free room; reserve scales to cover possible next-block arrival. Each trajectory has 153 blocks. No final speakers, multireflection room or Zhao2022 comparison.

| Rate/mode | Arm | Actual dark overrun blocks | Scaled blocks | Held PESQ | Held SDR dB | SI-SDR dB | AC dB |
|---|---|---:|---:|---:|---:|---:|---:|
|8 kHz/NB|Direct|1|0|3.304|9.311|4.355|7.267|
|8 kHz/NB|Reserve|0|7|3.331|9.453|4.642|7.250|
|16 kHz/WB|Direct|1|0|2.737|9.750|4.865|7.202|
|16 kHz/WB|Reserve|0|7|2.736|9.334|4.457|7.202|

[Full precision](short.csv). True cumulative control-point overrun uses balance < -1e-13. Quality is the unweighted average of eight independent bright microphones of the same speech/trajectory, not eight speakers. AC is pooled bright/dark power at independent check locations. BSS Eval SDR is not SI-SDR and uses its library-default distortion filter (512 samples); compare arms within rate. Different bandwidth, discrete delays, time span of this evaluation filter and NB vs WB scoring make cross-rate quality differences uninterpretable as improvements. The wideband single-recording case prevented one budget overrun but lost 0.416 dB SDR. No audibility or safety claim. The planned 7.68 s native single-utterance assessment is still unmeasured.

## Reproduction
Use the environment from arrival-frozen-speech, FSDD at its documented revision, ffmpeg/ffprobe and the previous native-rate-audit 2 MiB development archive prefix. Use single-thread BLAS in both runs. Outputs must be new files.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python check.py /path/to/pinned-FSDD new-parity.csv
    python short.py /path/to/dev-prefix.gz new-short.csv short-audit
    sha256sum -c SHA256SUMS

Next: preselect a different complete development utterance of at least 4.896 s within the cached prefix; same time aperture, arms and scoring, with per-block and time-resolved evidence. Do not use held/final people for tuning. Keep the final report's 25-item evidence matrix and unresolved longer wideband, baseline and room tests separate.
