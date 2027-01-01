# Does the wideband result repeat on a different utterance?

Stage 3, preregistered development-only simulation. No gain, noise bound, wall, budget, grid, onset, output limit or algorithm change from the [preceding paired test](../rate-grid-parity/README.md). We tested the same two arms (direct = no extra protection for reflection uncertainty; reserve = reserve dark-side budget for the next arrival) on different speech. Primary comparison is within rate, never across PESQ modes. 153 updates of 32 ms, 4.896 s, movement at 1.92 s, one -0.125 reflection at 1 ms, identical initial state, shadow control budget 1.25 times the blockwise dark power of the paired reference. FIR aperture 32 ms at each rate; power per mic/sample, not raw energy. Input normalized before anti-aliased 2:1 decimation. No extra padding or duplicated speech.

**Source fixed before scoring.** From the same first 2 MiB of the [OpenSLR 12 dev-clean archive](https://www.openslr.org/12/), take the first complete mono 16 kHz FLAC in archive order different from the previous utterance and with 78,336 or more samples. Selected 2277-149896-0005 (89,600 samples; previous 2277-149896-0026), same speaker and chapter, not a second person. Source FLAC SHA256: `05013da97856ccce8ef62b3408643f144ae6b88d581731675fd1a70b03288849`. LibriSpeech, V. Panayotov, G. Chen, D. Povey and S. Khudanpur (2015), corpus copyright Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No sound or transcripts redistributed; FFmpeg decode, trim, level, resample as above.

|Rate/mode|Arm|True budget overrun /153|Scaled /153|PESQ|SDR dB|SI-SDR dB|AC dB|
|---|---|---:|---:|---:|---:|---:|---:|
|8000 Hz/nb|direct|0|0|3.2076|9.3179|5.2232|7.0022|
|8000 Hz/nb|reserve|0|8|3.2482|9.4091|5.3548|7.0294|
|16000 Hz/wb|direct|0|0|2.5469|9.0147|4.9749|7.0364|
|16000 Hz/wb|reserve|0|8|2.5620|9.3847|5.3555|7.0537|

![Time-resolved drive and true budget events](events.svg)

- 8000 Hz: reserve-minus-direct SDR +0.091 dB (preceding utterance +0.143 dB); actual cumulative dark budget overrun 0 → 0 blocks (preceding 1 → 0).
- 16000 Hz: reserve-minus-direct SDR +0.370 dB (preceding utterance -0.416 dB); actual cumulative dark budget overrun 0 → 0 blocks (preceding 1 → 0).

Independent-check-site quality = unweighted mean over eight bright microphones, not eight utterances. AC pools independent bright/dark powers; budget applies at control points only. 153 temporally correlated blocks are not independent replicates. BSS Eval SDR's default distortion filter is 512 samples at both rates (different physical duration); it is distinct from SI-SDR. NB and WB PESQ use different scales. No listening test, no multi-speaker generalization, unseen speaker, room measurement, Zhao2022 comparison, or 7.68-second native-wideband evaluation.

**Evidence and checks.** [Short summary](short.csv), [windows before move / first 160 ms after / rest](windows.csv), and full 612-row block diagnostics (blocks.csv.gz, deterministically gzipped). Negative true balance below -1e-13 denotes overrun; scaling threshold 1-1e-12. All interval rows checked finite. Each arm uses exactly the same rate-specific target and source; primary controller verifies cumulative budget separately and rejects clipped outputs. See the previous [8 kHz parity evidence](../rate-grid-parity/parity.csv). Reusing its pinned short experiment source with a new input selector and an observational block dump does not change control decisions.

## Reproduce
From this folder with the previous pinned Python speech environment, FFmpeg and its bounded archive prefix, create an empty output directory, then:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python repeat.py /path/to/dev-prefix.gz /path/to/new-output short-audit
python summarize.py /path/to/new-output
gzip -n -c /path/to/new-output/blocks.csv > /path/to/new-output/blocks.csv.gz
sha256sum -c SHA256SUMS
```
