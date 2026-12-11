"""Compare the stage-one direct-path simulation at five frequencies."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulate import simulate


FREQUENCIES_HZ = (125, 250, 500, 750, 1000)
METRICS = (
    ("acoustic_contrast_db", "Acoustic contrast (dB)"),
    ("bright_nmse", "Bright-zone NMSE"),
    ("dark_power", "Dark-zone mean squared amplitude"),
    ("peak_gain", "Maximum speaker gain"),
)


def save_plot(results, path):
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    figure.suptitle("Direct-path simulation at five frequencies")
    for axis, (metric, label) in zip(axes.flat, METRICS):
        for method, title, marker in (
            ("reference", "Single-speaker reference", "o"),
            ("pressure_matching", "Pressure matching", "s"),
        ):
            axis.plot(FREQUENCIES_HZ, [row[method][metric] for row in results],
                      marker=marker, label=title)
        axis.set(xlabel="Frequency (Hz)", ylabel=label, xticks=FREQUENCIES_HZ)
        axis.grid(alpha=0.25)
    axes[0, 0].legend()
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "frequency-sweep"}):
        figure.savefig(path, metadata={"Date": None})
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New directory for the results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    results = [simulate(frequency) for frequency in FREQUENCIES_HZ]
    encoded = json.dumps({"cases": results}, indent=2, allow_nan=False) + "\n"
    (args.output_dir / "results.json").write_text(encoded, encoding="utf-8")
    save_plot(results, args.output_dir / "comparison.svg")
    print(f"Saved {len(results)} cases and four comparison panels")


if __name__ == "__main__":
    main()
