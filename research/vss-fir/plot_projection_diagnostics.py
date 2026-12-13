"""Plot changes introduced by FIR truncation and gain projection."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGES = ("proposal", "causal", "projected")
LABELS = ("Proposal", "128 taps", "Gain projected")
MODES = ("band_cartesian", "polar_radial", "polar_phase", "polar_both")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normal", type=Path)
    parser.add_argument("strict", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for row, path in zip(axes, (args.normal, args.strict)):
        data = json.loads(path.read_text())
        cap = data["runs"][0]["settings"]["gain_cap"]
        stats = data["distortions"]
        for mode, metric, label in (
            ("polar_radial", "phase_chord_rms", "Phase change from radial proposal"),
            ("polar_phase", "amplitude_rms", "Amplitude change from phase proposal"),
        ):
            row[0].plot(LABELS, [stats[mode][stage][metric] for stage in STAGES],
                        marker="o", label=label)
        for mode in MODES:
            row[1].plot(LABELS, [100 * stats[mode][stage]["out_of_band_fraction"] for stage in STAGES],
                        marker="s", label=mode.replace("_", " "))
        row[0].set(ylabel="Mean RMS coefficient change", title=f"Gain limit {cap:g}")
        row[1].set(ylabel="Out-of-band coefficient change (%)", title=f"Gain limit {cap:g}")
        for ax in row:
            ax.grid(alpha=.2)
    axes[0, 0].legend()
    axes[0, 1].legend()
    fig.suptitle("Update diagnostics | common per-bin proposal bound 0.02")
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "fir-projection-analysis"}):
        fig.savefig(args.output, metadata={"Date": None})
    svg = args.output.read_text(encoding="utf-8")
    args.output.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                           encoding="utf-8")
