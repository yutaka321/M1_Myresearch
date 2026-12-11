"""Plot mean and range over input seeds at the unused microphone locations."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nominal", type=Path)
    parser.add_argument("stress", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for row, path in zip(axes, (args.nominal, args.stress)):
        document = json.loads(path.read_text())
        cases = document["runs"]
        settings = cases[0]["settings"]
        duration = settings["block"] / settings["fs"]
        t = duration * np.arange(1, settings["blocks"] + 1)
        for method in cases[0]["blocks"]:
            for ax, key, label in zip(row, ("holdout_ac_db", "holdout_bz_nmse"),
                                      ("AC (dB)", "Bright-zone NMSE")):
                curves = np.array([[r[key] for r in case["blocks"][method]] for case in cases])
                line, = ax.plot(t, curves.mean(axis=0), label=method.replace("_", " "))
                ax.fill_between(t, curves.min(axis=0), curves.max(axis=0),
                                color=line.get_color(), alpha=0.13, linewidth=0)
                ax.set(xlabel="Time (s)", ylabel=label, title=f"Gain bound {settings['gain_cap']}")
        for ax in row:
            ax.axvline(settings["change_block"] * duration, color="black", linestyle="--")
            ax.grid(alpha=0.25)
    axes[0, 0].legend()
    figure.suptitle("Unused microphones | mean and range across three input seeds")
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "vss-holdout"}):
        figure.savefig(args.output, metadata={"Date": None})
    svg = args.output.read_text(encoding="utf-8")
    args.output.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                           encoding="utf-8")
