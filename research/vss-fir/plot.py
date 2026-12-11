"""Plot the blockwise metrics for both gain limits."""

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
    figure, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for row, path in zip(axes, (args.nominal, args.stress)):
        result = json.loads(path.read_text())
        settings = result["settings"]
        duration = settings["block"] / settings["fs"]
        t = duration * (1 + np.arange(settings["blocks"]))
        for name, trace in result["blocks"].items():
            for axis, key, label in zip(row, ("ac_db", "bz_nmse"), ("AC (dB)", "Bright-zone NMSE")):
                axis.plot(t, [point[key] for point in trace], label=name.replace("_", " "))
                axis.set(xlabel="Time (s)", ylabel=label,
                         title=f"Gain bound {settings['gain_cap']}")
        for axis in row:
            axis.axvline(settings["change_block"] * duration, color="black", linestyle="--")
            axis.grid(alpha=0.25)
    axes[0, 0].legend()
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "vss-fir"}):
        figure.savefig(args.output, metadata={"Date": None})
    svg = args.output.read_text(encoding="utf-8")
    args.output.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                           encoding="utf-8")
