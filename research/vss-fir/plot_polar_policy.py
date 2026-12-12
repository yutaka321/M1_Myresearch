"""Plot the evaluated microphone results for global and local phase limits."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ("theoretical", "band_cartesian", "polar_radial", "polar_phase", "polar_both")
LABELS = ("Full-band VSS", "Band Cartesian", "Radial only", "Phase only", "Radial + phase")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("global_2", type=Path)
    parser.add_argument("local_2", type=Path)
    parser.add_argument("global_025", type=Path)
    parser.add_argument("local_025", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for row, paths in zip(axes, ((args.global_2, args.local_2), (args.global_025, args.local_025))):
        x = np.arange(len(METHODS))
        for i, path in enumerate(paths):
            data = json.loads(path.read_text())
            cap = data["runs"][0]["settings"]["gain_cap"]
            values = data["summary"]["methods"]
            label = ("Global phase limit", "Per-bin phase limit")[i]
            for axis, metric, unit in zip(row, ("holdout_ac_db", "holdout_bz_nmse"),
                                          ("Acoustic contrast (dB)", "Bright-zone NMSE")):
                axis.bar(x + (i - 0.5) * 0.34, [values[m][metric] for m in METHODS],
                         width=0.34, label=label)
                axis.set(title=f"Gain limit {cap:g}", ylabel=unit)
        for axis in row:
            axis.set_xticks(x, LABELS, rotation=16)
            axis.grid(axis="y", alpha=0.25)
    axes[0, 0].legend()
    figure.suptitle("Unused microphones | last ten blocks across three input seeds")
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "polar-policy"}):
        figure.savefig(args.output, metadata={"Date": None})
    svg = args.output.read_text(encoding="utf-8")
    args.output.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                           encoding="utf-8")
