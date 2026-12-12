"""Plot budget exceedance counts and BZ errors for both gain limits."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = ("VSS", "Line", "Loss-constrained", "Budget-first")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gain2", type=Path)
    parser.add_argument("gain025", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax_row, path, cap in zip(axes, (args.gain2, args.gain025), (2.0, 0.25)):
        result = json.loads(path.read_text())
        x = np.arange(len(LABELS))
        data = result["budgets"]["5e-05"]
        for i, key in enumerate(("control_violations", "holdout_violations")):
            ax_row[0].bar(x + (i - .5) * .35, [v[key] for v in data.values()], width=.35,
                          label=("Control", "Unused")[i])
        ax_row[0].legend()
        ax_row[0].set(ylim=(0, 360), ylabel="Blocks above DZ budget", title=f"Gain limit {cap:g}")
        summary = result["summary"]["methods"]
        for i, key in enumerate(("bz_nmse", "holdout_bz_nmse")):
            ax_row[1].bar(x + (i - .5) * .35, [summary[m][key] for m in data], width=.35,
                          label=("Control", "Unused")[i])
        ax_row[1].legend()
        ax_row[1].set(ylabel="Tail BZ NMSE", title=f"Gain limit {cap:g}")
        for ax in ax_row:
            ax.set_xticks(x, LABELS, rotation=10)
            ax.grid(axis="y", alpha=.2)
    figure.suptitle("Dark-zone budget 5 × 10⁻⁵")
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "dark-subspace"}):
        figure.savefig(args.output, metadata={"Date": None})
    svg = args.output.read_text(encoding="utf-8")
    args.output.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                           encoding="utf-8")
