"""Plot the control and unused-position dark-zone outcomes for each guard budget."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    cases = data["runs"]
    settings = cases[0]["settings"]
    dt = settings["block"] / settings["fs"]
    times = dt * np.arange(1, settings["blocks"] + 1)
    figure, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for row, (name, values) in zip(axes, data["budgets"].items()):
        budget = values["budget"]
        for ax, metric, heading in zip(row, ("dz_power", "holdout_dz_power"),
                                       ("Control microphones", "Unused microphones")):
            for method, label in (("theoretical", "Unrestricted DZ"),
                                  (name, "Budgeted update")):
                runs = np.array([[r[metric] for r in case["blocks"][method]] for case in cases])
                line, = ax.plot(times, runs.mean(axis=0), label=label)
                ax.fill_between(times, runs.min(axis=0), runs.max(axis=0),
                                color=line.get_color(), alpha=.12, linewidth=0)
            ax.axhline(budget, color="firebrick", linestyle=":", label=f"Budget {budget:g}")
            ax.axvline(settings["change_block"] * dt, color="black", linestyle="--")
            ax.set(title=heading, xlabel="Time (s)", ylabel="DZ mean square")
            ax.grid(alpha=.2)
    axes[0, 0].legend(loc="lower right")
    axes[1, 0].legend(loc="lower right")
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "dark-guard"}):
        figure.savefig(args.output, metadata={"Date": None})
    svg = args.output.read_text(encoding="utf-8")
    args.output.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                           encoding="utf-8")
