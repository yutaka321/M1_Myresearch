"""Plot held-out input differences relative to the fixed baseline."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = (
    ("holdout_ac_db", "AC difference (dB)"),
    ("holdout_bz_nmse", "BZ NMSE difference"),
    ("holdout_dz_power", "DZ power difference (%)"),
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for condition, row in zip(data["comparison"], axes):
        for axis, (metric, label) in zip(row, METRICS):
            for group, name, marker in (("prior_per_seed", "Previous", "o"),
                                         ("new_per_seed", "New", "s")):
                cases = condition[group]
                differences = []
                for case in cases:
                    d = case["methods"]
                    fixed = d["fixed_robust"][metric]
                    proposed = d["theoretical"][metric]
                    differences.append(100 * (proposed / fixed - 1)
                                       if metric == "holdout_dz_power" else proposed - fixed)
                axis.plot([str(case["seed"])[-2:] for case in cases], differences,
                          marker=marker, linestyle="none", label=name)
            axis.axhline(0, color="black", alpha=.5)
            axis.set(title=f"Gain limit {condition['gain_cap']:g}",
                     xlabel="Input seed (last two digits)", ylabel=label)
            axis.grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle("Unused microphones | theoretical VSS minus robust fixed")
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "week-replication"}):
        fig.savefig(args.output, metadata={"Date": None})
    svg = args.output.read_text(encoding="utf-8")
    args.output.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                           encoding="utf-8")
