"""Compare frozen VSS settings with a single first-order wall reflection."""

import argparse
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

import compare
from polar_benchmark import optuna_parameters, summarize
from replicate_week import NEW_SEEDS, per_seed
from robust_calibration import evaluate

REFLECTION = 0.35
DIRECT_PLANT = compare.plant


def wall_plant(shift, mic_angle_offset=0.0, *, coefficient=REFLECTION):
    direct = DIRECT_PLANT(shift, mic_angle_offset)
    if coefficient == 0:
        return direct

    # Mirror each source across y=0. All microphone positions remain in y>0.
    speaker_angles = 2 * np.pi * np.arange(compare.SPEAKERS) / compare.SPEAKERS
    images = np.column_stack((5 + 2 * np.cos(speaker_angles), -4 - 2 * np.sin(speaker_angles)))
    mic_angles = 2 * np.pi * np.arange(compare.MICS) / compare.MICS + mic_angle_offset
    ring = 0.2 * np.column_stack((np.cos(mic_angles), np.sin(mic_angles)))
    mics = np.vstack((ring + [4.6, 4.5 + shift], ring + [5.4, 4.5 + shift]))
    distance = np.linalg.norm(mics[:, None] - images, axis=2)
    delay = distance * compare.FS / 343
    whole = delay.astype(int)
    fraction = delay - whole
    gain = coefficient / (4 * np.pi * distance)
    return (*direct, (whole, gain * (1 - fraction)), (whole + 1, gain * fraction))


def run_comparison(direct):
    assert tuple(direct["new_evaluation_seeds"]) == NEW_SEEDS
    parameters = optuna_parameters()
    assert direct["optuna_reference_parameters"] == parameters
    conditions = []
    for previous, direct_cases in zip(direct["comparison"], direct["traces"], strict=True):
        cap = previous["gain_cap"]
        step = direct_cases[0]["settings"]["fixed_step"]
        assert per_seed(direct_cases) == previous["new_per_seed"]
        # Substitute only the plant used by the serial benchmark for both mic sets.
        # Supplying the archived step prevents calibration on the reflected plant.
        with patch.object(compare, "plant", wall_plant):
            reflected = evaluate(cap, step, parameters, previous["selected_factors"], seeds=NEW_SEEDS)
        assert [case["settings"] for case in reflected] == [case["settings"] for case in direct_cases]
        conditions.append({
            "gain_cap": cap,
            "selected_factors": previous["selected_factors"],
            "direct_per_seed": previous["new_per_seed"],
            "reflection_per_seed": per_seed(reflected),
            "direct_summary": previous["new_summary"],
            "reflection_summary": summarize(reflected),
            "reflection_traces": reflected,
        })
    return {
        "wall": "y=0 m",
        "reflection_pressure_coefficient": REFLECTION,
        "seeds": NEW_SEEDS,
        "conditions": conditions,
    }


def plot_comparison(result, path):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    metrics = (
        ("holdout_ac_db", "AC difference (dB)"),
        ("holdout_bz_nmse", "BZ NMSE difference"),
        ("holdout_dz_power", "DZ power difference (%)"),
    )
    for condition, row in zip(result["conditions"], axes, strict=True):
        for axis, (metric, label) in zip(row, metrics, strict=True):
            for group, name, marker, color in (
                ("direct_per_seed", "Direct", "o", "#164e78"),
                ("reflection_per_seed", "Direct + reflection", "s", "#a84613"),
            ):
                cases = condition[group]
                differences = []
                for case in cases:
                    fixed = case["methods"]["fixed_robust"][metric]
                    theoretical = case["methods"]["theoretical"][metric]
                    diff = theoretical - fixed
                    if metric == "holdout_dz_power":
                        diff = 100 * diff / fixed
                    differences.append(diff)
                axis.plot([str(case["seed"])[-2:] for case in cases], differences,
                          linestyle="none", marker=marker, color=color, label=name)
            axis.axhline(0, color="0.35", linewidth=0.9)
            axis.set(title=f"Gain limit {condition['gain_cap']:g}",
                     xlabel="Input seed (last two digits)", ylabel=label)
            axis.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle("Unused microphones | theoretical VSS relative to robust fixed")
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "wall-reflection"}):
        fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    svg = path.read_text(encoding="utf-8")
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direct", type=Path, help="Archived paired direct-only benchmark")
    parser.add_argument("trace", type=Path, help="Output gzip JSON")
    parser.add_argument("figure", type=Path, help="Output SVG")
    args = parser.parse_args()
    direct = json.loads(gzip.decompress(args.direct.read_bytes()))
    result = run_comparison(direct)
    plot_comparison(result, args.figure)
    args.trace.write_bytes(gzip.compress(
        (json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n").encode(),
        mtime=0,
    ))
    print(json.dumps([
        {key: value for key, value in row.items() if key != "reflection_traces"}
        for row in result["conditions"]
    ], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
