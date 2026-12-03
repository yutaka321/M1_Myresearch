import argparse
import os
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OLD_SCRIPT = os.path.join(SCRIPT_DIR, "B4提案法.py")
NEW_SCRIPT = os.path.join(SCRIPT_DIR, "1101_提案法音質計算変更.py")


def load_metrics(npz_path):
    with np.load(npz_path, allow_pickle=True) as data:
        time_key = "time_centers" if "time_centers" in data else "sdr_time"
        time_key = time_key if time_key in data else "time"
        return (
            np.asarray(data["time_centers"] if "time_centers" in data else data[time_key]),
            np.asarray(data["sdr_history"]),
            np.asarray(data["pesq_history"]),
        )


def run_model(script_path):
    namespace = runpy.run_path(script_path, run_name="__main__")
    return (
        np.asarray(namespace["time_centers"], dtype=float),
        np.asarray(namespace["sdr_history"], dtype=float),
        np.asarray(namespace["pesq_history"], dtype=float),
    )


def save_comparison_plots(old_time, old_sdr, old_pesq,
                          new_time, new_sdr, new_pesq):
    old_color = "green"
    new_color = "orange"

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(old_time, old_sdr, color=old_color, linewidth=1.5)
    ax.plot(new_time, new_sdr, color=new_color, linewidth=1.5)
    ax.axvline(30.0, color="red", linestyle=":", linewidth=1.5)
    ax.set_xlim(0.0, 100.0)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_ylim(-5.0, 25.0)
    ax.set_yticks(np.arange(-5, 26, 5))
    ax.grid(axis="both", color="0.75", linestyle="-", linewidth=0.6)
    fig.tight_layout(pad=0.0)
    sdr_path = os.path.join(SCRIPT_DIR, "old_new_model_SDR.png")
    fig.savefig(sdr_path, dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(old_time, old_pesq, color=old_color, linewidth=1.5)
    ax.plot(new_time, new_pesq, color=new_color, linewidth=1.5)
    ax.axvline(30.0, color="red", linestyle=":", linewidth=1.5)
    ax.set_xlim(0.0, 100.0)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_ylim(2.50, 4.60)
    ax.set_yticks(np.arange(2.50, 4.51, 0.25))
    ax.grid(axis="both", color="0.75", linestyle="-", linewidth=0.6)
    fig.tight_layout(pad=0.0)
    pesq_path = os.path.join(SCRIPT_DIR, "old_new_model_PESQ.png")
    fig.savefig(pesq_path, dpi=300)
    plt.close(fig)

    return sdr_path, pesq_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-npz")
    parser.add_argument("--new-npz")
    args = parser.parse_args()

    old_npz = args.old_npz or os.path.join(SCRIPT_DIR, "B4_old_model_sdr_pesq.npz")
    new_npz = args.new_npz or os.path.join(SCRIPT_DIR, "1101_new_model_sdr_pesq.npz")

    if os.path.exists(old_npz):
        old_time, old_sdr, old_pesq = load_metrics(old_npz)
    else:
        print("旧モデルを実行中...")
        old_time, old_sdr, old_pesq = run_model(OLD_SCRIPT)
        np.savez(old_npz,
                 time_centers=old_time, sdr_history=old_sdr,
                 pesq_history=old_pesq)

    if os.path.exists(new_npz):
        new_time, new_sdr, new_pesq = load_metrics(new_npz)
    else:
        print("新モデルを実行中...")
        new_time, new_sdr, new_pesq = run_model(NEW_SCRIPT)
        np.savez(new_npz,
                 time_centers=new_time, sdr_history=new_sdr,
                 pesq_history=new_pesq)

    sdr_path, pesq_path = save_comparison_plots(
        old_time, old_sdr, old_pesq,
        new_time, new_sdr, new_pesq,
    )
    print("SDRグラフ:", sdr_path)
    print("PESQグラフ:", pesq_path)


if __name__ == "__main__":
    main()
