import os
import runpy
import contextlib
import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import japanize_matplotlib  # 日本語表示を有効化

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
comparison_logs_dir = os.path.join(SCRIPT_DIR, "comparison_logs")
os.makedirs(comparison_logs_dir, exist_ok=True)

script_specs = [
    ("パワー+コヒーレンス", os.path.join(SCRIPT_DIR, "0519_誤差パワー+コヒーレンス誤差.py"), "tab:blue"),
    ("パワーのみ", os.path.join(SCRIPT_DIR, "0519_比較用誤差パワーのみ.py"), "tab:orange"),
]


def extract_series(script_path: str):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        namespace = runpy.run_path(script_path)
    plt.close("all")

    ac_history = np.asarray(namespace.get("ac_history", []), dtype=float)
    sdr_history = np.asarray(namespace.get("sdr_history", []), dtype=float)
    pesq_history = np.asarray(namespace.get("pesq_history", []), dtype=float)
    phase_error_history = np.asarray(namespace.get("phase_error_history", []), dtype=float)

    fs = float(namespace.get("fs", 1.0))
    hop_size = float(namespace.get("hop_size", 1.0))
    ac_time = np.asarray(namespace.get("time_axis_ac", np.arange(len(ac_history)) * hop_size / fs), dtype=float)
    sdr_time = np.asarray(namespace.get("time_centers", np.arange(len(sdr_history)) * 0.5), dtype=float)
    phase_time = np.arange(len(phase_error_history)) * hop_size / fs if len(phase_error_history) > 0 else np.array([])
    change_time_s = namespace.get("change_time_s", None)

    return {
        "ac_time": ac_time,
        "ac_history": ac_history,
        "sdr_time": sdr_time,
        "sdr_history": sdr_history,
        "pesq_history": pesq_history,
        "phase_time": phase_time,
        "phase_error_history": phase_error_history,
        "change_time_s": change_time_s,
    }


loaded = []
for label, script_path, color in script_specs:
    if not os.path.exists(script_path):
        raise FileNotFoundError(f"スクリプトが見つかりません: {script_path}")
    loaded.append((label, color, extract_series(script_path)))

change_time_candidates = [data["change_time_s"] for _, _, data in loaded if data["change_time_s"] is not None]
change_time_s = change_time_candidates[0] if change_time_candidates else None

fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=False)
fig_phase, ax_phase = plt.subplots(figsize=(12, 4), sharex=False)

# 先にパワーのみを描き、その後にパワー+コヒーレンスを前面へ描画して見えるようにする
plot_order = [1, 0]
for idx in plot_order:
    label, color, data = loaded[idx]
    if label == "パワー+コヒーレンス":
        line_kwargs = dict(linewidth=2.5, linestyle="--", marker="o", markersize=2.5, markevery=12, zorder=3)
    else:
        line_kwargs = dict(linewidth=2.0, linestyle="-", alpha=0.85, zorder=2)
    axes[0].plot(data["ac_time"], data["ac_history"], label=label, color=color, **line_kwargs)
    axes[1].plot(data["sdr_time"], data["sdr_history"], label=label, color=color, **line_kwargs)
    axes[2].plot(data["sdr_time"], data["pesq_history"], label=label, color=color, **line_kwargs)
    if len(data["phase_error_history"]) > 0:
        ax_phase.plot(data["phase_time"], data["phase_error_history"], label=label, color=color, **line_kwargs)

if len(loaded) == 2:
    base_label, _, base_data = loaded[1]
    comp_label, _, comp_data = loaded[0]
    ac_delta = np.asarray(comp_data["ac_history"]) - np.asarray(base_data["ac_history"])
    sdr_delta = np.asarray(comp_data["sdr_history"]) - np.asarray(base_data["sdr_history"])
    pesq_delta = np.asarray(comp_data["pesq_history"]) - np.asarray(base_data["pesq_history"])
    phase_delta = np.asarray(comp_data["phase_error_history"]) - np.asarray(base_data["phase_error_history"]) if len(comp_data["phase_error_history"]) > 0 and len(base_data["phase_error_history"]) > 0 else np.array([])
    
    print(f"AC差分(パワー+コヒーレンス - パワーのみ): 平均={np.nanmean(ac_delta):.6f}, 最大絶対値={np.nanmax(np.abs(ac_delta)):.6f}")
    print(f"SDR差分(パワー+コヒーレンス - パワーのみ): 平均={np.nanmean(sdr_delta):.6f}, 最大絶対値={np.nanmax(np.abs(sdr_delta)):.6f}")
    print(f"PESQ差分(パワー+コヒーレンス - パワーのみ): 平均={np.nanmean(pesq_delta):.6f}, 最大絶対値={np.nanmax(np.abs(pesq_delta)):.6f}")
    if len(phase_delta) > 0:
        print(f"位相ずれ差分(パワー+コヒーレンス - パワーのみ): 平均={np.nanmean(phase_delta):.6f}, 最大絶対値={np.nanmax(np.abs(phase_delta)):.6f}")

    fig_diff, axes_diff = plt.subplots(3, 1, figsize=(12, 9), sharex=False)
    fig_diff_phase, ax_diff_phase = plt.subplots(figsize=(12, 4), sharex=False)
    axes_diff[0].plot(loaded[0][2]["ac_time"], ac_delta, color="tab:green", linewidth=2)
    axes_diff[1].plot(loaded[0][2]["sdr_time"], sdr_delta, color="tab:green", linewidth=2)
    axes_diff[2].plot(loaded[0][2]["sdr_time"], pesq_delta, color="tab:green", linewidth=2)
    if len(phase_delta) > 0:
        ax_diff_phase.plot(loaded[0][2]["phase_time"], phase_delta, color="tab:green", linewidth=2)
    
    if change_time_s is not None:
        for ax in axes_diff:
            if len(ax.get_lines()) > 0:
                ax.axvline(change_time_s, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
        if len(phase_delta) > 0 and len(ax_diff_phase.get_lines()) > 0:
            ax_diff_phase.axvline(change_time_s, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
    
    axes_diff[0].set_title("AC 差分 (パワー+コヒーレンス - パワーのみ)")
    axes_diff[0].set_ylabel("AC差分 [dB]")
    axes_diff[0].grid(True, alpha=0.3)
    axes_diff[1].set_title("SDR 差分 (パワー+コヒーレンス - パワーのみ)")
    axes_diff[1].set_ylabel("SDR差分 [dB]")
    axes_diff[1].grid(True, alpha=0.3)
    axes_diff[2].set_title("PESQ 差分 (パワー+コヒーレンス - パワーのみ)")
    axes_diff[2].set_xlabel("時間 [s]")
    axes_diff[2].set_ylabel("PESQ差分")
    axes_diff[2].grid(True, alpha=0.3)
    if len(phase_delta) > 0:
        ax_diff_phase.set_title("位相ずれ差分 (パワー+コヒーレンス - パワーのみ)")
        ax_diff_phase.set_xlabel("時間 [s]")
        ax_diff_phase.set_ylabel("位相ずれ差分 [度]")
        ax_diff_phase.grid(True, alpha=0.3)
    
    fig_diff.tight_layout(rect=[0, 0.01, 1, 0.97])
    diff_output_path = os.path.join(comparison_logs_dir, "0519_推移比較_差分.png")
    fig_diff.savefig(diff_output_path, dpi=300, bbox_inches="tight")
    print(f"差分グラフを保存しました: {diff_output_path}")
    plt.close(fig_diff)
    
    if len(phase_delta) > 0:
        fig_diff_phase.tight_layout(rect=[0, 0.01, 1, 0.97])
        diff_phase_output_path = os.path.join(comparison_logs_dir, "0519_推移比較_差分_位相ずれ.png")
        fig_diff_phase.savefig(diff_phase_output_path, dpi=300, bbox_inches="tight")
        print(f"位相ずれ差分グラフを保存しました: {diff_phase_output_path}")
        plt.close(fig_diff_phase)

if change_time_s is not None:
    for ax in axes:
        if len(ax.get_lines()) > 0:
            ax.axvline(change_time_s, color="red", linestyle="--", linewidth=1.5, alpha=0.7, label="プラント変化")
    if len(ax_phase.get_lines()) > 0:
        ax_phase.axvline(change_time_s, color="red", linestyle="--", linewidth=1.5, alpha=0.7, label="プラント変化")

axes[0].set_title("AC の時間推移比較")
axes[0].set_ylabel("AC [dB]")
axes[0].grid(True, alpha=0.3)
axes[0].legend(loc="best")

axes[1].set_title("SDR の時間推移比較")
axes[1].set_ylabel("SDR [dB]")
axes[1].grid(True, alpha=0.3)
axes[1].legend(loc="best")

axes[2].set_title("PESQ の時間推移比較")
axes[2].set_xlabel("時間 [s]")
axes[2].set_ylabel("PESQ")
axes[2].grid(True, alpha=0.3)
axes[2].legend(loc="best")

ax_phase.set_title("位相ずれの時間推移比較")
ax_phase.set_xlabel("時間 [s]")
ax_phase.set_ylabel("位相ずれ [度]")
ax_phase.grid(True, alpha=0.3)
ax_phase.legend(loc="best")

fig.suptitle("コスト関数比較: パワー+コヒーレンス vs パワーのみ (AC/SDR/PESQ)", fontsize=14, fontweight="bold")
fig.tight_layout(rect=[0, 0.01, 1, 0.97])

output_path = os.path.join(comparison_logs_dir, "0519_推移比較.png")
fig.savefig(output_path, dpi=300, bbox_inches="tight")
print(f"比較グラフを保存しました: {output_path}")
plt.close(fig)

fig_phase.tight_layout(rect=[0, 0.01, 1, 0.97])
phase_output_path = os.path.join(comparison_logs_dir, "0519_推移比較_位相ずれ.png")
fig_phase.savefig(phase_output_path, dpi=300, bbox_inches="tight")
print(f"位相ずれグラフを保存しました: {phase_output_path}")
plt.close(fig_phase)
