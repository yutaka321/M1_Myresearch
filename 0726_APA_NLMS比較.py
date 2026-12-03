import os

import matplotlib.pyplot as plt
import numpy as np
import japanize_matplotlib  # 日本語表示を有効化


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMPARISON_DIR = os.path.join(SCRIPT_DIR, "comparison_logs")


def _candidate_paths(filename: str) -> list[str]:
    return [
        os.path.join(COMPARISON_DIR, filename),
        os.path.join(SCRIPT_DIR, filename),
    ]


def _load_metrics(label: str, candidates: list[str]) -> dict[str, np.ndarray]:
    for path in candidates:
        if os.path.exists(path):
            with np.load(path, allow_pickle=True) as data:
                loaded = {key: data[key] for key in data.files}
            loaded["source_path"] = np.array(path)
            return loaded
    raise FileNotFoundError(f"{label} の比較用npzが見つかりません: {candidates}")


def _to_1d_float(array: np.ndarray) -> np.ndarray:
    return np.asarray(array, dtype=float).reshape(-1)


def _method_label(metrics: dict[str, np.ndarray], fallback: str) -> str:
    method = metrics.get("method")
    if method is None:
        return fallback
    value = np.asarray(method).reshape(-1)
    if value.size == 0:
        return fallback
    try:
        return str(value[0].item())
    except Exception:
        return str(value[0])


apa = _load_metrics("APA", _candidate_paths("0719_APA_metrics.npz"))
vss = _load_metrics("VSS排除", _candidate_paths("0706_VSS排除_metrics.npz"))

apa_label = _method_label(apa, "APA")
vss_label = _method_label(vss, "VSS排除")

eps = 1e-12
plot_change_times = [20, 40, 60, 80]

fig, axes = plt.subplots(5, 1, figsize=(13, 18), sharex=False)


def _add_change_lines(ax):
    for idx, t in enumerate(plot_change_times):
        ax.axvline(x=t, color="black", linestyle="--", linewidth=1.0, alpha=0.5, label="プラント変化" if idx == 0 else None)


def _plot_overlay(ax, x1, y1, x2, y2, ylabel, title, legend_loc="best", log_scale=False):
    y1 = _to_1d_float(y1)
    y2 = _to_1d_float(y2)
    x1 = _to_1d_float(x1)
    x2 = _to_1d_float(x2)

    if log_scale:
        y1 = 10.0 * np.log10(np.maximum(y1, eps))
        y2 = 10.0 * np.log10(np.maximum(y2, eps))

    ax.plot(x1, y1, label=apa_label, color="tab:blue", linewidth=1.8)
    ax.plot(x2, y2, label=vss_label, color="tab:orange", linewidth=1.8, linestyle="--")
    _add_change_lines(ax)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc=legend_loc)


_plot_overlay(
    axes[0],
    apa["time_ac"],
    apa["ac_history"],
    vss["time_ac"],
    vss["ac_history"],
    "AC [dB]",
    "音響コントラスト(AC)の推移比較",
)

_plot_overlay(
    axes[1],
    apa["time_sdr_pesq"],
    apa["sdr_history"],
    vss["time_sdr_pesq"],
    vss["sdr_history"],
    "SDR [dB]",
    "SDRの時間推移比較",
)

_plot_overlay(
    axes[2],
    apa["time_sdr_pesq"],
    apa["pesq_history"],
    vss["time_sdr_pesq"],
    vss["pesq_history"],
    "PESQ",
    "PESQの時間推移比較",
)

_plot_overlay(
    axes[3],
    apa["time_ident"],
    apa["ident_error_bright"],
    vss["time_ident"],
    vss["ident_error_bright"],
    "同定誤差パワー [dB]",
    "プラント同定誤差の推移比較（ブライトゾーン）",
    log_scale=True,
)

_plot_overlay(
    axes[4],
    apa["time_ident"],
    apa["ident_error_dark"],
    vss["time_ident"],
    vss["ident_error_dark"],
    "同定誤差パワー [dB]",
    "プラント同定誤差の推移比較（ダークゾーン）",
    log_scale=True,
)

axes[4].set_xlabel("時間 [s]")
for ax in axes:
    if ax is not axes[4]:
        ax.set_xlabel("時間 [s]")

fig.suptitle("APA と VSS排除の比較", fontsize=16, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.98])

output_path = os.path.join(COMPARISON_DIR, "0726_APA_NLMS比較.png")
os.makedirs(COMPARISON_DIR, exist_ok=True)
fig.savefig(output_path, dpi=300, bbox_inches="tight")
print(f"比較グラフを保存: {output_path}")

plt.show()