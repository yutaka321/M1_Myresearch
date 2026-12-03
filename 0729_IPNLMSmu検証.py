import os
import time

import japanize_matplotlib  # 日本語表示を有効化
import matplotlib.pyplot as plt
import mir_eval
import numpy as np
import pyroomacoustics as pra
from pesq import pesq
from scipy.fft import fft, ifft
from scipy.signal import butter, lfilter, resample

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PLANT_IDENTIFICATION_DIR = os.path.join(SCRIPT_DIR, "Comparison of Plant Identification")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "comparison_logs", "0729_IPNLMSmu検証")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ▼▼▼【モード選択】▼▼▼
# True: 非定常環境 (指定した時間でプラントが変化)
# False: 定常環境 (プラントは変化しない)
is_non_stationary = True
change_time_s = 30
plot_change_times = [20, 40, 60, 80]
# ▲▲▲▲▲▲▲▲▲▲▲▲▲

# === 0. シミュレーション設定 ===
room_dim = [10, 8, 4]
fs = 4000
c = 343.0
n_speakers = 10

arc_center = np.array([room_dim[0] / 2, 2.5, room_dim[2] / 2])
radius = 1.5
angles = np.linspace(-0.45, 0.45, n_speakers)
speaker_positions = np.array(
    [
        arc_center[0] + radius * np.cos(angles),
        arc_center[1] + radius * np.sin(angles),
        np.full(n_speakers, arc_center[2]),
    ]
).T

fixed_index = n_speakers - 1
fixed_gain = 1 + 0j

M_B = 8
M_D = 8
mic_separation = 0.8
mic_interval = 0.04

mic_line_B = np.linspace(-(M_B - 1) * mic_interval / 2, (M_B - 1) * mic_interval / 2, M_B)
mic_line_D = np.linspace(-(M_D - 1) * mic_interval / 2, (M_D - 1) * mic_interval / 2, M_D)
zone_center_y = arc_center[1] + 2.0
bright_zone_center_1 = np.array([arc_center[0] - mic_separation / 2, zone_center_y, arc_center[2]])
dark_zone_center_1 = np.array([arc_center[0] + mic_separation / 2, zone_center_y, arc_center[2]])
points_A1 = np.array([
    bright_zone_center_1[0] + mic_line_B,
    np.full(M_B, bright_zone_center_1[1]),
    np.full(M_B, bright_zone_center_1[2]),
]).T
points_B1 = np.array([
    dark_zone_center_1[0] + mic_line_D,
    np.full(M_D, dark_zone_center_1[1]),
    np.full(M_D, dark_zone_center_1[2]),
]).T

pos_shift = 0.28
bright_zone_center_2 = bright_zone_center_1 + np.array([0, pos_shift, 0])
dark_zone_center_2 = dark_zone_center_1 + np.array([0, pos_shift, 0])
bright_zone_center_3 = bright_zone_center_2.copy()
dark_zone_center_3 = dark_zone_center_2 + np.array([0, pos_shift, 0])
bright_zone_center_4 = bright_zone_center_3 + np.array([0, pos_shift, 0])
dark_zone_center_4 = dark_zone_center_3.copy()
bright_zone_center_5 = bright_zone_center_4 + np.array([-pos_shift, 0, 0])
dark_zone_center_5 = dark_zone_center_4 + np.array([pos_shift, 0, 0])

points_A2 = np.array([
    bright_zone_center_2[0] + mic_line_B,
    np.full(M_B, bright_zone_center_2[1]),
    np.full(M_B, bright_zone_center_2[2]),
]).T
points_B2 = np.array([
    dark_zone_center_2[0] + mic_line_D,
    np.full(M_D, dark_zone_center_2[1]),
    np.full(M_D, dark_zone_center_2[2]),
]).T
points_A3 = np.array([
    bright_zone_center_3[0] + mic_line_B,
    np.full(M_B, bright_zone_center_3[1]),
    np.full(M_B, bright_zone_center_3[2]),
]).T
points_B3 = np.array([
    dark_zone_center_3[0] + mic_line_D,
    np.full(M_D, dark_zone_center_3[1]),
    np.full(M_D, dark_zone_center_3[2]),
]).T
points_A4 = np.array([
    bright_zone_center_4[0] + mic_line_B,
    np.full(M_B, bright_zone_center_4[1]),
    np.full(M_B, bright_zone_center_4[2]),
]).T
points_B4 = np.array([
    dark_zone_center_4[0] + mic_line_D,
    np.full(M_D, dark_zone_center_4[1]),
    np.full(M_D, dark_zone_center_4[2]),
]).T
points_A5 = np.array([
    bright_zone_center_5[0] + mic_line_B,
    np.full(M_B, bright_zone_center_5[1]),
    np.full(M_B, bright_zone_center_5[2]),
]).T
points_B5 = np.array([
    dark_zone_center_5[0] + mic_line_D,
    np.full(M_D, dark_zone_center_5[1]),
    np.full(M_D, dark_zone_center_5[2]),
]).T

mic_locations = np.vstack((
    points_A1, points_B1,
    points_A2, points_B2,
    points_A3, points_B3,
    points_A4, points_B4,
    points_A5, points_B5,
)).T

L = 128
L_fft = 2 * L
hop_size = L
zone_mic_count = M_B + M_D
T = 100
n_samples = int(T * fs)

fixed_step_size = 0.1
mu_plant_values = [0.1, 0.2, 0.4, 0.7, 1.0]
mu_plant_labels = [f"mu_plant={value:.1f}" for value in mu_plant_values]

mu_plant = 1.0
ipnlms_alpha = 1.0
alpha = 2.0
delta_norm = 1e-5
forgetting_factor = 0.85
epsilon = 1e-12


def butter_bandpass_filter(data, lowcut, highcut, fs_value, order=6):
    nyq = 0.5 * fs_value
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return lfilter(b, a, data)


def get_per_mic_rir(s_all_mics, n_speakers_value, m_zone, max_len):
    s_per_mic = np.zeros((m_zone, n_speakers_value, max_len))
    for m_idx in range(m_zone):
        for s_idx in range(n_speakers_value):
            rir = s_all_mics[m_idx][s_idx]
            len_to_copy = min(len(rir), max_len)
            s_per_mic[m_idx, s_idx, :len_to_copy] = rir[:len_to_copy]
    return s_per_mic


def build_simulation_assets():
    print("--- 1. RIR計算 (Position 1〜5) ---")
    start_time_rir = time.time()
    room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
    for pos in speaker_positions:
        room.add_source(pos)
    room.add_microphone_array(mic_locations)
    room.compute_rir()
    end_time_rir = time.time()
    print(f"RIR計算完了。 (所要時間: {end_time_rir - start_time_rir:.4f}秒)")

    rir_groups = [room.rir[i * zone_mic_count:(i + 1) * zone_mic_count] for i in range(5)]
    rir_A1 = rir_groups[0][:M_B]
    rir_B1 = rir_groups[0][M_B:]
    rir_A2 = rir_groups[1][:M_B]
    rir_B2 = rir_groups[1][M_B:]
    rir_A3 = rir_groups[2][:M_B]
    rir_B3 = rir_groups[2][M_B:]
    rir_A4 = rir_groups[3][:M_B]
    rir_B4 = rir_groups[3][M_B:]
    rir_A5 = rir_groups[4][:M_B]
    rir_B5 = rir_groups[4][M_B:]

    max_rir_len = 0
    for rir_list_pos in room.rir:
        for rir_list in rir_list_pos:
            if len(rir_list) > max_rir_len:
                max_rir_len = len(rir_list)
    max_len_L = min(max_rir_len, L)

    assets = {
        "H_A1_true": fft(get_per_mic_rir(rir_A1, n_speakers, M_B, max_len_L), n=L_fft, axis=2),
        "H_B1_true": fft(get_per_mic_rir(rir_B1, n_speakers, M_D, max_len_L), n=L_fft, axis=2),
        "H_A2_true": fft(get_per_mic_rir(rir_A2, n_speakers, M_B, max_len_L), n=L_fft, axis=2),
        "H_B2_true": fft(get_per_mic_rir(rir_B2, n_speakers, M_D, max_len_L), n=L_fft, axis=2),
        "H_A3_true": fft(get_per_mic_rir(rir_A3, n_speakers, M_B, max_len_L), n=L_fft, axis=2),
        "H_B3_true": fft(get_per_mic_rir(rir_B3, n_speakers, M_D, max_len_L), n=L_fft, axis=2),
        "H_A4_true": fft(get_per_mic_rir(rir_A4, n_speakers, M_B, max_len_L), n=L_fft, axis=2),
        "H_B4_true": fft(get_per_mic_rir(rir_B4, n_speakers, M_D, max_len_L), n=L_fft, axis=2),
        "H_A5_true": fft(get_per_mic_rir(rir_A5, n_speakers, M_B, max_len_L), n=L_fft, axis=2),
        "H_B5_true": fft(get_per_mic_rir(rir_B5, n_speakers, M_D, max_len_L), n=L_fft, axis=2),
    }
    return assets


print("\n音源: 帯域ホワイトノイズ (100-1000Hz)")
np.random.seed(42)
white_noise = np.random.randn(n_samples)
source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)

assets = build_simulation_assets()


def run_single_experiment(mu_plant_value, shared_assets):
    print(f"\n--- 実験開始: mu_plant = {mu_plant_value:.1f} ---")
    w_initial = np.zeros((n_speakers, L))
    w_initial[:, 0] = 1.0
    W = fft(w_initial, n=L_fft, axis=1)

    H_A_model = np.copy(shared_assets["H_A1_true"])
    H_B_model = np.copy(shared_assets["H_B1_true"])

    desired_signal_B = np.zeros(n_samples)
    x_buffer = np.zeros(L_fft)
    n_blocks = (n_samples - hop_size) // hop_size + 1
    blocks_per_second = fs // hop_size

    error_history_A = []
    error_history_B = []
    ac_history = []
    ident_error_history_A = []
    ident_error_history_B = []
    ident_time_history = []
    reference_signal_full = []
    output_signal_full = []
    dark_output_signal_full = []

    mu_amplitude_history = []
    mu_phase_history = []
    block_execution_times = []
    second_execution_times = []

    power_time_avg_control = np.zeros(L_fft)

    print(f"2段階FDAF(Overlap-Save)適応処理を開始します... (ブロック数: {n_blocks})")
    print(f"固定ステップサイズ: {fixed_step_size:.3f}")
    if is_non_stationary:
        print(f"注意: {plot_change_times}秒で環境が変化します。")

    for i in range(n_blocks):
        block_start_time = time.time()
        current_time = i * hop_size / fs

        if is_non_stationary:
            if current_time >= 80.0:
                H_A_true, H_B_true = shared_assets["H_A5_true"], shared_assets["H_B5_true"]
            elif current_time >= 60.0:
                H_A_true, H_B_true = shared_assets["H_A4_true"], shared_assets["H_B4_true"]
            elif current_time >= 40.0:
                H_A_true, H_B_true = shared_assets["H_A3_true"], shared_assets["H_B3_true"]
            elif current_time >= 20.0:
                H_A_true, H_B_true = shared_assets["H_A2_true"], shared_assets["H_B2_true"]
            else:
                H_A_true, H_B_true = shared_assets["H_A1_true"], shared_assets["H_B1_true"]
        else:
            H_A_true, H_B_true = shared_assets["H_A1_true"], shared_assets["H_B1_true"]

        mu_amplitude_vec = np.full(L_fft, fixed_step_size)
        mu_phase_vec = np.full(L_fft, fixed_step_size)
        mu_amplitude_history.append(fixed_step_size)
        mu_phase_history.append(fixed_step_size)

        start = i * hop_size
        x_buffer[:hop_size] = x_buffer[hop_size:]
        x_buffer[hop_size:] = source_signal[start:start + hop_size]
        X = fft(x_buffer, n=L_fft)
        U = W * X

        p_A_time_block = ifft(np.sum(H_A_true * U[np.newaxis, :, :], axis=1), axis=1).real
        p_B_time_block = ifft(np.sum(H_B_true * U[np.newaxis, :, :], axis=1), axis=1).real
        P_A_observed = fft(p_A_time_block, axis=1)
        P_B_observed = fft(p_B_time_block, axis=1)

        p_model_A_freq = np.sum(H_A_model * U[np.newaxis, :, :], axis=1)
        p_model_B_freq = np.sum(H_B_model * U[np.newaxis, :, :], axis=1)
        E_ident_A = P_A_observed - p_model_A_freq
        E_ident_B = P_B_observed - p_model_B_freq

        ident_time_history.append(current_time)
        ident_error_history_A.append(np.mean(np.abs(E_ident_A) ** 2))
        ident_error_history_B.append(np.mean(np.abs(E_ident_B) ** 2))

        abs_H_A = np.abs(H_A_model)
        abs_H_B = np.abs(H_B_model)
        sum_abs_H_A = np.sum(abs_H_A, axis=1, keepdims=True)
        sum_abs_H_B = np.sum(abs_H_B, axis=1, keepdims=True)

        K_A = (
            (1.0 - ipnlms_alpha) / (2.0 * n_speakers)
            + ((1.0 + ipnlms_alpha) * abs_H_A) / (2.0 * sum_abs_H_A + epsilon)
        )
        K_B = (
            (1.0 - ipnlms_alpha) / (2.0 * n_speakers)
            + ((1.0 + ipnlms_alpha) * abs_H_B) / (2.0 * sum_abs_H_B + epsilon)
        )

        weighted_power_A = np.sum(K_A * (np.abs(U)[np.newaxis, :, :] ** 2), axis=1)
        weighted_power_B = np.sum(K_B * (np.abs(U)[np.newaxis, :, :] ** 2), axis=1)

        H_A_model += (
            (mu_plant_value / (weighted_power_A + delta_norm))[:, np.newaxis, :]
            * (K_A * np.conj(U)[np.newaxis, :, :] * E_ident_A[:, np.newaxis, :])
        )
        H_B_model += (
            (mu_plant_value / (weighted_power_B + delta_norm))[:, np.newaxis, :]
            * (K_B * np.conj(U)[np.newaxis, :, :] * E_ident_B[:, np.newaxis, :])
        )

        d_A_primary_control_freq = H_A_true[:, fixed_index, :] * X
        d_A_primary_control_time = ifft(d_A_primary_control_freq, axis=1).real
        d_A_primary_control_valid = d_A_primary_control_time[:, hop_size:]
        d_B_block_os = desired_signal_B[start:start + hop_size]

        p_A_valid_time = p_A_time_block[:, hop_size:]
        p_B_valid_time = p_B_time_block[:, hop_size:]

        dark_output_signal_full.append(p_B_valid_time[0, :].copy())

        e_A_block = d_A_primary_control_valid - p_A_valid_time
        e_B_block = d_B_block_os - p_B_valid_time

        E_A_control = fft(np.hstack([np.zeros((M_B, hop_size)), e_A_block]), n=L_fft)
        E_B_control = fft(np.hstack([np.zeros((M_D, hop_size)), e_B_block]), n=L_fft)

        bright_reference = np.maximum(np.mean(np.abs(d_A_primary_control_valid)), epsilon)
        bright_diff_ratio = np.mean(np.abs(e_A_block)) / bright_reference
        dark_diff_ratio = np.mean(np.abs(p_B_valid_time)) / bright_reference

        X_filtered_A_per_mic = H_A_model * X
        X_filtered_B_per_mic = H_B_model * X
        grad_A_per_mic = np.conj(X_filtered_A_per_mic) * E_A_control[:, np.newaxis, :]
        grad_B_per_mic = np.conj(X_filtered_B_per_mic) * E_B_control[:, np.newaxis, :]
        grad_A = np.sum(grad_A_per_mic, axis=0)
        grad_B = np.sum(grad_B_per_mic, axis=0)

        inst_power_A = np.sum(np.abs(X_filtered_A_per_mic) ** 2, axis=(0, 1))
        inst_power_B = np.sum(np.abs(X_filtered_B_per_mic) ** 2, axis=(0, 1))
        current_power = inst_power_A + alpha * inst_power_B
        power_time_avg_control = forgetting_factor * power_time_avg_control + (1 - forgetting_factor) * current_power

        W_amplitude = np.abs(W) + epsilon
        W_phase = np.angle(W)
        gradient_complex = -1 * grad_A + alpha * grad_B
        W_normalized = W / (W_amplitude + epsilon)
        gradient_amplitude = np.real(gradient_complex * np.conj(W_normalized))
        gradient_phase = np.imag(gradient_complex * np.conj(W_normalized))
        mu_amplitude_normalized = mu_amplitude_vec / (delta_norm + power_time_avg_control)
        mu_phase_normalized = mu_phase_vec / (delta_norm + power_time_avg_control)
        W_amplitude_new = W_amplitude + mu_amplitude_normalized * gradient_amplitude
        W_phase_new = W_phase + mu_phase_normalized * gradient_phase
        W_amplitude_new = np.maximum(W_amplitude_new, epsilon)
        W_amplitude_new = np.minimum(W_amplitude_new, 2.0)
        W = W_amplitude_new * np.exp(1j * W_phase_new)
        W[fixed_index, :] = fixed_gain

        w_time_current = ifft(W, n=L_fft, axis=1).real[:, :L]
        ac_block = 10 * np.log10((np.mean(p_A_valid_time ** 2) / (np.mean(p_B_valid_time ** 2) + epsilon)) + epsilon)
        ac_history.append(ac_block)
        error_history_A.append(np.mean(e_A_block ** 2))
        error_history_B.append(np.mean(e_B_block ** 2))
        reference_signal_full.append(d_A_primary_control_valid[0, :].copy())
        output_signal_full.append(p_A_valid_time[0, :].copy())

        block_end_time = time.time()
        block_execution_time = block_end_time - block_start_time
        block_execution_times.append(block_execution_time)

        if i > 0 and (i + 1) % blocks_per_second == 0:
            second_exec_time = np.sum(block_execution_times[-blocks_per_second:])
            second_execution_times.append(second_exec_time)
            avg_ac_last_second = np.mean(ac_history[-blocks_per_second:])
            avg_error_A_db = 10 * np.log10(np.mean(error_history_A[-blocks_per_second:]) + epsilon)
            avg_error_B_db = 10 * np.log10(np.mean(error_history_B[-blocks_per_second:]) + epsilon)
            print(
                f"経過時間 {current_time + 1:.0f}秒, AC: {avg_ac_last_second:.2f} dB, "
                f"誤差(BZ){avg_error_A_db:.2f} dB, (DZ){avg_error_B_db:.2f} dB, "
                f"処理時間: {second_exec_time * 1000:.2f} ms"
            )

    total_fdaf_time = time.time() - 0.0
    print(f"mu_plant={mu_plant_value:.1f} のFDAF適応完了。")

    reference_full = np.concatenate(reference_signal_full)
    output_full = np.concatenate(output_signal_full)
    window_length = int(1.0 * fs)
    hop_length = int(0.5 * fs)
    sdr_history = []
    pesq_history = []
    time_centers = []
    n_windows = (len(reference_full) - window_length) // hop_length + 1

    print(f"SDR/PESQ計算中... (ウィンドウ数: {n_windows})")
    for w_idx in range(n_windows):
        start_idx = w_idx * hop_length
        end_idx = start_idx + window_length
        if end_idx > len(reference_full):
            break

        ref_window = reference_full[start_idx:end_idx]
        out_window = output_full[start_idx:end_idx]
        ref_window_filtered = butter_bandpass_filter(ref_window, 100.0, 1000.0, fs)
        out_window_filtered = butter_bandpass_filter(out_window, 100.0, 1000.0, fs)
        time_center = (start_idx + end_idx) / 2 / fs
        time_centers.append(time_center)

        try:
            sdr_val, _, _, _ = mir_eval.separation.bss_eval_sources(
                ref_window_filtered.reshape(1, -1),
                out_window_filtered.reshape(1, -1),
                compute_permutation=False,
            )
            sdr_history.append(sdr_val[0])
        except Exception:
            sdr_history.append(np.nan)

        try:
            ref_8k = resample(ref_window_filtered, len(ref_window_filtered) * 2)
            out_8k = resample(out_window_filtered, len(out_window_filtered) * 2)
            pesq_val = pesq(8000, ref_8k, out_8k, "nb")
            pesq_history.append(pesq_val)
        except Exception as exc:
            pesq_history.append(np.nan)
            if w_idx == 0:
                print(f"PESQ計算エラー: {exc}")

    print("SDR/PESQ計算完了。")

    return {
        "mu_plant": mu_plant_value,
        "time_ac": np.arange(len(ac_history)) * hop_size / fs,
        "ac_history": np.array(ac_history),
        "time_sdr_pesq": np.array(time_centers),
        "sdr_history": np.array(sdr_history),
        "pesq_history": np.array(pesq_history),
        "time_ident": np.array(ident_time_history),
        "ident_error_bright": np.array(ident_error_history_A),
        "ident_error_dark": np.array(ident_error_history_B),
        "block_execution_times": np.array(block_execution_times),
        "second_execution_times": np.array(second_execution_times),
    }


results = []
for mu_value in mu_plant_values:
    results.append(run_single_experiment(mu_value, assets))

os.makedirs(PLANT_IDENTIFICATION_DIR, exist_ok=True)
summary_save_path = os.path.join(OUTPUT_DIR, "0729_IPNLMSmu検証_results.npz")
np.savez_compressed(
    summary_save_path,
    mu_plant_values=np.array(mu_plant_values),
    ac_histories=np.array([result["ac_history"] for result in results], dtype=object),
    time_ac=np.array([result["time_ac"] for result in results], dtype=object),
    sdr_histories=np.array([result["sdr_history"] for result in results], dtype=object),
    pesq_histories=np.array([result["pesq_history"] for result in results], dtype=object),
    time_sdr_pesq=np.array([result["time_sdr_pesq"] for result in results], dtype=object),
    ident_time=np.array([result["time_ident"] for result in results], dtype=object),
    ident_error_bright=np.array([result["ident_error_bright"] for result in results], dtype=object),
    ident_error_dark=np.array([result["ident_error_dark"] for result in results], dtype=object),
)
print(f"比較用の集約データを保存: {summary_save_path}")

colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(results)))

# === 1. ACの重ね合わせ ===
fig_ac, ax_ac = plt.subplots(figsize=(10, 5))
for idx, result in enumerate(results):
    ax_ac.plot(
        result["time_ac"],
        result["ac_history"],
        label=mu_plant_labels[idx],
        color=colors[idx],
        linewidth=1.8,
    )
if is_non_stationary:
    for idx, t in enumerate(plot_change_times):
        ax_ac.axvline(x=t, color="black", linestyle="--", linewidth=1.0, alpha=0.5, label="プラント変化" if idx == 0 else None)
ax_ac.set_xlabel("時間 [s]")
ax_ac.set_ylabel("AC [dB]")
ax_ac.set_title("mu_plant別の音響コントラスト(AC)推移")
ax_ac.grid(True, alpha=0.3)
ax_ac.legend(loc="best")
fig_ac.tight_layout()
ac_output_path = os.path.join(OUTPUT_DIR, "0729_IPNLMSmu検証_AC.png")
fig_ac.savefig(ac_output_path, dpi=300, bbox_inches="tight")
print(f"AC比較グラフを保存: {ac_output_path}")

# === 2. SDR/PESQの重ね合わせ ===
fig_sdr_pesq, (ax_sdr, ax_pesq) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for idx, result in enumerate(results):
    ax_sdr.plot(
        result["time_sdr_pesq"],
        result["sdr_history"],
        label=mu_plant_labels[idx],
        color=colors[idx],
        linewidth=1.8,
    )
    ax_pesq.plot(
        result["time_sdr_pesq"],
        result["pesq_history"],
        label=mu_plant_labels[idx],
        color=colors[idx],
        linewidth=1.8,
    )

if is_non_stationary:
    for idx, t in enumerate(plot_change_times):
        ax_sdr.axvline(x=t, color="black", linestyle="--", linewidth=1.0, alpha=0.5, label="プラント変化" if idx == 0 else None)
        ax_pesq.axvline(x=t, color="black", linestyle="--", linewidth=1.0, alpha=0.5, label="プラント変化" if idx == 0 else None)

ax_sdr.set_ylabel("SDR [dB]")
ax_sdr.set_title("mu_plant別のSDR/PESQ推移")
ax_sdr.grid(True, alpha=0.3)
ax_sdr.legend(loc="best")

ax_pesq.set_xlabel("時間 [s]")
ax_pesq.set_ylabel("PESQ")
ax_pesq.grid(True, alpha=0.3)
ax_pesq.legend(loc="best")
fig_sdr_pesq.tight_layout()
sdr_pesq_output_path = os.path.join(OUTPUT_DIR, "0729_IPNLMSmu検証_SDR_PESQ.png")
fig_sdr_pesq.savefig(sdr_pesq_output_path, dpi=300, bbox_inches="tight")
print(f"SDR/PESQ比較グラフを保存: {sdr_pesq_output_path}")

# === 3. プラント同定誤差の重ね合わせ ===
fig_ident, (ax_ident_b, ax_ident_d) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for idx, result in enumerate(results):
    ax_ident_b.plot(
        result["time_ident"],
        10.0 * np.log10(result["ident_error_bright"] + epsilon),
        label=mu_plant_labels[idx],
        color=colors[idx],
        linewidth=1.8,
    )
    ax_ident_d.plot(
        result["time_ident"],
        10.0 * np.log10(result["ident_error_dark"] + epsilon),
        label=mu_plant_labels[idx],
        color=colors[idx],
        linewidth=1.8,
    )

if is_non_stationary:
    for idx, t in enumerate(plot_change_times):
        ax_ident_b.axvline(x=t, color="black", linestyle="--", linewidth=1.0, alpha=0.5, label="プラント変化" if idx == 0 else None)
        ax_ident_d.axvline(x=t, color="black", linestyle="--", linewidth=1.0, alpha=0.5, label="プラント変化" if idx == 0 else None)

ax_ident_b.set_ylabel("同定誤差 [dB]")
ax_ident_b.set_title("mu_plant別のプラント同定誤差推移")
ax_ident_b.grid(True, alpha=0.3)
ax_ident_b.legend(loc="best")

ax_ident_d.set_xlabel("時間 [s]")
ax_ident_d.set_ylabel("同定誤差 [dB]")
ax_ident_d.grid(True, alpha=0.3)
ax_ident_d.legend(loc="best")
fig_ident.tight_layout()
ident_output_path = os.path.join(OUTPUT_DIR, "0729_IPNLMSmu検証_plant_identification_error.png")
fig_ident.savefig(ident_output_path, dpi=300, bbox_inches="tight")
print(f"プラント同定誤差比較グラフを保存: {ident_output_path}")

plt.show()
