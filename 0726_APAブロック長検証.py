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


# ▼▼▼ シミュレーション条件 ▼▼▼
is_non_stationary = True
change_time_s = 30
plot_change_times = [20, 40, 60, 80]

room_dim = [10, 8, 4]
fs = 4000
c = 343.0
n_speakers = 10

arc_center = np.array([room_dim[0] / 2, 2.5, room_dim[2] / 2])
radius = 1.5
angles = np.linspace(-0.45, 0.45, n_speakers)
speaker_positions = np.array([
    arc_center[0] + radius * np.cos(angles),
    arc_center[1] + radius * np.sin(angles),
    np.full(n_speakers, arc_center[2]),
]).T

fixed_index = n_speakers - 1
fixed_gain = 1 + 0j

M_B = 8
M_D = 8
mic_separation = 0.8
mic_interval = 0.04

zone_center_y = arc_center[1] + 2.0
bright_zone_center_1 = np.array([arc_center[0] - mic_separation / 2, zone_center_y, arc_center[2]])
dark_zone_center_1 = np.array([arc_center[0] + mic_separation / 2, zone_center_y, arc_center[2]])
mic_line_B = np.linspace(-(M_B - 1) * mic_interval / 2, (M_B - 1) * mic_interval / 2, M_B)
mic_line_D = np.linspace(-(M_D - 1) * mic_interval / 2, (M_D - 1) * mic_interval / 2, M_D)

pos_shift = 0.28

bright_zone_center_2 = bright_zone_center_1 + np.array([0, pos_shift, 0])
dark_zone_center_2 = dark_zone_center_1 + np.array([0, pos_shift, 0])
bright_zone_center_3 = bright_zone_center_2.copy()
dark_zone_center_3 = dark_zone_center_2 + np.array([0, pos_shift, 0])
bright_zone_center_4 = bright_zone_center_3 + np.array([0, pos_shift, 0])
dark_zone_center_4 = dark_zone_center_3.copy()
bright_zone_center_5 = bright_zone_center_4 + np.array([-pos_shift, 0, 0])
dark_zone_center_5 = dark_zone_center_4 + np.array([pos_shift, 0, 0])

L = 128
L_fft = 2 * L
hop_size = L

fixed_step_size = 0.1
alpha = 2.0
delta_norm = 1e-5
forgetting_factor = 0.85
epsilon = 1e-12

T = 100
n_samples = int(T * fs)
apa_step_size = 0.1
apa_regularization = 1e-3

apa_history_lengths = [1, 2, 4, 8, 16]


def butter_bandpass_filter(data, lowcut, highcut, sample_rate, order=6):
    nyq = 0.5 * sample_rate
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return lfilter(b, a, data)


def get_per_mic_rir(s_all_mics, speaker_count, zone_mic_count, max_len):
    s_per_mic = np.zeros((zone_mic_count, speaker_count, max_len))
    for mic_idx in range(zone_mic_count):
        for speaker_idx in range(speaker_count):
            rir = s_all_mics[mic_idx][speaker_idx]
            copy_len = min(len(rir), max_len)
            s_per_mic[mic_idx, speaker_idx, :copy_len] = rir[:copy_len]
    return s_per_mic


def apa_update_plant_model(H_model, U_block, E_block, input_history, error_history, mu, delta, history_length):
    input_history.append(U_block.copy())
    error_history.append(E_block.copy())

    if len(input_history) > history_length:
        input_history.pop(0)
        error_history.pop(0)

    history_length_current = len(input_history)
    if history_length_current == 0:
        return H_model

    input_stack = np.stack(input_history, axis=0)
    error_stack = np.stack(error_history, axis=0)
    H_updated = H_model.copy()
    n_freq_bins = input_stack.shape[2]

    for freq_idx in range(n_freq_bins):
        U_hist = input_stack[:, :, freq_idx].T
        # R_k = U_hist.conj().T @ U_hist + delta * np.eye(history_length_current, dtype=complex)
        U_power = np.real(np.trace(U_hist.conj().T @ U_hist))
        R_k = U_hist.conj().T @ U_hist + (delta + 0.01 * U_power) * np.eye(history_length_current, dtype=complex)
        E_hist = np.conj(error_stack[:, :, freq_idx])
        apa_correction = U_hist @ np.linalg.solve(R_k, E_hist)
        H_updated[:, :, freq_idx] += mu * apa_correction.conj().T

    return H_updated


def build_environment():
    mic_locations = np.vstack((
        np.array([
            bright_zone_center_1[0] + mic_line_B,
            np.full(M_B, bright_zone_center_1[1]),
            np.full(M_B, bright_zone_center_1[2]),
        ]).T,
        np.array([
            dark_zone_center_1[0] + mic_line_D,
            np.full(M_D, dark_zone_center_1[1]),
            np.full(M_D, dark_zone_center_1[2]),
        ]).T,
        np.array([
            bright_zone_center_2[0] + mic_line_B,
            np.full(M_B, bright_zone_center_2[1]),
            np.full(M_B, bright_zone_center_2[2]),
        ]).T,
        np.array([
            dark_zone_center_2[0] + mic_line_D,
            np.full(M_D, dark_zone_center_2[1]),
            np.full(M_D, dark_zone_center_2[2]),
        ]).T,
        np.array([
            bright_zone_center_3[0] + mic_line_B,
            np.full(M_B, bright_zone_center_3[1]),
            np.full(M_B, bright_zone_center_3[2]),
        ]).T,
        np.array([
            dark_zone_center_3[0] + mic_line_D,
            np.full(M_D, dark_zone_center_3[1]),
            np.full(M_D, dark_zone_center_3[2]),
        ]).T,
        np.array([
            bright_zone_center_4[0] + mic_line_B,
            np.full(M_B, bright_zone_center_4[1]),
            np.full(M_B, bright_zone_center_4[2]),
        ]).T,
        np.array([
            dark_zone_center_4[0] + mic_line_D,
            np.full(M_D, dark_zone_center_4[1]),
            np.full(M_D, dark_zone_center_4[2]),
        ]).T,
        np.array([
            bright_zone_center_5[0] + mic_line_B,
            np.full(M_B, bright_zone_center_5[1]),
            np.full(M_B, bright_zone_center_5[2]),
        ]).T,
        np.array([
            dark_zone_center_5[0] + mic_line_D,
            np.full(M_D, dark_zone_center_5[1]),
            np.full(M_D, dark_zone_center_5[2]),
        ]).T,
    )).T

    print("--- 1. RIR計算 (Position 1〜5) ---")
    start_time_rir = time.time()
    room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
    for pos in speaker_positions:
        room.add_source(pos)
    room.add_microphone_array(mic_locations)
    room.compute_rir()
    print(f"RIR計算完了。 (所要時間: {time.time() - start_time_rir:.4f}秒)")

    zone_mic_count = M_B + M_D
    rir_groups = [room.rir[i * zone_mic_count:(i + 1) * zone_mic_count] for i in range(5)]

    max_rir_len = 0
    for rir_list_pos in room.rir:
        for rir_list in rir_list_pos:
            if len(rir_list) > max_rir_len:
                max_rir_len = len(rir_list)
    max_len_L = min(max_rir_len, L)

    S_A1 = get_per_mic_rir(rir_groups[0][:M_B], n_speakers, M_B, max_len_L)
    S_B1 = get_per_mic_rir(rir_groups[0][M_B:], n_speakers, M_D, max_len_L)
    S_A2 = get_per_mic_rir(rir_groups[1][:M_B], n_speakers, M_B, max_len_L)
    S_B2 = get_per_mic_rir(rir_groups[1][M_B:], n_speakers, M_D, max_len_L)
    S_A3 = get_per_mic_rir(rir_groups[2][:M_B], n_speakers, M_B, max_len_L)
    S_B3 = get_per_mic_rir(rir_groups[2][M_B:], n_speakers, M_D, max_len_L)
    S_A4 = get_per_mic_rir(rir_groups[3][:M_B], n_speakers, M_B, max_len_L)
    S_B4 = get_per_mic_rir(rir_groups[3][M_B:], n_speakers, M_D, max_len_L)
    S_A5 = get_per_mic_rir(rir_groups[4][:M_B], n_speakers, M_B, max_len_L)
    S_B5 = get_per_mic_rir(rir_groups[4][M_B:], n_speakers, M_D, max_len_L)

    return {
        "H_A1_true": fft(S_A1, n=L_fft, axis=2),
        "H_B1_true": fft(S_B1, n=L_fft, axis=2),
        "H_A2_true": fft(S_A2, n=L_fft, axis=2),
        "H_B2_true": fft(S_B2, n=L_fft, axis=2),
        "H_A3_true": fft(S_A3, n=L_fft, axis=2),
        "H_B3_true": fft(S_B3, n=L_fft, axis=2),
        "H_A4_true": fft(S_A4, n=L_fft, axis=2),
        "H_B4_true": fft(S_B4, n=L_fft, axis=2),
        "H_A5_true": fft(S_A5, n=L_fft, axis=2),
        "H_B5_true": fft(S_B5, n=L_fft, axis=2),
    }


def run_single_experiment(apa_history_length, env, source_signal):
    print(f"\n--- 実験開始: apa_history_length={apa_history_length} ---")

    H_A_model = np.copy(env["H_A1_true"])
    H_B_model = np.copy(env["H_B1_true"])
    W = np.zeros((n_speakers, L_fft), dtype=complex)
    W[:, 0] = 1.0

    x_buffer = np.zeros(L_fft)
    n_blocks = (n_samples - hop_size) // hop_size + 1
    blocks_per_second = fs // hop_size

    error_history_A, error_history_B, ac_history = [], [], []
    ident_error_history_A, ident_error_history_B = [], []
    reference_signal_full, output_signal_full = [], []
    apa_input_history_A, apa_input_history_B = [], []
    apa_error_history_A, apa_error_history_B = [], []
    power_time_avg_control = np.zeros(L_fft)

    start_time_fdaf = time.time()
    for i in range(n_blocks):
        current_time = i * hop_size / fs
        if is_non_stationary:
            if current_time >= 80.0:
                H_A_true, H_B_true = env["H_A5_true"], env["H_B5_true"]
            elif current_time >= 60.0:
                H_A_true, H_B_true = env["H_A4_true"], env["H_B4_true"]
            elif current_time >= 40.0:
                H_A_true, H_B_true = env["H_A3_true"], env["H_B3_true"]
            elif current_time >= 20.0:
                H_A_true, H_B_true = env["H_A2_true"], env["H_B2_true"]
            else:
                H_A_true, H_B_true = env["H_A1_true"], env["H_B1_true"]
        else:
            H_A_true, H_B_true = env["H_A1_true"], env["H_B1_true"]

        mu_amplitude_vec = np.full(L_fft, fixed_step_size)
        mu_phase_vec = np.full(L_fft, fixed_step_size)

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

        ident_error_history_A.append(np.mean(np.abs(E_ident_A) ** 2))
        ident_error_history_B.append(np.mean(np.abs(E_ident_B) ** 2))

        H_A_model = apa_update_plant_model(
            H_A_model, U, E_ident_A, apa_input_history_A, apa_error_history_A,
            apa_step_size, apa_regularization, apa_history_length,
        )
        H_B_model = apa_update_plant_model(
            H_B_model, U, E_ident_B, apa_input_history_B, apa_error_history_B,
            apa_step_size, apa_regularization, apa_history_length,
        )

        d_A_primary_control_freq = H_A_true[:, fixed_index, :] * X
        d_A_primary_control_time = ifft(d_A_primary_control_freq, axis=1).real
        d_A_primary_control_valid = d_A_primary_control_time[:, hop_size:]
        d_B_block_os = np.zeros(hop_size)

        p_A_valid_time = p_A_time_block[:, hop_size:]
        p_B_valid_time = p_B_time_block[:, hop_size:]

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
        W_amplitude_new = np.maximum(W_amplitude + mu_amplitude_normalized * gradient_amplitude, epsilon)
        W_amplitude_new = np.minimum(W_amplitude_new, 2.0)
        W_phase_new = W_phase + mu_phase_normalized * gradient_phase
        W = W_amplitude_new * np.exp(1j * W_phase_new)
        W[fixed_index, :] = fixed_gain

        power_A = np.mean(p_A_valid_time ** 2)
        power_B = np.mean(p_B_valid_time ** 2)
        ac_history.append(10 * np.log10(power_A / (power_B + epsilon) + epsilon))
        error_history_A.append(np.mean(e_A_block ** 2))
        error_history_B.append(np.mean(e_B_block ** 2))
        reference_signal_full.append(d_A_primary_control_valid[0, :].copy())
        output_signal_full.append(p_A_valid_time[0, :].copy())

        if i > 0 and (i + 1) % blocks_per_second == 0:
            avg_ac_last_second = np.mean(ac_history[-blocks_per_second:])
            avg_error_A_db = 10 * np.log10(np.mean(error_history_A[-blocks_per_second:]) + epsilon)
            avg_error_B_db = 10 * np.log10(np.mean(error_history_B[-blocks_per_second:]) + epsilon)
            print(
                f"経過時間 {current_time + 1:.0f}秒, AC: {avg_ac_last_second:.2f} dB, "
                f"誤差(BZ){avg_error_A_db:.2f} dB, (DZ){avg_error_B_db:.2f} dB"
            )

    total_fdaf_time = time.time() - start_time_fdaf
    print(f"FDAF適応完了。 (apa_history_length={apa_history_length}, 所要時間: {total_fdaf_time:.2f}秒)")

    reference_full = np.concatenate(reference_signal_full)
    output_full = np.concatenate(output_signal_full)
    window_length = int(1.0 * fs)
    hop_length = int(0.5 * fs)
    n_windows = (len(reference_full) - window_length) // hop_length + 1

    sdr_history, pesq_history, time_centers = [], [], []
    for w_idx in range(n_windows):
        start_idx = w_idx * hop_length
        end_idx = start_idx + window_length
        if end_idx > len(reference_full):
            break

        ref_window = reference_full[start_idx:end_idx]
        out_window = output_full[start_idx:end_idx]
        ref_window_filtered = butter_bandpass_filter(ref_window, 100.0, 1000.0, fs)
        out_window_filtered = butter_bandpass_filter(out_window, 100.0, 1000.0, fs)
        time_centers.append((start_idx + end_idx) / 2 / fs)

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
            pesq_history.append(pesq(8000, ref_8k, out_8k, "nb"))
        except Exception:
            pesq_history.append(np.nan)

    return {
        "apa_history_length": apa_history_length,
        "ac_history": np.array(ac_history),
        "error_history_A": np.array(error_history_A),
        "error_history_B": np.array(error_history_B),
        "ident_error_history_A": np.array(ident_error_history_A),
        "ident_error_history_B": np.array(ident_error_history_B),
        "time_ac": np.arange(len(ac_history)) * (hop_size / fs),
        "time_ident": np.arange(len(ident_error_history_A)) * (hop_size / fs),
        "time_sdr_pesq": np.array(time_centers),
        "sdr_history": np.array(sdr_history),
        "pesq_history": np.array(pesq_history),
    }


def save_overlay_plots(results_by_length):
    comparison_dir = os.path.join(SCRIPT_DIR, "comparison_logs")
    os.makedirs(comparison_dir, exist_ok=True)

    ac_fig, ac_ax = plt.subplots(figsize=(10, 5))
    for apa_history_length, result in results_by_length.items():
        ac_ax.plot(result["time_ac"], result["ac_history"], linewidth=1.6, label=f"K={apa_history_length}")
    for t in plot_change_times:
        ac_ax.axvline(x=t, color="r", linestyle="--", alpha=0.4)
    ac_ax.set_title("AC の推移比較")
    ac_ax.set_xlabel("時間 [s]")
    ac_ax.set_ylabel("音響コントラスト [dB]")
    ac_ax.grid(True, alpha=0.3)
    ac_ax.legend()
    ac_fig.tight_layout()
    ac_path = os.path.join(comparison_dir, "0726_APA_block_length_AC.png")
    ac_fig.savefig(ac_path, dpi=300, bbox_inches="tight")

    sdr_fig, (sdr_ax, pesq_ax) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for apa_history_length, result in results_by_length.items():
        sdr_ax.plot(result["time_sdr_pesq"], result["sdr_history"], linewidth=1.5, label=f"K={apa_history_length}")
        pesq_ax.plot(result["time_sdr_pesq"], result["pesq_history"], linewidth=1.5, label=f"K={apa_history_length}")
    for t in plot_change_times:
        sdr_ax.axvline(x=t, color="r", linestyle="--", alpha=0.4)
        pesq_ax.axvline(x=t, color="r", linestyle="--", alpha=0.4)
    sdr_ax.set_title("SDR / PESQ の推移比較")
    sdr_ax.set_ylabel("SDR [dB]")
    sdr_ax.grid(True, alpha=0.3)
    sdr_ax.legend()
    pesq_ax.set_xlabel("時間 [s]")
    pesq_ax.set_ylabel("PESQ")
    pesq_ax.grid(True, alpha=0.3)
    pesq_ax.legend()
    sdr_fig.tight_layout()
    sdr_path = os.path.join(comparison_dir, "0726_APA_block_length_SDR_PESQ.png")
    sdr_fig.savefig(sdr_path, dpi=300, bbox_inches="tight")

    ident_fig, (ident_ax_b, ident_ax_d) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for apa_history_length, result in results_by_length.items():
        ident_ax_b.plot(
            result["time_ident"],
            10 * np.log10(result["ident_error_history_A"] + epsilon),
            linewidth=1.5,
            label=f"K={apa_history_length}",
        )
        ident_ax_d.plot(
            result["time_ident"],
            10 * np.log10(result["ident_error_history_B"] + epsilon),
            linewidth=1.5,
            label=f"K={apa_history_length}",
        )
    for t in plot_change_times:
        ident_ax_b.axvline(x=t, color="k", linestyle="--", alpha=0.3)
        ident_ax_d.axvline(x=t, color="k", linestyle="--", alpha=0.3)
    ident_ax_b.set_title("プラント同定誤差の推移比較")
    ident_ax_b.set_ylabel("Bright [dB]")
    ident_ax_b.grid(True, alpha=0.3)
    ident_ax_b.legend()
    ident_ax_d.set_xlabel("時間 [s]")
    ident_ax_d.set_ylabel("Dark [dB]")
    ident_ax_d.grid(True, alpha=0.3)
    ident_ax_d.legend()
    ident_fig.tight_layout()
    ident_path = os.path.join(comparison_dir, "0726_APA_block_length_plant_identification_error.png")
    ident_fig.savefig(ident_path, dpi=300, bbox_inches="tight")

    summary_path = os.path.join(comparison_dir, "0726_APA_block_length_results.npz")
    np.savez(
        summary_path,
        history_lengths=np.array(list(results_by_length.keys())),
        results=np.array([results_by_length[k] for k in results_by_length.keys()], dtype=object),
    )

    print(f"AC画像を保存: {ac_path}")
    print(f"SDR/PESQ画像を保存: {sdr_path}")
    print(f"プラント同定誤差画像を保存: {ident_path}")
    print(f"結果データを保存: {summary_path}")


def main():
    print("音源: 帯域ホワイトノイズ (100-1000Hz)")
    np.random.seed(42)
    white_noise = np.random.randn(n_samples)
    source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)

    env = build_environment()
    results_by_length = {}
    for apa_history_length in apa_history_lengths:
        results_by_length[apa_history_length] = run_single_experiment(apa_history_length, env, source_signal)

    save_overlay_plots(results_by_length)
    plt.show()


if __name__ == "__main__":
    main()