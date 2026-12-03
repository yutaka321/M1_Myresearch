import os
import time

import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import mir_eval
import numpy as np
import pyroomacoustics as pra
from scipy.fft import fft, ifft
from scipy.signal import butter, lfilter


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# === シミュレーション設定 ===
room_dim = [10, 8, 4]
fs = 4000
c = 343.0
n_speakers = 10
T = 100
change_time_s = 30.0

# スピーカー配置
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
fixed_gain = 1.0 + 0.0j

# 制御点
M_B = 8
M_D = 8
mic_separation = 0.8
mic_interval = 0.04

mic_line_B = np.linspace(-((M_B - 1) * mic_interval) / 2, ((M_B - 1) * mic_interval) / 2, M_B)
mic_line_D = np.linspace(-((M_D - 1) * mic_interval) / 2, ((M_D - 1) * mic_interval) / 2, M_D)
zone_center_y = arc_center[1] + 2.0
bright_zone_center_1 = np.array([arc_center[0] - mic_separation / 2, zone_center_y, arc_center[2]])
dark_zone_center_1 = np.array([arc_center[0] + mic_separation / 2, zone_center_y, arc_center[2]])

points_A1 = np.array(
    [
        bright_zone_center_1[0] + mic_line_B,
        np.full(M_B, bright_zone_center_1[1]),
        np.full(M_B, bright_zone_center_1[2]),
    ]
).T
points_B1 = np.array(
    [
        dark_zone_center_1[0] + mic_line_D,
        np.full(M_D, dark_zone_center_1[1]),
        np.full(M_D, dark_zone_center_1[2]),
    ]
).T

mic_locations_base = np.vstack((points_A1, points_B1)).T

# フィルタ・制御パラメータ
L = 128
L_fft = 2 * L
hop_size = L
mu_amplitude_low = 0.15
mu_amplitude_high = 0.10
phase_ratio_initial = 1.1
phase_ratio_converged = 1.0
mu_plant = 0.1
alpha = 10.0
delta_norm = 1e-5
forgetting_factor = 0.85
epsilon = 1e-12

target_alignment_ratio = 0.08
alignment_sensitivity = 2.0
scale_factor_min = 0.4
scale_factor_max = 4.0
scale_factor_ac_center = 15.0
scale_factor_ac_width = 2.0
converged_scale_target = 1.0
phase_ratio_smoothing = 0.95
phase_ratio_ac_center = 12.5
phase_ratio_ac_width = 1.0

control_low_freq = 100
control_high_freq = 1000


# === ユーティリティ ===
def butter_bandpass_filter(data, lowcut, highcut, fs_value, order=6):
    nyq = 0.5 * fs_value
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return lfilter(b, a, data)


def build_room_and_rir(plant_shift_y: float):
    bright_zone_center_2 = bright_zone_center_1 + np.array([0.0, plant_shift_y, 0.0])
    dark_zone_center_2 = dark_zone_center_1 + np.array([0.0, plant_shift_y, 0.0])

    points_A2 = np.array(
        [
            bright_zone_center_2[0] + mic_line_B,
            np.full(M_B, bright_zone_center_2[1]),
            np.full(M_B, bright_zone_center_2[2]),
        ]
    ).T
    points_B2 = np.array(
        [
            dark_zone_center_2[0] + mic_line_D,
            np.full(M_D, dark_zone_center_2[1]),
            np.full(M_D, dark_zone_center_2[2]),
        ]
    ).T

    mic_locations = np.vstack((points_A1, points_B1, points_A2, points_B2)).T

    room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
    for pos in speaker_positions:
        room.add_source(pos)
    room.add_microphone_array(mic_locations)
    room.compute_rir()

    rir_A1 = room.rir[:M_B]
    rir_B1 = room.rir[M_B : M_B + M_D]
    rir_A2 = room.rir[M_B + M_D : M_B + M_D + M_B]
    rir_B2 = room.rir[M_B + M_D + M_B :]

    return rir_A1, rir_B1, rir_A2, rir_B2


def get_per_mic_rir(s_all_mics, n_spk, zone_size, max_len):
    s_per_mic = np.zeros((zone_size, n_spk, max_len))
    for m_idx in range(zone_size):
        for s_idx in range(n_spk):
            rir = s_all_mics[m_idx][s_idx]
            len_to_copy = min(len(rir), max_len)
            s_per_mic[m_idx, s_idx, :len_to_copy] = rir[:len_to_copy]
    return s_per_mic


def compute_static_step_sizes(pos_band_indices, neg_band_indices, phase_ratio=1.5):
    mu_amp_vec = np.zeros(L_fft)
    mu_phase_vec = np.zeros(L_fft)
    if len(pos_band_indices) > 0:
        mu_amp_band = np.linspace(mu_amplitude_low, mu_amplitude_high, len(pos_band_indices))
        mu_phase_band = mu_amp_band * phase_ratio
        mu_amp_vec[pos_band_indices] = mu_amp_band
        mu_amp_vec[neg_band_indices] = mu_amp_band[::-1]
        mu_phase_vec[pos_band_indices] = mu_phase_band
        mu_phase_vec[neg_band_indices] = mu_phase_band[::-1]
    else:
        mu_amp_vec.fill(mu_amplitude_high)
        mu_phase_vec.fill(mu_amplitude_high * phase_ratio)
    return mu_amp_vec, mu_phase_vec


def compute_target_diff_step_sizes(
    diff_ratio_bright: float,
    diff_ratio_dark: float,
    base_mu_amp: np.ndarray,
    base_mu_phase: np.ndarray,
    current_ac: float = None,
    current_phase_ratio: float = 1.5,
    pos_band_indices=None,
):
    alignment_metric = (diff_ratio_bright + alpha * diff_ratio_dark) / (1.0 + alpha)
    deviation = alignment_metric - target_alignment_ratio
    scale_factor_base = 0.3 + alignment_sensitivity * deviation

    if current_ac is not None and not np.isnan(current_ac):
        ac_normalized = (current_ac - scale_factor_ac_center) / scale_factor_ac_width
        ac_transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))
        scale_factor_raw = scale_factor_base * (1 - ac_transition_factor) + converged_scale_target * ac_transition_factor
    else:
        scale_factor_raw = scale_factor_base

    scale_factor = np.clip(scale_factor_raw, scale_factor_min, scale_factor_max)
    mu_amp_vec = base_mu_amp * scale_factor
    mu_phase_vec = mu_amp_vec * current_phase_ratio

    mu_amp_vec = np.clip(mu_amp_vec, mu_amplitude_high * scale_factor_min, mu_amplitude_low * scale_factor_max)
    mu_phase_vec = np.clip(
        mu_phase_vec,
        mu_amplitude_high * scale_factor_min * current_phase_ratio,
        mu_amplitude_low * scale_factor_max * current_phase_ratio,
    )

    if pos_band_indices is not None and len(pos_band_indices) > 0:
        amp_values = mu_amp_vec[pos_band_indices]
        phase_values = mu_phase_vec[pos_band_indices]
    else:
        amp_values = mu_amp_vec
        phase_values = mu_phase_vec

    stats = {
        "scale_factor": float(scale_factor),
        "alignment_metric": float(alignment_metric),
        "amp_mean": float(np.mean(amp_values)),
        "phase_mean": float(np.mean(phase_values)),
    }
    return mu_amp_vec, mu_phase_vec, stats


def run_single_distance(plant_shift_y: float):
    rir_A1, rir_B1, rir_A2, rir_B2 = build_room_and_rir(plant_shift_y)

    max_rir_len = 0
    for rir_list_pos in list(rir_A1) + list(rir_B1) + list(rir_A2) + list(rir_B2):
        for rir_list in rir_list_pos:
            if len(rir_list) > max_rir_len:
                max_rir_len = len(rir_list)
    max_len_L = min(max_rir_len, L)

    S_A1 = get_per_mic_rir(rir_A1, n_speakers, M_B, max_len_L)
    S_B1 = get_per_mic_rir(rir_B1, n_speakers, M_D, max_len_L)
    S_A2 = get_per_mic_rir(rir_A2, n_speakers, M_B, max_len_L)
    S_B2 = get_per_mic_rir(rir_B2, n_speakers, M_D, max_len_L)

    H_A1_true = fft(S_A1, n=L_fft, axis=2)
    H_B1_true = fft(S_B1, n=L_fft, axis=2)
    H_A2_true = fft(S_A2, n=L_fft, axis=2)
    H_B2_true = fft(S_B2, n=L_fft, axis=2)

    w_initial = np.zeros((n_speakers, L))
    w_initial[:, 0] = 1.0
    W = fft(w_initial, n=L_fft, axis=1)

    desired_signal_B = np.zeros(int(T * fs))
    rng = np.random.default_rng(42)
    source_noise = rng.standard_normal(int(T * fs))
    source_signal = butter_bandpass_filter(source_noise, 100.0, 1000.0, fs)

    freqs_full = np.fft.fftfreq(L_fft, 1 / fs)
    pos_band_indices = np.where((freqs_full >= control_low_freq) & (freqs_full <= control_high_freq))[0]
    neg_band_indices = np.where((freqs_full <= -control_low_freq) & (freqs_full >= -control_high_freq))[0]

    current_phase_ratio = phase_ratio_initial
    base_mu_amplitude_vec, base_mu_phase_vec = compute_static_step_sizes(pos_band_indices, neg_band_indices, current_phase_ratio)
    mu_amplitude_vec = base_mu_amplitude_vec.copy()
    mu_phase_vec = base_mu_phase_vec.copy()

    n_samples = int(T * fs)
    n_blocks = (n_samples - hop_size) // hop_size + 1
    adaptive_update_seconds = 0.1
    adaptive_update_blocks = max(1, int(adaptive_update_seconds * fs / hop_size))

    x_buffer = np.zeros(L_fft)
    power_time_avg_control = np.zeros(L_fft)
    H_A_model = np.copy(H_A1_true)
    H_B_model = np.copy(H_B1_true)

    target_diff_bright_history = []
    target_diff_dark_history = []
    ac_history = []

    amplitude_error_bright_history = []
    phase_error_bright_history = []

    for i in range(n_blocks):
        current_time = i * hop_size / fs
        if current_time >= change_time_s:
            H_A_true, H_B_true = H_A2_true, H_B2_true
        else:
            H_A_true, H_B_true = H_A1_true, H_B1_true

        if i % adaptive_update_blocks == 0 and i != 0:
            if len(target_diff_bright_history) >= adaptive_update_blocks and len(target_diff_dark_history) >= adaptive_update_blocks:
                recent_diff_bright = np.mean(target_diff_bright_history[-adaptive_update_blocks:])
                recent_diff_dark = np.mean(target_diff_dark_history[-adaptive_update_blocks:])
                current_ac_value = ac_history[-1] if len(ac_history) > 0 else None
                if current_ac_value is not None:
                    ac_normalized = (current_ac_value - phase_ratio_ac_center) / phase_ratio_ac_width
                    transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))
                    target_phase_ratio = phase_ratio_initial * (1 - transition_factor) + phase_ratio_converged * transition_factor
                else:
                    target_phase_ratio = phase_ratio_initial
                current_phase_ratio = phase_ratio_smoothing * current_phase_ratio + (1 - phase_ratio_smoothing) * target_phase_ratio
                base_mu_amplitude_vec, base_mu_phase_vec = compute_static_step_sizes(pos_band_indices, neg_band_indices, current_phase_ratio)
                mu_amplitude_vec, mu_phase_vec, _ = compute_target_diff_step_sizes(
                    recent_diff_bright,
                    recent_diff_dark,
                    base_mu_amplitude_vec,
                    base_mu_phase_vec,
                    current_ac=current_ac_value,
                    current_phase_ratio=current_phase_ratio,
                    pos_band_indices=pos_band_indices,
                )

        start = i * hop_size
        x_buffer[:hop_size] = x_buffer[hop_size:]
        x_buffer[hop_size:] = source_signal[start : start + hop_size]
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

        norm_power_plant = np.sum(np.abs(U) ** 2, axis=0)
        grad_H_A = np.conj(U)[np.newaxis, :, :] * E_ident_A[:, np.newaxis, :]
        grad_H_B = np.conj(U)[np.newaxis, :, :] * E_ident_B[:, np.newaxis, :]
        H_A_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_A
        H_B_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_B

        d_A_primary_control_freq = H_A_true[:, fixed_index, :] * X
        d_A_primary_control_time = ifft(d_A_primary_control_freq, axis=1).real
        d_A_primary_control_valid = d_A_primary_control_time[:, hop_size:]
        d_B_block_os = desired_signal_B[start : start + hop_size]

        p_A_valid_time = p_A_time_block[:, hop_size:]
        p_B_valid_time = p_B_time_block[:, hop_size:]

        E_A_control = fft(np.hstack([np.zeros((M_B, hop_size)), d_A_primary_control_valid - p_A_valid_time]), n=L_fft)
        E_B_control = fft(np.hstack([np.zeros((M_D, hop_size)), d_B_block_os - p_B_valid_time]), n=L_fft)

        bright_reference = np.maximum(np.mean(np.abs(d_A_primary_control_valid)), epsilon)
        bright_diff_ratio = np.mean(np.abs(d_A_primary_control_valid - p_A_valid_time)) / bright_reference
        dark_diff_ratio = np.mean(np.abs(p_B_valid_time)) / bright_reference
        target_diff_bright_history.append(bright_diff_ratio)
        target_diff_dark_history.append(dark_diff_ratio)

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

        P_A_freq = np.sum(H_A_true * U[np.newaxis, :, :], axis=1)
        if len(pos_band_indices) > 0:
            p_A_amp = np.mean(np.abs(P_A_freq[:, pos_band_indices]))
            p_A_phase = np.rad2deg(np.angle(np.mean(P_A_freq[:, pos_band_indices])))
            amplitude_error_bright_history.append(p_A_amp)
            phase_error_bright_history.append(p_A_phase)

        power_A = np.mean(p_A_valid_time**2)
        power_B = np.mean(p_B_valid_time**2)
        ac_history.append(10 * np.log10(power_A / (power_B + epsilon) + epsilon))

    amplitude_error_bright_array = np.array(amplitude_error_bright_history)
    phase_error_bright_array = np.array(phase_error_bright_history)

    if len(amplitude_error_bright_array) == 0 or len(phase_error_bright_array) == 0:
        return np.nan, np.nan

    final_window_blocks = max(1, int(5.0 / (hop_size / fs)))
    amp_tail = amplitude_error_bright_array[-final_window_blocks:]
    phase_tail = phase_error_bright_array[-final_window_blocks:]

    amp_error_db = 20 * np.log10(np.mean(amp_tail) + epsilon)
    phase_error_deg = np.mean(phase_tail)
    return amp_error_db, phase_error_deg


if __name__ == "__main__":
    # プラント変化距離のスイープ
    change_distances = np.arange(0.00, 0.30 + 0.01, 0.01)
    amp_errors_db = []
    phase_errors_deg = []
    baseline_amp_db = None
    baseline_phase_deg = None

    start_time = time.time()
    for shift in change_distances:
        print(f"Running shift = {shift:.2f} m ...")
        amp_db, phase_deg = run_single_distance(float(shift))
        if baseline_amp_db is None:
            baseline_amp_db = amp_db
            baseline_phase_deg = phase_deg
        amp_db = np.abs(amp_db - baseline_amp_db)
        phase_deg = np.abs(np.rad2deg(np.angle(np.exp(1j * np.deg2rad(phase_deg - baseline_phase_deg)))))
        amp_errors_db.append(amp_db)
        phase_errors_deg.append(phase_deg)
        print(f"  amplitude error = {amp_db:.2f} dB, phase error = {phase_deg:.2f} deg")

    elapsed = time.time() - start_time
    print(f"Sweep completed in {elapsed:.1f} s")

    amp_errors_db = np.array(amp_errors_db)
    phase_errors_deg = np.array(phase_errors_deg)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    line1 = ax1.plot(change_distances, amp_errors_db, color="tab:blue", marker="o", linewidth=2.2, label="振幅誤差 [dB]")
    line2 = ax2.plot(change_distances, phase_errors_deg, color="tab:red", marker="s", linewidth=2.2, label="位相誤差 [deg]")

    ax1.set_xlabel("プラント変化する距離 [m]")
    ax1.set_ylabel("ブライトゾーン振幅誤差の大きさ [dB]", color="tab:blue")
    ax2.set_ylabel("ブライトゾーン位相誤差の大きさ [deg]", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax1.grid(True, alpha=0.3)

    ax1.set_title("プラント変化距離に対するブライトゾーン振幅・位相誤差の比較")

    lines = line1 + line2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")

    fig.tight_layout()

    output_dir = os.path.join(SCRIPT_DIR, "comparison_logs")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "plant_change_distance_amplitude_phase_error_overlay.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"PNG saved: {output_path}")
    plt.show()
