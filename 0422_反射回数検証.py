import os
import time
import numpy as np
import matplotlib.pyplot as plt
import pyroomacoustics as pra
from scipy.fft import fft, ifft
from scipy.signal import butter, lfilter, resample
from pesq import pesq
import mir_eval
import japanize_matplotlib


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update(
    {
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "legend.title_fontsize": 14,
    }
)

# === 実験条件 ===
is_non_stationary = True
change_time_s = 30
max_orders_to_test = [0, 3]

# === 物理パラメータ ===
room_dim = [10, 8, 4]
fs = 4000
n_speakers = 10

# === スピーカー配置 ===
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

# === マイク配置 ===
M_B = 8
M_D = 8
mic_separation = 0.8
mic_interval = 0.04

mic_line_B = np.linspace(-(M_B - 1) * mic_interval / 2, (M_B - 1) * mic_interval / 2, M_B)
mic_line_D = np.linspace(-(M_D - 1) * mic_interval / 2, (M_D - 1) * mic_interval / 2, M_D)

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

pos2_shift = 0.28
bright_zone_center_2 = bright_zone_center_1 + np.array([0, pos2_shift, 0])
dark_zone_center_2 = dark_zone_center_1 + np.array([0, pos2_shift, 0])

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

# === アルゴリズム設定 ===
L = 512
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

T = 100
n_samples = int(T * fs)


def butter_bandpass_filter(data, lowcut, highcut, sample_rate, order=6):
    nyq = 0.5 * sample_rate
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return lfilter(b, a, data)


def get_per_mic_rir(s_all_mics, n_spk, m_zone, max_len):
    s_per_mic = np.zeros((m_zone, n_spk, max_len))
    for m_idx in range(m_zone):
        for s_idx in range(n_spk):
            rir = s_all_mics[m_idx][s_idx]
            len_to_copy = min(len(rir), max_len)
            s_per_mic[m_idx, s_idx, :len_to_copy] = rir[:len_to_copy]
    return s_per_mic


def compute_static_step_sizes(pos_band_indices, neg_band_indices, phase_ratio):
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
    diff_ratio_bright,
    diff_ratio_dark,
    base_mu_amp,
    current_ac,
    current_phase_ratio,
):
    alignment_metric = (diff_ratio_bright + alpha * diff_ratio_dark) / (1.0 + alpha)
    deviation = alignment_metric - target_alignment_ratio
    scale_factor_base = 0.3 + alignment_sensitivity * deviation

    if current_ac is not None and not np.isnan(current_ac):
        ac_normalized = (current_ac - scale_factor_ac_center) / scale_factor_ac_width
        ac_transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))
        scale_factor_raw = (
            scale_factor_base * (1 - ac_transition_factor)
            + converged_scale_target * ac_transition_factor
        )
    else:
        scale_factor_raw = scale_factor_base

    scale_factor = np.clip(scale_factor_raw, scale_factor_min, scale_factor_max)
    mu_amp_vec = base_mu_amp * scale_factor
    mu_phase_vec = mu_amp_vec * current_phase_ratio

    mu_amp_vec = np.clip(
        mu_amp_vec,
        mu_amplitude_high * scale_factor_min,
        mu_amplitude_low * scale_factor_max,
    )
    mu_phase_vec = np.clip(
        mu_phase_vec,
        mu_amplitude_high * scale_factor_min * current_phase_ratio,
        mu_amplitude_low * scale_factor_max * current_phase_ratio,
    )

    return mu_amp_vec, mu_phase_vec


def compute_ac_window_mean(ac_history, start_s, end_s):
    if len(ac_history) == 0:
        return np.nan
    ac_array = np.asarray(ac_history)
    time_per_block = hop_size / fs
    ac_time = np.arange(len(ac_array)) * time_per_block
    mask = (ac_time >= start_s) & (ac_time < end_s)
    if not np.any(mask):
        return np.nan
    return float(np.mean(ac_array[mask]))


def compute_time_window_mean(metric_time, metric_history, start_s, end_s):
    if len(metric_time) == 0 or len(metric_history) == 0:
        return np.nan
    time_array = np.asarray(metric_time)
    metric_array = np.asarray(metric_history)
    mask = (time_array >= start_s) & (time_array < end_s)
    if not np.any(mask):
        return np.nan
    window_values = metric_array[mask]
    if np.all(np.isnan(window_values)):
        return np.nan
    return float(np.nanmean(window_values))


def compute_ac_convergence_time_constants(ac_history):
    ac_array = np.asarray(ac_history)
    time_per_block = hop_size / fs
    moving_avg_window = 10

    metrics = {
        "tau_before_s": np.nan,
        "tau_before_blocks": np.nan,
        "tau_after_s": np.nan,
        "tau_after_blocks": np.nan,
    }

    if len(ac_array) < moving_avg_window:
        return metrics

    if is_non_stationary:
        change_block_index = int(change_time_s / time_per_block)

        transient_period_ratio = 0.05
        start_eval_index = int(change_block_index * transient_period_ratio)

        if change_block_index - start_eval_index > moving_avg_window:
            ac_before = ac_array[start_eval_index:change_block_index]
            ac_before_smooth = np.convolve(
                ac_before,
                np.ones(moving_avg_window) / moving_avg_window,
                mode="valid",
            )
            ac_initial = 0.0
            final_ac_start_index = int(len(ac_before_smooth) * 0.8)
            ac_final = np.mean(ac_before_smooth[final_ac_start_index:])
            ac_target = ac_initial + (ac_final - ac_initial) * (1 - 1 / np.e)
            convergence_indices = np.where(ac_before_smooth > ac_target)[0]
            if len(convergence_indices) > 0:
                convergence_block_index = (
                    convergence_indices[0] + start_eval_index + (moving_avg_window // 2)
                )
                metrics["tau_before_blocks"] = int(convergence_block_index)
                metrics["tau_before_s"] = float(convergence_block_index * time_per_block)

        if len(ac_array) - change_block_index > moving_avg_window + 10:
            ac_after = ac_array[change_block_index:]
            ac_after_smooth = np.convolve(
                ac_after,
                np.ones(moving_avg_window) / moving_avg_window,
                mode="valid",
            )
            search_window = min(156, len(ac_after_smooth) // 2)
            if search_window > 0:
                min_index = int(np.argmin(ac_after_smooth[:search_window]))
                ac_after_recovery = ac_after_smooth[min_index:]
                if len(ac_after_recovery) > 0:
                    ac_initial_after = 0.0
                    final_ac_start_index = int(len(ac_after_recovery) * 0.8)
                    ac_final_after = np.mean(ac_after_recovery[final_ac_start_index:])
                    ac_target_after = ac_initial_after + (ac_final_after - ac_initial_after) * (
                        1 - 1 / np.e
                    )
                    convergence_indices_after = np.where(ac_after_recovery > ac_target_after)[0]
                    if len(convergence_indices_after) > 0:
                        convergence_block_relative = min_index + convergence_indices_after[0]
                        metrics["tau_after_blocks"] = int(convergence_block_relative)
                        metrics["tau_after_s"] = float(convergence_block_relative * time_per_block)

    return metrics


def run_single_experiment(max_order, source_signal):
    print(f"\n=== max_order={max_order} の実験開始 ===")

    room = pra.ShoeBox(room_dim, fs=fs, max_order=max_order, sigma2_awgn=0)
    for pos in speaker_positions:
        room.add_source(pos)
    room.add_microphone_array(mic_locations)

    rir_start = time.time()
    room.compute_rir()
    print(f"RIR計算完了: {time.time() - rir_start:.2f} 秒")

    rir_A1 = room.rir[:M_B]
    rir_B1 = room.rir[M_B : M_B + M_D]
    rir_A2 = room.rir[M_B + M_D : M_B + M_D + M_B]
    rir_B2 = room.rir[M_B + M_D + M_B :]

    max_rir_len = 0
    for rir_list_pos in room.rir:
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

    freqs_full = np.fft.fftfreq(L_fft, 1 / fs)
    pos_band_indices = np.where((freqs_full >= 100) & (freqs_full <= 1000))[0]
    neg_band_indices = np.where((freqs_full <= -100) & (freqs_full >= -1000))[0]

    w_initial = np.zeros((n_speakers, L))
    w_initial[:, 0] = 1.0
    W = fft(w_initial, n=L_fft, axis=1)

    H_A_model = np.copy(H_A1_true)
    H_B_model = np.copy(H_B1_true)

    x_buffer = np.zeros(L_fft)
    n_blocks = (n_samples - hop_size) // hop_size + 1

    ac_history = []
    error_history_A = []
    error_history_B = []
    power_time_avg_control = np.zeros(L_fft)

    reference_signal_full = []
    output_signal_full = []

    target_diff_bright_history = []
    target_diff_dark_history = []

    adaptive_update_seconds = 0.1
    adaptive_update_blocks = max(1, int(adaptive_update_seconds * fs / hop_size))

    current_phase_ratio = phase_ratio_initial
    base_mu_amp, base_mu_phase = compute_static_step_sizes(
        pos_band_indices, neg_band_indices, current_phase_ratio
    )
    mu_amplitude_vec = base_mu_amp.copy()
    mu_phase_vec = base_mu_phase.copy()

    loop_start = time.time()
    for i in range(n_blocks):
        current_time = i * hop_size / fs
        if is_non_stationary and current_time >= change_time_s:
            H_A_true, H_B_true = H_A2_true, H_B2_true
        else:
            H_A_true, H_B_true = H_A1_true, H_B1_true

        if i % adaptive_update_blocks == 0 and i != 0:
            if (
                len(target_diff_bright_history) >= adaptive_update_blocks
                and len(target_diff_dark_history) >= adaptive_update_blocks
            ):
                recent_diff_bright = np.mean(target_diff_bright_history[-adaptive_update_blocks:])
                recent_diff_dark = np.mean(target_diff_dark_history[-adaptive_update_blocks:])
                current_ac_value = ac_history[-1] if len(ac_history) > 0 else None

                if current_ac_value is not None:
                    ac_normalized = (current_ac_value - phase_ratio_ac_center) / phase_ratio_ac_width
                    transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))
                    target_phase_ratio = (
                        phase_ratio_initial * (1 - transition_factor)
                        + phase_ratio_converged * transition_factor
                    )
                else:
                    target_phase_ratio = phase_ratio_initial

                current_phase_ratio = (
                    phase_ratio_smoothing * current_phase_ratio
                    + (1 - phase_ratio_smoothing) * target_phase_ratio
                )

                base_mu_amp, _ = compute_static_step_sizes(
                    pos_band_indices, neg_band_indices, current_phase_ratio
                )
                mu_amplitude_vec, mu_phase_vec = compute_target_diff_step_sizes(
                    recent_diff_bright,
                    recent_diff_dark,
                    base_mu_amp,
                    current_ac_value,
                    current_phase_ratio,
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

        p_A_valid_time = p_A_time_block[:, hop_size:]
        p_B_valid_time = p_B_time_block[:, hop_size:]

        e_A_block = d_A_primary_control_valid - p_A_valid_time
        e_B_block = -p_B_valid_time

        E_A_control = fft(np.hstack([np.zeros((M_B, hop_size)), e_A_block]), n=L_fft)
        E_B_control = fft(np.hstack([np.zeros((M_D, hop_size)), e_B_block]), n=L_fft)

        bright_reference = np.maximum(np.mean(np.abs(d_A_primary_control_valid)), epsilon)
        bright_diff_ratio = np.mean(np.abs(e_A_block)) / bright_reference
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
        power_time_avg_control = (
            forgetting_factor * power_time_avg_control + (1 - forgetting_factor) * current_power
        )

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

        power_A = np.mean(p_A_valid_time ** 2)
        power_B = np.mean(p_B_valid_time ** 2)
        ac_block = 10 * np.log10(power_A / (power_B + epsilon) + epsilon)
        ac_history.append(ac_block)
        error_history_A.append(np.mean(e_A_block ** 2))
        error_history_B.append(np.mean(e_B_block ** 2))

        reference_signal_full.append(d_A_primary_control_valid[0, :].copy())
        output_signal_full.append(p_A_valid_time[0, :].copy())

        if i > 0 and (i + 1) % (fs // hop_size) == 0:
            avg_ac_last_second = np.mean(ac_history[-(fs // hop_size) :])
            print(f"max_order={max_order}, 経過 {current_time + 1:.0f} 秒, AC={avg_ac_last_second:.2f} dB")

    print(f"適応処理完了: {time.time() - loop_start:.2f} 秒")

    reference_full = np.concatenate(reference_signal_full)
    output_full = np.concatenate(output_signal_full)

    window_length = int(1.0 * fs)
    hop_length = int(0.5 * fs)

    sdr_history = []
    pesq_history = []
    time_centers = []

    n_windows = (len(reference_full) - window_length) // hop_length + 1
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
        except Exception:
            pesq_history.append(np.nan)

    return {
        "ac_time": np.arange(len(ac_history)) * (hop_size / fs),
        "ac_history": np.array(ac_history),
        "sdr_time": np.array(time_centers),
        "sdr_history": np.array(sdr_history),
        "pesq_time": np.array(time_centers),
        "pesq_history": np.array(pesq_history),
        "ac_avg_25_30": compute_ac_window_mean(ac_history, 25.0, 30.0),
        "ac_avg_95_100": compute_ac_window_mean(ac_history, 95.0, 100.0),
        "sdr_avg_25_30": compute_time_window_mean(time_centers, sdr_history, 25.0, 30.0),
        "sdr_avg_95_100": compute_time_window_mean(time_centers, sdr_history, 95.0, 100.0),
        "pesq_avg_25_30": compute_time_window_mean(time_centers, pesq_history, 25.0, 30.0),
        "pesq_avg_95_100": compute_time_window_mean(time_centers, pesq_history, 95.0, 100.0),
        **compute_ac_convergence_time_constants(ac_history),
    }


def main():
    print("音源生成: 100-1000Hz 帯域ホワイトノイズ")
    np.random.seed(42)
    white_noise = np.random.randn(n_samples)
    source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)

    all_results = {}
    for max_order in max_orders_to_test:
        all_results[max_order] = run_single_experiment(max_order, source_signal)

    print("\n=== AC評価指標 (B4提案法と同形式) ===")
    for max_order in max_orders_to_test:
        result = all_results[max_order]
        print(f"\nmax_order={max_order}")
        print(f"  平均AC (25-30秒): {result['ac_avg_25_30']:.2f} dB")
        print(f"  平均AC (95-100秒): {result['ac_avg_95_100']:.2f} dB")
        print(f"  平均SDR (25-30秒): {result['sdr_avg_25_30']:.2f} dB")
        print(f"  平均SDR (95-100秒): {result['sdr_avg_95_100']:.2f} dB")
        print(f"  平均PESQ (25-30秒): {result['pesq_avg_25_30']:.3f}")
        print(f"  平均PESQ (95-100秒): {result['pesq_avg_95_100']:.3f}")

        if not np.isnan(result["tau_before_s"]):
            print(
                f"  収束時定数 (プラント変化前): {result['tau_before_s']:.4f} 秒 "
                f"({int(result['tau_before_blocks'])} ブロック)"
            )
        else:
            print("  収束時定数 (プラント変化前): 算出不可")

        if not np.isnan(result["tau_after_s"]):
            print(
                f"  収束時定数 (プラント変化後): {result['tau_after_s']:.4f} 秒 "
                f"({int(result['tau_after_blocks'])} ブロック)"
            )
        else:
            print("  収束時定数 (プラント変化後): 算出不可")

    # AC推移（重ね描き）
    plt.figure(figsize=(10, 5))
    for max_order in max_orders_to_test:
        result = all_results[max_order]
        plt.plot(result["ac_time"], result["ac_history"], linewidth=1.5, label=f"max_order={max_order}")
    if is_non_stationary:
        plt.axvline(x=change_time_s, color="r", linestyle="--", label="プラント変化")
    plt.title("AC推移の比較 (max_order=0,3)")
    plt.xlabel("時間 [s]")
    plt.ylabel("AC [dB]")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()

    # SDR/PESQ推移（重ね描き）
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for max_order in max_orders_to_test:
        result = all_results[max_order]
        ax1.plot(result["sdr_time"], result["sdr_history"], linewidth=1.5, label=f"max_order={max_order}")
    if is_non_stationary:
        ax1.axvline(x=change_time_s, color="r", linestyle="--", label="プラント変化")
    ax1.set_ylabel("SDR [dB]")
    ax1.set_title("SDR推移の比較 (max_order=0,3)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    for max_order in max_orders_to_test:
        result = all_results[max_order]
        ax2.plot(result["pesq_time"], result["pesq_history"], linewidth=1.5, label=f"max_order={max_order}")
    if is_non_stationary:
        ax2.axvline(x=change_time_s, color="r", linestyle="--", label="プラント変化")
    ax2.set_xlabel("時間 [s]")
    ax2.set_ylabel("PESQ")
    ax2.set_title("PESQ推移の比較 (max_order=0,3)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.show()

    print(f"\nmax_order={max_orders_to_test} の比較実験が完了しました。")


if __name__ == "__main__":
    main()
