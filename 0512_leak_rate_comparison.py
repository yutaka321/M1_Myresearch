import os
import time

import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pyroomacoustics as pra
from pesq import pesq
from scipy.fft import fft, ifft
from scipy.signal import butter, lfilter, resample

import mir_eval


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMPARISON_DIR = os.path.join(SCRIPT_DIR, "comparison_logs")
os.makedirs(COMPARISON_DIR, exist_ok=True)


def butter_bandpass_filter(data, lowcut, highcut, fs, order=6):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return lfilter(b, a, data)


def get_per_mic_rir(s_all_mics, n_speakers, M_zone, max_len):
    s_per_mic = np.zeros((M_zone, n_speakers, max_len))
    for m_idx in range(M_zone):
        for s_idx in range(n_speakers):
            rir = s_all_mics[m_idx][s_idx]
            len_to_copy = min(len(rir), max_len)
            s_per_mic[m_idx, s_idx, :len_to_copy] = rir[:len_to_copy]
    return s_per_mic


def extract_direct_s(S_all, thresh=1e-8):
    S_direct = np.zeros_like(S_all)
    M_zone, n_spk, _ = S_all.shape
    for m in range(M_zone):
        for s in range(n_spk):
            rir = S_all[m, s, :]
            inds = np.where(np.abs(rir) > thresh)[0]
            if inds.size > 0:
                first_idx = int(inds[0])
                S_direct[m, s, first_idx] = rir[first_idx]
    return S_direct


def compute_static_step_sizes(L_fft, pos_band_indices, neg_band_indices, mu_amplitude_low, mu_amplitude_high, phase_ratio):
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
    base_mu_phase,
    pos_band_indices,
    alpha,
    target_alignment_ratio,
    alignment_sensitivity,
    scale_factor_min,
    scale_factor_max,
    scale_factor_ac_center,
    scale_factor_ac_width,
    converged_scale_target,
    current_ac,
    current_phase_ratio,
    mu_amplitude_high,
    mu_amplitude_low,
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

    stats = {
        "alignment_metric": float(alignment_metric),
        "scale_factor": float(scale_factor),
        "amp_mean": float(np.mean(mu_amp_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(np.mean(mu_amp_vec)),
        "phase_mean": float(np.mean(mu_phase_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(np.mean(mu_phase_vec)),
    }
    return mu_amp_vec, mu_phase_vec, stats


def build_shared_environment():
    room_dim = [10, 8, 4]
    fs = 4000
    c = 343.0
    n_speakers = 10
    max_order = 3
    L = 512
    L_fft = 2 * L
    hop_size = L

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

    pos2_shift = 0.28
    bright_zone_center_2 = bright_zone_center_1 + np.array([0, pos2_shift, 0])
    dark_zone_center_2 = dark_zone_center_1 + np.array([0, pos2_shift, 0])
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

    mic_locations = np.vstack((points_A1, points_B1, points_A2, points_B2)).T

    print("--- 1. RIR計算 (shared) ---")
    start_time_rir = time.time()
    room = pra.ShoeBox(room_dim, fs=fs, max_order=max_order, sigma2_awgn=0)
    for pos in speaker_positions:
        room.add_source(pos)
    room.add_microphone_array(mic_locations)
    room.compute_rir()
    print(f"RIR計算完了。 (所要時間: {time.time() - start_time_rir:.4f}秒)")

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

    H_A1_true_direct = fft(extract_direct_s(S_A1), n=L_fft, axis=2)
    H_B1_true_direct = fft(extract_direct_s(S_B1), n=L_fft, axis=2)
    H_A2_true_direct = fft(extract_direct_s(S_A2), n=L_fft, axis=2)
    H_B2_true_direct = fft(extract_direct_s(S_B2), n=L_fft, axis=2)

    freqs_full = np.fft.fftfreq(L_fft, 1 / fs)
    control_low_freq = 100
    control_high_freq = 1000
    pos_band_indices = np.where((freqs_full >= control_low_freq) & (freqs_full <= control_high_freq))[0]
    neg_band_indices = np.where((freqs_full <= -control_low_freq) & (freqs_full >= -control_high_freq))[0]

    T = 100
    n_samples = int(T * fs)
    np.random.seed(42)
    white_noise = np.random.randn(n_samples)
    source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)

    return {
        "room_dim": room_dim,
        "fs": fs,
        "c": c,
        "n_speakers": n_speakers,
        "max_order": max_order,
        "L": L,
        "L_fft": L_fft,
        "hop_size": hop_size,
        "fixed_index": fixed_index,
        "fixed_gain": fixed_gain,
        "M_B": M_B,
        "M_D": M_D,
        "H_A1_true": H_A1_true,
        "H_B1_true": H_B1_true,
        "H_A2_true": H_A2_true,
        "H_B2_true": H_B2_true,
        "H_A1_true_direct": H_A1_true_direct,
        "H_B1_true_direct": H_B1_true_direct,
        "H_A2_true_direct": H_A2_true_direct,
        "H_B2_true_direct": H_B2_true_direct,
        "freqs_full": freqs_full,
        "pos_band_indices": pos_band_indices,
        "neg_band_indices": neg_band_indices,
        "source_signal": source_signal,
        "control_low_freq": control_low_freq,
        "control_high_freq": control_high_freq,
        "T": T,
        "n_samples": n_samples,
    }


def run_simulation(leak_rate, shared):
    fs = shared["fs"]
    L = shared["L"]
    L_fft = shared["L_fft"]
    hop_size = shared["hop_size"]
    n_speakers = shared["n_speakers"]
    fixed_index = shared["fixed_index"]
    fixed_gain = shared["fixed_gain"]
    M_B = shared["M_B"]
    M_D = shared["M_D"]
    freqs_full = shared["freqs_full"]
    pos_band_indices = shared["pos_band_indices"]
    neg_band_indices = shared["neg_band_indices"]
    source_signal = shared["source_signal"]

    H_A1_true = shared["H_A1_true"]
    H_B1_true = shared["H_B1_true"]
    H_A2_true = shared["H_A2_true"]
    H_B2_true = shared["H_B2_true"]
    H_A1_true_direct = shared["H_A1_true_direct"]
    H_B1_true_direct = shared["H_B1_true_direct"]
    H_A2_true_direct = shared["H_A2_true_direct"]
    H_B2_true_direct = shared["H_B2_true_direct"]

    is_non_stationary = True
    change_time_s = 30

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
    delay_samples = 64

    n_samples = shared["n_samples"]
    T = shared["T"]

    print(f"\n--- leak_rate={leak_rate:.4f} の実行 ---")
    w_initial = np.zeros((n_speakers, L))
    w_initial[:, 0] = 1.0
    W = fft(w_initial, n=L_fft, axis=1)

    desired_signal_B = np.zeros(n_samples)
    x_buffer = np.zeros(L_fft)
    n_blocks = (n_samples - hop_size) // hop_size + 1
    blocks_per_second = fs // hop_size

    H_A_model = np.copy(H_A1_true)
    H_B_model = np.copy(H_B1_true)
    H_A_true = np.copy(H_A1_true)
    H_B_true = np.copy(H_B1_true)
    H_A_true_direct = np.copy(H_A1_true_direct)
    H_B_true_direct = np.copy(H_B1_true_direct)

    error_history_A = []
    error_history_B = []
    ac_history = []
    reference_signal_full = []
    output_signal_full = []
    target_diff_bright_history = []
    target_diff_dark_history = []
    mu_amplitude_history = []
    mu_phase_history = []
    phase_ratio_history = []
    adaptive_scale_factor_history = []

    power_time_avg_control = np.zeros(L_fft)
    current_phase_ratio = phase_ratio_initial
    base_mu_amplitude_vec, base_mu_phase_vec = compute_static_step_sizes(
        L_fft, pos_band_indices, neg_band_indices, mu_amplitude_low, mu_amplitude_high, current_phase_ratio
    )
    mu_amplitude_vec = base_mu_amplitude_vec.copy()
    mu_phase_vec = base_mu_phase_vec.copy()
    adaptive_update_seconds = 0.1
    adaptive_update_blocks = max(1, int(adaptive_update_seconds * fs / hop_size))

    start_time_fdaf = time.time()
    block_execution_times = []
    second_execution_times = []

    for i in range(n_blocks):
        block_start_time = time.time()
        current_time = i * hop_size / fs

        if is_non_stationary and current_time >= change_time_s:
            H_A_true = H_A2_true
            H_B_true = H_B2_true
            H_A_true_direct = H_A2_true_direct
            H_B_true_direct = H_B2_true_direct
        else:
            H_A_true = H_A1_true
            H_B_true = H_B1_true
            H_A_true_direct = H_A1_true_direct
            H_B_true_direct = H_B1_true_direct

        if i % adaptive_update_blocks == 0 and i != 0:
            if len(target_diff_bright_history) >= adaptive_update_blocks and len(target_diff_dark_history) >= adaptive_update_blocks:
                recent_diff_bright = np.mean(target_diff_bright_history[-adaptive_update_blocks:])
                recent_diff_dark = np.mean(target_diff_dark_history[-adaptive_update_blocks:])
                current_ac_value = ac_history[-1] if len(ac_history) > 0 else None

                if current_ac_value is not None:
                    ac_normalized = (current_ac_value - phase_ratio_ac_center) / phase_ratio_ac_width
                    transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))
                    target_phase_ratio = phase_ratio_initial * (1 - transition_factor) + phase_ratio_converged * transition_factor
                    smoothing = phase_ratio_smoothing
                else:
                    target_phase_ratio = phase_ratio_initial
                    smoothing = phase_ratio_smoothing

                current_phase_ratio = smoothing * current_phase_ratio + (1 - smoothing) * target_phase_ratio
                base_mu_amplitude_vec, base_mu_phase_vec = compute_static_step_sizes(
                    L_fft, pos_band_indices, neg_band_indices, mu_amplitude_low, mu_amplitude_high, current_phase_ratio
                )
                mu_amplitude_vec, mu_phase_vec, update_stats = compute_target_diff_step_sizes(
                    recent_diff_bright,
                    recent_diff_dark,
                    base_mu_amplitude_vec,
                    base_mu_phase_vec,
                    pos_band_indices,
                    alpha,
                    target_alignment_ratio,
                    alignment_sensitivity,
                    scale_factor_min,
                    scale_factor_max,
                    scale_factor_ac_center,
                    scale_factor_ac_width,
                    converged_scale_target,
                    current_ac_value,
                    current_phase_ratio,
                    mu_amplitude_high,
                    mu_amplitude_low,
                )
                adaptive_scale_factor_history.append(update_stats["scale_factor"])

        if len(pos_band_indices) > 0:
            mu_amplitude_history.append(float(np.mean(mu_amplitude_vec[pos_band_indices])))
            mu_phase_history.append(float(np.mean(mu_phase_vec[pos_band_indices])))
        else:
            mu_amplitude_history.append(float(np.mean(mu_amplitude_vec)))
            mu_phase_history.append(float(np.mean(mu_phase_vec)))
        phase_ratio_history.append(current_phase_ratio)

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

        delay_phase = np.exp(-1j * 2 * np.pi * freqs_full * delay_samples)
        d_A_primary_control_freq = H_A_true_direct[:, fixed_index, :] * X * delay_phase
        d_A_primary_control_time = ifft(d_A_primary_control_freq, axis=1).real
        if delay_samples > 0:
            n_cols = d_A_primary_control_time.shape[1]
            if delay_samples < n_cols:
                tmp = np.zeros_like(d_A_primary_control_time)
                tmp[:, delay_samples:] = d_A_primary_control_time[:, : n_cols - delay_samples]
                d_A_primary_control_time = tmp
            else:
                d_A_primary_control_time = np.zeros_like(d_A_primary_control_time)
        d_A_primary_control_valid = d_A_primary_control_time[:, hop_size:]

        d_B_block_os = desired_signal_B[start : start + hop_size]
        p_A_valid_time = p_A_time_block[:, hop_size:]
        p_B_valid_time = p_B_time_block[:, hop_size:]
        e_A_block = d_A_primary_control_valid - p_A_valid_time
        e_B_block = d_B_block_os - p_B_valid_time

        E_A_control = fft(np.hstack([np.zeros((M_B, hop_size)), e_A_block]), n=L_fft)
        E_B_control = fft(np.hstack([np.zeros((M_D, hop_size)), e_B_block]), n=L_fft)

        bright_reference = np.maximum(np.mean(np.abs(d_A_primary_control_valid)), epsilon)
        bright_reference_power = np.maximum(np.mean(np.abs(d_A_primary_control_valid) ** 2), epsilon)
        bright_power_error_ratio = np.mean(np.abs(e_A_block) ** 2) / bright_reference_power
        dark_power_error_ratio = np.mean(np.abs(p_B_valid_time) ** 2) / bright_reference_power
        bright_wave_error_ratio = np.mean(np.abs(e_A_block)) / bright_reference
        dark_wave_error_ratio = np.mean(np.abs(p_B_valid_time)) / bright_reference

        D_A_freq = fft(d_A_primary_control_valid, axis=1)
        P_A_freq = fft(p_A_valid_time, axis=1)
        P_B_freq = fft(p_B_valid_time, axis=1)
        phase_diff_A = np.angle(P_A_freq) - np.angle(D_A_freq)
        bright_phase_error_ratio = np.mean(np.abs(np.sin(phase_diff_A / 2)))
        phase_B = np.angle(P_B_freq)
        dark_phase_error_ratio = np.mean(np.abs(np.sin(phase_B / 2)))

        bright_combined_error = bright_power_error_ratio + bright_wave_error_ratio + bright_phase_error_ratio
        dark_combined_error = dark_power_error_ratio + dark_wave_error_ratio + dark_phase_error_ratio
        target_diff_bright_history.append(bright_combined_error)
        target_diff_dark_history.append(dark_combined_error)

        grad_A_per_mic = np.conj(H_A_model * X) * E_A_control[:, np.newaxis, :]
        grad_B_per_mic = np.conj(H_B_model * X) * E_B_control[:, np.newaxis, :]
        grad_A = np.sum(grad_A_per_mic, axis=0)
        grad_B = np.sum(grad_B_per_mic, axis=0)

        current_power = np.sum(np.abs(H_A_model * X) ** 2, axis=(0, 1)) + alpha * np.sum(np.abs(H_B_model * X) ** 2, axis=(0, 1))
        power_time_avg_control = forgetting_factor * power_time_avg_control + (1 - forgetting_factor) * current_power

        W_amplitude = np.abs(W) + epsilon
        W_phase = np.angle(W)
        gradient_complex_data = -1 * grad_A + alpha * grad_B
        W_normalized = W / (W_amplitude + epsilon)
        gradient_amplitude_data = np.real(gradient_complex_data * np.conj(W_normalized))
        gradient_phase = np.imag(gradient_complex_data * np.conj(W_normalized))

        mu_amplitude_normalized = mu_amplitude_vec / (delta_norm + power_time_avg_control)
        mu_phase_normalized = mu_phase_vec / (delta_norm + power_time_avg_control)
        W_amplitude_new = W_amplitude + mu_amplitude_normalized * gradient_amplitude_data
        W_phase_new = W_phase + mu_phase_normalized * gradient_phase

        if leak_rate > 0.0:
            W_amplitude_new = W_amplitude_new * (1.0 - leak_rate)

        W_amplitude_new = np.maximum(W_amplitude_new, epsilon)
        W_amplitude_new = np.minimum(W_amplitude_new, 2.0)
        W = W_amplitude_new * np.exp(1j * W_phase_new)
        W[fixed_index, :] = fixed_gain

        ac_block = 10 * np.log10(np.mean(p_A_valid_time**2) / (np.mean(p_B_valid_time**2) + epsilon) + epsilon)
        ac_history.append(ac_block)
        error_history_A.append(np.mean(e_A_block**2))
        error_history_B.append(np.mean(e_B_block**2))

        d_A_primary_freq = H_A_true_direct[:, fixed_index, :] * X * delay_phase
        d_A_primary_time = ifft(d_A_primary_freq, axis=1).real
        if delay_samples > 0:
            n_cols_ref = d_A_primary_time.shape[1]
            if delay_samples < n_cols_ref:
                tmp_ref = np.zeros_like(d_A_primary_time)
                tmp_ref[:, delay_samples:] = d_A_primary_time[:, : n_cols_ref - delay_samples]
                d_A_primary_time = tmp_ref
            else:
                d_A_primary_time = np.zeros_like(d_A_primary_time)
        d_A_primary_valid = d_A_primary_time[:, hop_size:]
        bright_desired_mean = np.mean(d_A_primary_valid, axis=0)
        bright_observed_mean = np.mean(p_A_valid_time, axis=0)
        reference_signal_full.append(bright_desired_mean.copy())
        output_signal_full.append(bright_observed_mean.copy())

        block_execution_times.append(time.time() - block_start_time)
        if i > 0 and (i + 1) % blocks_per_second == 0:
            second_execution_times.append(np.sum(block_execution_times[-blocks_per_second:]))

    total_fdaf_time = time.time() - start_time_fdaf
    print(f"FDAF適応完了。 (所要時間: {total_fdaf_time:.2f}秒)")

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
        "leak_rate": leak_rate,
        "time_ac": np.arange(len(ac_history)) * (hop_size / fs),
        "ac_history": np.array(ac_history),
        "time_centers": np.array(time_centers),
        "sdr_history": np.array(sdr_history),
        "pesq_history": np.array(pesq_history),
        "summary": {
            "final_ac": float(np.mean(ac_history[-blocks_per_second:])) if len(ac_history) >= blocks_per_second else float(np.mean(ac_history)),
            "final_sdr": float(np.nanmean(sdr_history[-5:])) if len(sdr_history) > 0 else np.nan,
            "final_pesq": float(np.nanmean(pesq_history[-5:])) if len(pesq_history) > 0 else np.nan,
        },
    }


def rate_tag(leak_rate):
    return f"{leak_rate:.4f}".replace(".", "p")


def save_results(results):
    tag = rate_tag(results["leak_rate"])
    np.savez(
        os.path.join(COMPARISON_DIR, f"leak_rate_ac_{tag}.npz"),
        leak_rate=results["leak_rate"],
        time=results["time_ac"],
        ac_history=results["ac_history"],
    )
    np.savez(
        os.path.join(COMPARISON_DIR, f"leak_rate_sdr_pesq_{tag}.npz"),
        leak_rate=results["leak_rate"],
        time_centers=results["time_centers"],
        sdr_history=results["sdr_history"],
        pesq_history=results["pesq_history"],
    )


def plot_overlay(results_list, shared):
    colors = {0.0: "tab:blue", 0.001: "tab:orange", 0.01: "tab:green"}
    labels = {0.0: "leak_rate=0.0000", 0.001: "leak_rate=0.0010", 0.01: "leak_rate=0.0100"}

    fig_ac, ax_ac = plt.subplots(figsize=(11, 4))
    for results in results_list:
        lr = results["leak_rate"]
        ax_ac.plot(results["time_ac"], results["ac_history"], linewidth=1.8, color=colors.get(lr, None), label=labels.get(lr, f"leak_rate={lr:.4f}"))
    ax_ac.axvline(x=30, color="r", linestyle="--", alpha=0.5, label="プラント変化")
    ax_ac.set_title("学習中の音響コントラスト(AC)の推移")
    ax_ac.set_xlabel("時間 [s]")
    ax_ac.set_ylabel("音響コントラスト [dB]")
    ax_ac.grid(True)
    ax_ac.legend(loc="best")
    ax_ac.text(
        0.98,
        0.95,
        " / ".join(labels.values()),
        transform=ax_ac.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
    )
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "leak_rate_ac_overlay.png"), dpi=300, bbox_inches="tight")

    fig_sp, (ax_sdr, ax_pesq) = plt.subplots(2, 1, figsize=(11, 8), sharex=False)
    for results in results_list:
        lr = results["leak_rate"]
        ax_sdr.plot(results["time_centers"], results["sdr_history"], linewidth=1.8, color=colors.get(lr, None), label=labels.get(lr, f"leak_rate={lr:.4f}"))
    ax_sdr.set_title("SDR の時間推移")
    ax_sdr.set_ylabel("SDR [dB]")
    ax_sdr.grid(True)
    ax_sdr.legend(loc="best")
    ax_sdr.text(
        0.98,
        0.95,
        "leak_rate: 0.0000 / 0.0010 / 0.0100",
        transform=ax_sdr.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
    )

    for results in results_list:
        lr = results["leak_rate"]
        ax_pesq.plot(results["time_centers"], results["pesq_history"], linewidth=1.8, color=colors.get(lr, None), label=labels.get(lr, f"leak_rate={lr:.4f}"))
    ax_pesq.set_title("PESQ の時間推移")
    ax_pesq.set_xlabel("時間 [s]")
    ax_pesq.set_ylabel("PESQ")
    ax_pesq.grid(True)
    ax_pesq.legend(loc="best")
    ax_pesq.text(
        0.98,
        0.95,
        "leak_rate: 0.0000 / 0.0010 / 0.0100",
        transform=ax_pesq.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
    )
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "leak_rate_sdr_pesq_overlay.png"), dpi=300, bbox_inches="tight")


def main():
    leak_rates = [0.0, 0.001, 0.01]
    shared = build_shared_environment()
    results_list = []
    for leak_rate in leak_rates:
        results = run_simulation(leak_rate, shared)
        save_results(results)
        results_list.append(results)
        print(
            f"leak_rate={leak_rate:.4f}: AC={results['summary']['final_ac']:.2f} dB, "
            f"SDR={results['summary']['final_sdr']:.2f} dB, PESQ={results['summary']['final_pesq']:.3f}"
        )

    plot_overlay(results_list, shared)
    plt.show()


if __name__ == "__main__":
    main()