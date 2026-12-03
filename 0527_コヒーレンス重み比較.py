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
COMPARISON_LOGS_DIR = os.path.join(SCRIPT_DIR, "comparison_logs")
COMPARISON_SWEEP_DIR = os.path.join(COMPARISON_LOGS_DIR, "coherence_weight_sweep")
os.makedirs(COMPARISON_SWEEP_DIR, exist_ok=True)


IS_NON_STATIONARY = True
CHANGE_TIME_S = 30

ROOM_DIM = [10, 8, 4]
FS = 4000
N_SPEAKERS = 10
MAX_ORDER = 3

ARC_CENTER = np.array([ROOM_DIM[0] / 2, 2.5, ROOM_DIM[2] / 2])
RADIUS = 1.5
ANGLES = np.linspace(-0.45, 0.45, N_SPEAKERS)
SPEAKER_POSITIONS = np.array(
    [
        ARC_CENTER[0] + RADIUS * np.cos(ANGLES),
        ARC_CENTER[1] + RADIUS * np.sin(ANGLES),
        np.full(N_SPEAKERS, ARC_CENTER[2]),
    ]
).T

FIXED_INDEX = N_SPEAKERS - 1
FIXED_GAIN = 1 + 0j

M_B = 8
M_D = 8
MIC_SEPARATION = 0.8
MIC_INTERVAL = 0.04

MIC_LINE_B = np.linspace(-((M_B - 1) * MIC_INTERVAL) / 2, ((M_B - 1) * MIC_INTERVAL) / 2, M_B)
MIC_LINE_D = np.linspace(-((M_D - 1) * MIC_INTERVAL) / 2, ((M_D - 1) * MIC_INTERVAL) / 2, M_D)
ZONE_CENTER_Y = ARC_CENTER[1] + 2.0

BRIGHT_ZONE_CENTER_1 = np.array([ARC_CENTER[0] - MIC_SEPARATION / 2, ZONE_CENTER_Y, ARC_CENTER[2]])
DARK_ZONE_CENTER_1 = np.array([ARC_CENTER[0] + MIC_SEPARATION / 2, ZONE_CENTER_Y, ARC_CENTER[2]])
POINTS_A1 = np.array(
    [
        BRIGHT_ZONE_CENTER_1[0] + MIC_LINE_B,
        np.full(M_B, BRIGHT_ZONE_CENTER_1[1]),
        np.full(M_B, BRIGHT_ZONE_CENTER_1[2]),
    ]
).T
POINTS_B1 = np.array(
    [
        DARK_ZONE_CENTER_1[0] + MIC_LINE_D,
        np.full(M_D, DARK_ZONE_CENTER_1[1]),
        np.full(M_D, DARK_ZONE_CENTER_1[2]),
    ]
).T

POS2_SHIFT = 0.28
BRIGHT_ZONE_CENTER_2 = BRIGHT_ZONE_CENTER_1 + np.array([0, POS2_SHIFT, 0])
DARK_ZONE_CENTER_2 = DARK_ZONE_CENTER_1 + np.array([0, POS2_SHIFT, 0])
POINTS_A2 = np.array(
    [
        BRIGHT_ZONE_CENTER_2[0] + MIC_LINE_B,
        np.full(M_B, BRIGHT_ZONE_CENTER_2[1]),
        np.full(M_B, BRIGHT_ZONE_CENTER_2[2]),
    ]
).T
POINTS_B2 = np.array(
    [
        DARK_ZONE_CENTER_2[0] + MIC_LINE_D,
        np.full(M_D, DARK_ZONE_CENTER_2[1]),
        np.full(M_D, DARK_ZONE_CENTER_2[2]),
    ]
).T

MIC_LOCATIONS = np.vstack((POINTS_A1, POINTS_B1, POINTS_A2, POINTS_B2)).T

L = 512
L_FFT = 2 * L
HOP_SIZE = L
T = 100
N_SAMPLES = int(T * FS)

MU_AMPLITUDE_LOW = 0.15
MU_AMPLITUDE_HIGH = 0.10
PHASE_RATIO_INITIAL = 1.1
PHASE_RATIO_CONVERGED = 1.0
MU_PLANT = 0.1
ALPHA = 10.0
DELTA_NORM = 1e-5
FORGETTING_FACTOR = 0.85
EPSILON = 1e-12
TARGET_ALIGNMENT_RATIO = 1.50
ALIGNMENT_SENSITIVITY = 3.0
SCALE_FACTOR_MIN = 0.4
SCALE_FACTOR_MAX = 4.0
SCALE_FACTOR_AC_CENTER = 15.0
SCALE_FACTOR_AC_WIDTH = 2.0
CONVERGED_SCALE_TARGET = 1.0
PHASE_RATIO_SMOOTHING = 0.95
PHASE_RATIO_AC_CENTER = 12.5
PHASE_RATIO_AC_WIDTH = 1.0
LEAK_RATE = 0.0
DELAY_SAMPLES = 64

CONTROL_LOW_FREQ = 100
CONTROL_HIGH_FREQ = 1000

COHERENCE_WEIGHTS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]


def butter_bandpass_filter(data, lowcut, highcut, fs, order=6):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return lfilter(b, a, data)


def get_per_mic_rir(s_all_mics, n_speakers, m_zone, max_len):
    s_per_mic = np.zeros((m_zone, n_speakers, max_len))
    for m_idx in range(m_zone):
        for s_idx in range(n_speakers):
            rir = s_all_mics[m_idx][s_idx]
            len_to_copy = min(len(rir), max_len)
            s_per_mic[m_idx, s_idx, :len_to_copy] = rir[:len_to_copy]
    return s_per_mic


def extract_direct_s(s_all, thresh=1e-8):
    s_direct = np.zeros_like(s_all)
    m_zone, n_spk, _ = s_all.shape
    for m in range(m_zone):
        for s in range(n_spk):
            rir = s_all[m, s, :]
            inds = np.where(np.abs(rir) > thresh)[0]
            if inds.size > 0:
                first_idx = int(inds[0])
                s_direct[m, s, first_idx] = rir[first_idx]
    return s_direct


def build_scene():
    print("--- 1. RIR計算 (Position 1 & 2) ---")
    start_time_rir = time.time()

    room = pra.ShoeBox(ROOM_DIM, fs=FS, max_order=MAX_ORDER, sigma2_awgn=0)
    for pos in SPEAKER_POSITIONS:
        room.add_source(pos)
    room.add_microphone_array(MIC_LOCATIONS)
    room.compute_rir()

    print(f"RIR計算完了。 (所要時間: {time.time() - start_time_rir:.4f}秒)")

    rir_a1 = room.rir[:M_B]
    rir_b1 = room.rir[M_B : M_B + M_D]
    rir_a2 = room.rir[M_B + M_D : M_B + M_D + M_B]
    rir_b2 = room.rir[M_B + M_D + M_B :]

    max_rir_len = 0
    for rir_list_pos in room.rir:
        for rir_list in rir_list_pos:
            if len(rir_list) > max_rir_len:
                max_rir_len = len(rir_list)
    max_len_l = min(max_rir_len, L)

    s_a1 = get_per_mic_rir(rir_a1, N_SPEAKERS, M_B, max_len_l)
    s_b1 = get_per_mic_rir(rir_b1, N_SPEAKERS, M_D, max_len_l)
    s_a2 = get_per_mic_rir(rir_a2, N_SPEAKERS, M_B, max_len_l)
    s_b2 = get_per_mic_rir(rir_b2, N_SPEAKERS, M_D, max_len_l)

    h_a1_true = fft(s_a1, n=L_FFT, axis=2)
    h_b1_true = fft(s_b1, n=L_FFT, axis=2)
    h_a2_true = fft(s_a2, n=L_FFT, axis=2)
    h_b2_true = fft(s_b2, n=L_FFT, axis=2)

    s_a1_direct = extract_direct_s(s_a1)
    s_b1_direct = extract_direct_s(s_b1)
    s_a2_direct = extract_direct_s(s_a2)
    s_b2_direct = extract_direct_s(s_b2)

    h_a1_true_direct = fft(s_a1_direct, n=L_FFT, axis=2)
    h_b1_true_direct = fft(s_b1_direct, n=L_FFT, axis=2)
    h_a2_true_direct = fft(s_a2_direct, n=L_FFT, axis=2)
    h_b2_true_direct = fft(s_b2_direct, n=L_FFT, axis=2)

    return {
        "h_a1_true": h_a1_true,
        "h_b1_true": h_b1_true,
        "h_a2_true": h_a2_true,
        "h_b2_true": h_b2_true,
        "h_a1_true_direct": h_a1_true_direct,
        "h_b1_true_direct": h_b1_true_direct,
        "h_a2_true_direct": h_a2_true_direct,
        "h_b2_true_direct": h_b2_true_direct,
    }


def compute_static_step_sizes(pos_band_indices, neg_band_indices, phase_ratio=1.5):
    mu_amp_vec = np.zeros(L_FFT)
    mu_phase_vec = np.zeros(L_FFT)
    if len(pos_band_indices) > 0:
        mu_amp_band = np.linspace(MU_AMPLITUDE_LOW, MU_AMPLITUDE_HIGH, len(pos_band_indices))
        mu_phase_band = mu_amp_band * phase_ratio
        mu_amp_vec[pos_band_indices] = mu_amp_band
        mu_amp_vec[neg_band_indices] = mu_amp_band[::-1]
        mu_phase_vec[pos_band_indices] = mu_phase_band
        mu_phase_vec[neg_band_indices] = mu_phase_band[::-1]
    else:
        mu_amp_vec.fill(MU_AMPLITUDE_HIGH)
        mu_phase_vec.fill(MU_AMPLITUDE_HIGH * phase_ratio)
    return mu_amp_vec, mu_phase_vec


def compute_target_diff_step_sizes(
    diff_ratio_bright,
    diff_ratio_dark,
    base_mu_amp,
    current_phase_ratio,
    current_ac=None,
):
    alignment_metric = (diff_ratio_bright + ALPHA * diff_ratio_dark) / (1.0 + ALPHA)
    deviation = alignment_metric - TARGET_ALIGNMENT_RATIO
    scale_factor_base = 0.3 + ALIGNMENT_SENSITIVITY * deviation

    if current_ac is not None and not np.isnan(current_ac):
        ac_normalized = (current_ac - SCALE_FACTOR_AC_CENTER) / SCALE_FACTOR_AC_WIDTH
        ac_transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))
        scale_factor_raw = scale_factor_base * (1 - ac_transition_factor) + CONVERGED_SCALE_TARGET * ac_transition_factor
    else:
        scale_factor_raw = scale_factor_base

    scale_factor = np.clip(scale_factor_raw, SCALE_FACTOR_MIN, SCALE_FACTOR_MAX)
    mu_amp_vec = base_mu_amp * scale_factor
    mu_phase_vec = mu_amp_vec * current_phase_ratio

    mu_amp_vec = np.clip(mu_amp_vec, MU_AMPLITUDE_HIGH * SCALE_FACTOR_MIN, MU_AMPLITUDE_LOW * SCALE_FACTOR_MAX)
    mu_phase_vec = np.clip(
        mu_phase_vec,
        MU_AMPLITUDE_HIGH * SCALE_FACTOR_MIN * current_phase_ratio,
        MU_AMPLITUDE_LOW * SCALE_FACTOR_MAX * current_phase_ratio,
    )

    return mu_amp_vec, mu_phase_vec, scale_factor, alignment_metric


def run_single_experiment(coherence_update_weight, scene, seed=42):
    print(f"\n=== coherence_update_weight = {coherence_update_weight:.3f} ===")
    np.random.seed(seed)

    h_a1_true = scene["h_a1_true"]
    h_b1_true = scene["h_b1_true"]
    h_a2_true = scene["h_a2_true"]
    h_b2_true = scene["h_b2_true"]
    h_a1_true_direct = scene["h_a1_true_direct"]
    h_a2_true_direct = scene["h_a2_true_direct"]

    current_method_tag = f"coherence_w_{coherence_update_weight:.3f}".replace(".", "p")
    result_path = os.path.join(COMPARISON_SWEEP_DIR, f"{current_method_tag}.npz")

    w_initial = np.zeros((N_SPEAKERS, L))
    w_initial[:, 0] = 1.0
    W = fft(w_initial, n=L_FFT, axis=1)

    desired_signal_b = np.zeros(N_SAMPLES)

    white_noise = np.random.randn(N_SAMPLES)
    source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, FS)

    freqs_full = np.fft.fftfreq(L_FFT, 1 / FS)
    pos_band_indices = np.where((freqs_full >= CONTROL_LOW_FREQ) & (freqs_full <= CONTROL_HIGH_FREQ))[0]
    neg_band_indices = np.where((freqs_full <= -CONTROL_LOW_FREQ) & (freqs_full >= -CONTROL_HIGH_FREQ))[0]

    current_phase_ratio = PHASE_RATIO_INITIAL
    base_mu_amplitude_vec, base_mu_phase_vec = compute_static_step_sizes(
        pos_band_indices,
        neg_band_indices,
        current_phase_ratio,
    )
    mu_amplitude_vec = base_mu_amplitude_vec.copy()
    mu_phase_vec = base_mu_phase_vec.copy()

    adaptive_update_seconds = 0.1
    adaptive_update_blocks = max(1, int(adaptive_update_seconds * FS / HOP_SIZE))

    n_blocks = (N_SAMPLES - HOP_SIZE) // HOP_SIZE + 1
    x_buffer = np.zeros(L_FFT)
    power_time_avg_control = np.zeros(L_FFT)

    H_A_model = np.copy(h_a1_true)
    H_B_model = np.copy(h_b1_true)

    ac_history = []
    error_history_a = []
    error_history_b = []
    target_diff_bright_history = []
    target_diff_dark_history = []
    alignment_metric_history = []
    reference_signal_full = []
    output_signal_full = []

    start_time_fdaf = time.time()

    for i in range(n_blocks):
        current_time = i * HOP_SIZE / FS
        if IS_NON_STATIONARY and current_time >= CHANGE_TIME_S:
            h_a_true, h_b_true = h_a2_true, h_b2_true
            h_a_true_direct = h_a2_true_direct
        else:
            h_a_true, h_b_true = h_a1_true, h_b1_true
            h_a_true_direct = h_a1_true_direct

        if i % adaptive_update_blocks == 0 and i != 0:
            if len(target_diff_bright_history) >= adaptive_update_blocks and len(target_diff_dark_history) >= adaptive_update_blocks:
                recent_diff_bright = float(np.mean(target_diff_bright_history[-adaptive_update_blocks:]))
                recent_diff_dark = float(np.mean(target_diff_dark_history[-adaptive_update_blocks:]))
                current_ac_value = ac_history[-1] if len(ac_history) > 0 else None

                if current_ac_value is not None:
                    ac_normalized = (current_ac_value - PHASE_RATIO_AC_CENTER) / PHASE_RATIO_AC_WIDTH
                    transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))
                    target_phase_ratio = PHASE_RATIO_INITIAL * (1 - transition_factor) + PHASE_RATIO_CONVERGED * transition_factor
                else:
                    target_phase_ratio = PHASE_RATIO_INITIAL

                current_phase_ratio = PHASE_RATIO_SMOOTHING * current_phase_ratio + (1 - PHASE_RATIO_SMOOTHING) * target_phase_ratio
                base_mu_amplitude_vec, _ = compute_static_step_sizes(pos_band_indices, neg_band_indices, current_phase_ratio)
                mu_amplitude_vec, mu_phase_vec, _, _ = compute_target_diff_step_sizes(
                    recent_diff_bright,
                    recent_diff_dark,
                    base_mu_amplitude_vec,
                    current_phase_ratio,
                    current_ac=current_ac_value,
                )

        start = i * HOP_SIZE
        x_buffer[:HOP_SIZE] = x_buffer[HOP_SIZE:]
        x_buffer[HOP_SIZE:] = source_signal[start : start + HOP_SIZE]
        X = fft(x_buffer, n=L_FFT)
        U = W * X

        p_a_time_block = ifft(np.sum(h_a_true * U[np.newaxis, :, :], axis=1), axis=1).real
        p_b_time_block = ifft(np.sum(h_b_true * U[np.newaxis, :, :], axis=1), axis=1).real

        P_A_observed = fft(p_a_time_block, axis=1)
        P_B_observed = fft(p_b_time_block, axis=1)

        p_model_a_freq = np.sum(H_A_model * U[np.newaxis, :, :], axis=1)
        p_model_b_freq = np.sum(H_B_model * U[np.newaxis, :, :], axis=1)

        E_ident_A = P_A_observed - p_model_a_freq
        E_ident_B = P_B_observed - p_model_b_freq

        norm_power_plant = np.sum(np.abs(U) ** 2, axis=0)
        grad_H_A = np.conj(U)[np.newaxis, :, :] * E_ident_A[:, np.newaxis, :]
        grad_H_B = np.conj(U)[np.newaxis, :, :] * E_ident_B[:, np.newaxis, :]
        H_A_model += (MU_PLANT / (DELTA_NORM + norm_power_plant)) * grad_H_A
        H_B_model += (MU_PLANT / (DELTA_NORM + norm_power_plant)) * grad_H_B

        delay_phase = np.exp(-1j * 2 * np.pi * freqs_full * DELAY_SAMPLES)
        d_a_primary_control_freq = h_a_true[:, FIXED_INDEX, :] * X * delay_phase
        d_a_primary_control_time = ifft(d_a_primary_control_freq, axis=1).real
        if DELAY_SAMPLES > 0:
            n_cols = d_a_primary_control_time.shape[1]
            if DELAY_SAMPLES < n_cols:
                tmp = np.zeros_like(d_a_primary_control_time)
                tmp[:, DELAY_SAMPLES:] = d_a_primary_control_time[:, : n_cols - DELAY_SAMPLES]
                d_a_primary_control_time = tmp
            else:
                d_a_primary_control_time = np.zeros_like(d_a_primary_control_time)

        d_a_primary_control_valid = d_a_primary_control_time[:, HOP_SIZE:]
        d_b_block_os = desired_signal_b[start : start + HOP_SIZE]
        p_a_valid_time = p_a_time_block[:, HOP_SIZE:]
        p_b_valid_time = p_b_time_block[:, HOP_SIZE:]

        e_a_block = d_a_primary_control_valid - p_a_valid_time
        e_b_block = d_b_block_os - p_b_valid_time

        bright_reference = np.maximum(np.mean(np.abs(d_a_primary_control_valid)), EPSILON)
        bright_diff_ratio = np.mean(np.abs(e_a_block)) / bright_reference
        dark_diff_ratio = np.mean(np.abs(p_b_valid_time)) / bright_reference

        bright_reference_power = np.maximum(np.mean(np.abs(d_a_primary_control_valid) ** 2), EPSILON)
        bright_power_error_ratio = np.mean(np.abs(e_a_block) ** 2) / bright_reference_power
        dark_power_error_ratio = np.mean(np.abs(p_b_valid_time) ** 2) / bright_reference_power

        D_A_freq = fft(d_a_primary_control_valid, axis=1)
        P_A_freq = fft(p_a_valid_time, axis=1)
        Sxy = np.mean(D_A_freq * np.conj(P_A_freq), axis=0)
        Sxx = np.mean(np.abs(D_A_freq) ** 2, axis=0)
        Syy = np.mean(np.abs(P_A_freq) ** 2, axis=0)
        msc = np.abs(Sxy) ** 2 / (Sxx * Syy + EPSILON)
        if len(pos_band_indices) > 0:
            bright_coherence_error = 1.0 - np.mean(msc[pos_band_indices])
        else:
            bright_coherence_error = 1.0 - np.mean(msc)

        _ = bright_power_error_ratio + bright_coherence_error
        _ = dark_power_error_ratio

        bright_desired_norm = d_a_primary_control_valid / (np.abs(d_a_primary_control_valid) + EPSILON)
        bright_observed_norm = p_a_valid_time / (np.abs(p_a_valid_time) + EPSILON)
        coherence_error_time = bright_desired_norm - bright_observed_norm
        E_A_coherence = fft(np.hstack([np.zeros((M_B, HOP_SIZE)), coherence_error_time]), n=L_FFT)

        target_diff_bright_history.append(bright_diff_ratio)
        target_diff_dark_history.append(dark_diff_ratio)
        alignment_metric_history.append((bright_diff_ratio + ALPHA * dark_diff_ratio) / (1.0 + ALPHA))

        X_filtered_A_per_mic = H_A_model * X
        X_filtered_B_per_mic = H_B_model * X
        E_A_control = fft(np.hstack([np.zeros((M_B, HOP_SIZE)), e_a_block]), n=L_FFT)
        E_B_control = fft(np.hstack([np.zeros((M_D, HOP_SIZE)), e_b_block]), n=L_FFT)

        grad_A_per_mic = np.conj(X_filtered_A_per_mic) * E_A_control[:, np.newaxis, :]
        grad_B_per_mic = np.conj(X_filtered_B_per_mic) * E_B_control[:, np.newaxis, :]
        grad_A_coherence_per_mic = np.conj(X_filtered_A_per_mic) * E_A_coherence[:, np.newaxis, :]

        grad_A = np.sum(grad_A_per_mic, axis=0)
        grad_B = np.sum(grad_B_per_mic, axis=0)
        grad_A_coherence = np.sum(grad_A_coherence_per_mic, axis=0)

        current_power = np.sum(np.abs(X_filtered_A_per_mic) ** 2, axis=(0, 1)) + ALPHA * np.sum(
            np.abs(X_filtered_B_per_mic) ** 2, axis=(0, 1)
        )
        power_time_avg_control = FORGETTING_FACTOR * power_time_avg_control + (1 - FORGETTING_FACTOR) * current_power

        W_amplitude = np.abs(W) + EPSILON
        W_phase = np.angle(W)
        gradient_complex_data = -1 * grad_A + ALPHA * grad_B + coherence_update_weight * grad_A_coherence
        W_normalized = W / (W_amplitude + EPSILON)
        gradient_amplitude_data = np.real(gradient_complex_data * np.conj(W_normalized))
        gradient_phase = np.imag(gradient_complex_data * np.conj(W_normalized))

        mu_amplitude_normalized = mu_amplitude_vec / (DELTA_NORM + power_time_avg_control)
        mu_phase_normalized = mu_phase_vec / (DELTA_NORM + power_time_avg_control)

        W_amplitude_new = W_amplitude + mu_amplitude_normalized * gradient_amplitude_data
        W_phase_new = W_phase + mu_phase_normalized * gradient_phase
        if LEAK_RATE > 0.0:
            W_amplitude_new = W_amplitude_new * (1.0 - LEAK_RATE)

        W_amplitude_new = np.maximum(W_amplitude_new, EPSILON)
        W_amplitude_new = np.minimum(W_amplitude_new, 2.0)
        W = W_amplitude_new * np.exp(1j * W_phase_new)
        W[FIXED_INDEX, :] = FIXED_GAIN

        d_a_primary_freq = h_a_true_direct[:, FIXED_INDEX, :] * X * delay_phase
        d_a_primary_time = ifft(d_a_primary_freq, axis=1).real
        if DELAY_SAMPLES > 0:
            n_cols_ref = d_a_primary_time.shape[1]
            if DELAY_SAMPLES < n_cols_ref:
                tmp_ref = np.zeros_like(d_a_primary_time)
                tmp_ref[:, DELAY_SAMPLES:] = d_a_primary_time[:, : n_cols_ref - DELAY_SAMPLES]
                d_a_primary_time = tmp_ref
            else:
                d_a_primary_time = np.zeros_like(d_a_primary_time)

        d_a_primary_valid = d_a_primary_time[:, HOP_SIZE:]
        bright_desired_mean = np.mean(d_a_primary_valid, axis=0)
        bright_observed_mean = np.mean(p_a_valid_time, axis=0)
        reference_signal_full.append(bright_desired_mean.copy())
        output_signal_full.append(bright_observed_mean.copy())

        power_a = np.mean(p_a_valid_time**2)
        power_b = np.mean(p_b_valid_time**2)
        ac_history.append(10 * np.log10(power_a / (power_b + EPSILON) + EPSILON))
        error_history_a.append(np.mean(e_a_block**2))
        error_history_b.append(np.mean(e_b_block**2))

        if i > 0 and (i + 1) % (FS // HOP_SIZE) == 0:
            avg_ac_last_second = np.mean(ac_history[-(FS // HOP_SIZE):])
            avg_error_a_db = 10 * np.log10(np.mean(error_history_a[-(FS // HOP_SIZE):]) + EPSILON)
            avg_error_b_db = 10 * np.log10(np.mean(error_history_b[-(FS // HOP_SIZE):]) + EPSILON)
            print(
                f"経過時間 {current_time + 1:.0f}秒, AC: {avg_ac_last_second:.2f} dB, "
                f"誤差(BZ){avg_error_a_db:.2f} dB, (DZ){avg_error_b_db:.2f} dB"
            )

    total_fdaf_time = time.time() - start_time_fdaf
    print(f"FDAF適応完了。 (所要時間: {total_fdaf_time:.2f}秒)")

    reference_full = np.concatenate(reference_signal_full)
    output_full = np.concatenate(output_signal_full)

    window_length = int(1.0 * FS)
    hop_length = int(0.5 * FS)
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
        ref_window_filtered = butter_bandpass_filter(ref_window, 100.0, 1000.0, FS)
        out_window_filtered = butter_bandpass_filter(out_window, 100.0, 1000.0, FS)
        time_centers.append((start_idx + end_idx) / 2 / FS)

        try:
            sdr_val, _, _, _ = mir_eval.separation.bss_eval_sources(
                ref_window_filtered.reshape(1, -1),
                out_window_filtered.reshape(1, -1),
                compute_permutation=False,
            )
            sdr_history.append(float(sdr_val[0]))
        except Exception:
            sdr_history.append(np.nan)

        try:
            ref_8k = resample(ref_window_filtered, len(ref_window_filtered) * 2)
            out_8k = resample(out_window_filtered, len(out_window_filtered) * 2)
            pesq_history.append(float(pesq(8000, ref_8k, out_8k, "nb")))
        except Exception:
            pesq_history.append(np.nan)

    print("SDR/PESQ計算完了。")

    ac_time = np.arange(len(ac_history)) * (HOP_SIZE / FS)
    sdr_time = np.array(time_centers)

    np.savez(
        result_path,
        coherence_update_weight=coherence_update_weight,
        ac_history=np.array(ac_history),
        ac_time=ac_time,
        sdr_history=np.array(sdr_history),
        pesq_history=np.array(pesq_history),
        sdr_time=sdr_time,
        pesq_time=sdr_time,
    )

    return {
        "weight": coherence_update_weight,
        "label": f"w={coherence_update_weight:.3f}",
        "ac_time": ac_time,
        "ac_history": np.array(ac_history),
        "sdr_time": sdr_time,
        "sdr_history": np.array(sdr_history),
        "pesq_time": sdr_time,
        "pesq_history": np.array(pesq_history),
        "result_path": result_path,
    }


def plot_overlaid_results(results):
    if not results:
        return

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(results)))
    fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=False)

    for color, result in zip(colors, results):
        axes[0].plot(result["ac_time"], result["ac_history"], color=color, linewidth=1.8, label=result["label"])
        axes[1].plot(result["sdr_time"], result["sdr_history"], color=color, linewidth=1.8, label=result["label"])
        axes[2].plot(result["pesq_time"], result["pesq_history"], color=color, linewidth=1.8, label=result["label"])

    for ax, title, ylabel in [
        (axes[0], "ACの時間推移", "AC [dB]"),
        (axes[1], "SDRの時間推移", "SDR [dB]"),
        (axes[2], "PESQの時間推移", "PESQ"),
    ]:
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if IS_NON_STATIONARY:
            ax.axvline(CHANGE_TIME_S, color="r", linestyle="--", alpha=0.6, linewidth=1.2)
        ax.legend(loc="best", fontsize=9)

    axes[2].set_xlabel("時間 [s]")
    fig.suptitle("coherence_update_weight 別の AC / SDR / PESQ 比較", fontsize=14)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])

    fig_path = os.path.join(COMPARISON_SWEEP_DIR, "coherence_weight_overlay.png")
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    print(f"重ね描きグラフを保存: {fig_path}")
    plt.show()


def print_summary(results):
    print("\n=== 比較サマリ ===")
    for result in results:
        ac_tail = float(np.nanmean(result["ac_history"][-10:])) if len(result["ac_history"]) >= 10 else float(np.nanmean(result["ac_history"]))
        sdr_tail = float(np.nanmean(result["sdr_history"][-5:])) if len(result["sdr_history"]) >= 5 else float(np.nanmean(result["sdr_history"]))
        pesq_tail = float(np.nanmean(result["pesq_history"][-5:])) if len(result["pesq_history"]) >= 5 else float(np.nanmean(result["pesq_history"]))
        print(
            f"{result['label']}: AC末尾平均={ac_tail:.2f} dB, "
            f"SDR末尾平均={sdr_tail:.2f} dB, PESQ末尾平均={pesq_tail:.3f}"
        )


def main():
    print("--- 0. シミュレーション準備 ---")
    print("音源: 帯域ホワイトノイズ (100-1000Hz)")
    scene = build_scene()

    results = []
    for weight in COHERENCE_WEIGHTS:
        results.append(run_single_experiment(weight, scene, seed=42))

    print_summary(results)
    plot_overlaid_results(results)

    print("\n" + "=" * 80)
    print("coherence_update_weight 比較シミュレーション完了")
    print("=" * 80)


if __name__ == "__main__":
    main()