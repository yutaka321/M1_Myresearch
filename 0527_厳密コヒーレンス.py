import os
import time

import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import mir_eval
import numpy as np
import pyroomacoustics as pra
from pesq import pesq
from scipy.fft import fft, ifft
from scipy.signal import butter, lfilter


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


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


def compute_static_step_sizes(
    pos_band_indices,
    l_fft,
    mu_amplitude_low=0.15,
    mu_amplitude_high=0.10,
    phase_ratio=1.0,
):
    mu_amp_vec = np.zeros(l_fft)
    mu_phase_vec = np.zeros(l_fft)

    if len(pos_band_indices) > 0:
        mu_amp_band = np.linspace(mu_amplitude_low, mu_amplitude_high, len(pos_band_indices))
        mu_phase_band = mu_amp_band * phase_ratio
        mu_amp_vec[pos_band_indices] = mu_amp_band
        mu_phase_vec[pos_band_indices] = mu_phase_band
    else:
        mu_amp_vec.fill(mu_amplitude_high)
        mu_phase_vec.fill(mu_amplitude_high * phase_ratio)

    return mu_amp_vec, mu_phase_vec


def welch_segment_fft(block_2d, segment_length, overlap, n_fft, window=None):
    """Create Welch-style averaged FFT frames from a 2-D time block.

    Returns
    -------
    seg_fft : ndarray
        Shape (K, M, F), where K is the number of subsegments.
    """
    if window is None:
        window = np.hanning(segment_length)

    step = max(1, segment_length - overlap)
    n_mics, n_samples = block_2d.shape
    if n_samples < segment_length:
        padded = np.zeros((n_mics, segment_length))
        padded[:, :n_samples] = block_2d
        block_2d = padded
        n_samples = segment_length

    starts = list(range(0, n_samples - segment_length + 1, step))
    if len(starts) == 0:
        starts = [0]

    seg_fft = []
    for start in starts:
        segment = block_2d[:, start : start + segment_length] * window[None, :]
        seg_fft.append(fft(segment, n=n_fft, axis=1))

    return np.stack(seg_fft, axis=0)


def welch_coherence_mismatch_and_gradient(
    D_time,
    P_time,
    X_time,
    H_freq,
    band_indices,
    segment_length,
    overlap,
    n_fft,
    epsilon=1e-12,
):
    """Return Welch-smoothed J_coh = 1 - mean(MSC) and its gradient wrt W*.

    The spectra are estimated by averaging overlapping, windowed subsegments.
    """
    n_mics, _, n_freq = H_freq.shape
    if band_indices is None or len(band_indices) == 0:
        band_indices = np.arange(n_freq)

    band_indices = np.asarray(band_indices, dtype=int)
    band_count = max(len(band_indices), 1)

    d_seg = welch_segment_fft(D_time, segment_length, overlap, n_fft)
    p_seg = welch_segment_fft(P_time, segment_length, overlap, n_fft)
    x_seg = welch_segment_fft(X_time[None, :], segment_length, overlap, n_fft)[:, 0, :]

    n_frames = d_seg.shape[0]

    sxy = np.mean(d_seg * np.conj(p_seg), axis=(0, 1))
    sxx = np.mean(np.abs(d_seg) ** 2, axis=(0, 1)) + epsilon
    syy = np.mean(np.abs(p_seg) ** 2, axis=(0, 1)) + epsilon
    msc = np.abs(sxy) ** 2 / (sxx * syy + epsilon)

    coeff_1 = np.conj(sxy[band_indices]) / (n_frames * n_mics * sxx[band_indices] * syy[band_indices])
    coeff_2 = (np.abs(sxy[band_indices]) ** 2) / (n_frames * n_mics * sxx[band_indices] * (syy[band_indices] ** 2))

    grad_p_conj = np.zeros_like(p_seg, dtype=np.complex128)
    grad_p_conj[:, :, band_indices] = -(
        coeff_1[None, None, :] * d_seg[:, :, band_indices]
        - coeff_2[None, None, :] * p_seg[:, :, band_indices]
    ) / band_count

    chain = np.conj(x_seg)[:, None, None, band_indices] * np.conj(H_freq[None, :, :, band_indices])
    grad_w_conj_band = np.einsum("kmf,kmsf->sf", grad_p_conj[:, :, band_indices], chain)
    grad_w_conj = np.zeros((H_freq.shape[1], n_freq), dtype=np.complex128)
    grad_w_conj[:, band_indices] = grad_w_conj_band

    mismatch = 1.0 - float(np.mean(msc[band_indices]))
    return mismatch, msc, grad_w_conj


def main():
    is_non_stationary = True
    change_time_s = 30

    room_dim = [10, 8, 4]
    fs = 4000
    n_speakers = 10
    max_order = 3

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

    m_b = 8
    m_d = 8
    mic_separation = 0.8
    mic_interval = 0.04

    mic_line_b = np.linspace(-((m_b - 1) * mic_interval / 2), ((m_b - 1) * mic_interval / 2), m_b)
    mic_line_d = np.linspace(-((m_d - 1) * mic_interval / 2), ((m_d - 1) * mic_interval / 2), m_d)
    zone_center_y = arc_center[1] + 2.0
    bright_zone_center_1 = np.array([arc_center[0] - mic_separation / 2, zone_center_y, arc_center[2]])
    dark_zone_center_1 = np.array([arc_center[0] + mic_separation / 2, zone_center_y, arc_center[2]])

    points_a1 = np.array(
        [
            bright_zone_center_1[0] + mic_line_b,
            np.full(m_b, bright_zone_center_1[1]),
            np.full(m_b, bright_zone_center_1[2]),
        ]
    ).T
    points_b1 = np.array(
        [
            dark_zone_center_1[0] + mic_line_d,
            np.full(m_d, dark_zone_center_1[1]),
            np.full(m_d, dark_zone_center_1[2]),
        ]
    ).T

    pos2_shift = 0.28
    bright_zone_center_2 = bright_zone_center_1 + np.array([0, pos2_shift, 0])
    dark_zone_center_2 = dark_zone_center_1 + np.array([0, pos2_shift, 0])

    points_a2 = np.array(
        [
            bright_zone_center_2[0] + mic_line_b,
            np.full(m_b, bright_zone_center_2[1]),
            np.full(m_b, bright_zone_center_2[2]),
        ]
    ).T
    points_b2 = np.array(
        [
            dark_zone_center_2[0] + mic_line_d,
            np.full(m_d, dark_zone_center_2[1]),
            np.full(m_d, dark_zone_center_2[2]),
        ]
    ).T

    mic_locations = np.vstack((points_a1, points_b1, points_a2, points_b2)).T

    print("--- 1. RIR計算 (Position 1 & 2) ---")
    start_time_rir = time.time()
    room = pra.ShoeBox(room_dim, fs=fs, max_order=max_order, sigma2_awgn=0)
    for pos in speaker_positions:
        room.add_source(pos)
    room.add_microphone_array(mic_locations)
    room.compute_rir()
    print(f"RIR計算完了。 (所要時間: {time.time() - start_time_rir:.4f}秒)")

    l = 512
    l_fft = 2 * l
    hop_size = l

    rir_a1 = room.rir[:m_b]
    rir_b1 = room.rir[m_b : m_b + m_d]
    rir_a2 = room.rir[m_b + m_d : m_b + m_d + m_b]
    rir_b2 = room.rir[m_b + m_d + m_b :]

    max_rir_len = 0
    for rir_list_pos in room.rir:
        for rir_list in rir_list_pos:
            if len(rir_list) > max_rir_len:
                max_rir_len = len(rir_list)
    max_len_l = min(max_rir_len, l)

    s_a1 = get_per_mic_rir(rir_a1, n_speakers, m_b, max_len_l)
    s_b1 = get_per_mic_rir(rir_b1, n_speakers, m_d, max_len_l)
    s_a2 = get_per_mic_rir(rir_a2, n_speakers, m_b, max_len_l)
    s_b2 = get_per_mic_rir(rir_b2, n_speakers, m_d, max_len_l)

    h_a1_true = fft(s_a1, n=l_fft, axis=2)
    h_b1_true = fft(s_b1, n=l_fft, axis=2)
    h_a2_true = fft(s_a2, n=l_fft, axis=2)
    h_b2_true = fft(s_b2, n=l_fft, axis=2)

    s_a1_direct = extract_direct_s(s_a1)
    s_b1_direct = extract_direct_s(s_b1)
    s_a2_direct = extract_direct_s(s_a2)
    s_b2_direct = extract_direct_s(s_b2)
    h_a1_true_direct = fft(s_a1_direct, n=l_fft, axis=2)
    h_b1_true_direct = fft(s_b1_direct, n=l_fft, axis=2)
    h_a2_true_direct = fft(s_a2_direct, n=l_fft, axis=2)
    h_b2_true_direct = fft(s_b2_direct, n=l_fft, axis=2)

    print("\n--- 2. 初期フィルタ設定 ---")
    w_initial = np.zeros((n_speakers, l))
    w_initial[:, 0] = 1.0
    print("初期フィルタ(時間領域)を設定完了。")

    mu_amplitude_low = 0.15
    mu_amplitude_high = 0.10
    phase_ratio = 1.0
    mu_plant = 0.1
    alpha = 10.0
    delta_norm = 1e-5
    forgetting_factor = 0.85
    epsilon = 1e-12
    coherence_update_weight = 0.35
    gradient_norm_epsilon = 1e-12
    leak_rate = 0.0

    tikhonov_enabled = leak_rate > 0.0

    comparison_logs_dir = os.path.join(SCRIPT_DIR, "comparison_logs", "strict_coherence")
    os.makedirs(comparison_logs_dir, exist_ok=True)
    comparison_method_tag = os.path.splitext(os.path.basename(__file__))[0]
    comparison_result_path = os.path.join(comparison_logs_dir, f"{comparison_method_tag}.npz")

    sim_duration_s = float(os.environ.get("SIM_DURATION_S", "100"))
    show_plots = os.environ.get("SHOW_PLOTS", "0") == "1"
    save_figures = os.environ.get("SAVE_FIGURES", "1") != "0"

    n_samples = int(sim_duration_s * fs)
    blocks_per_second = max(1, fs // hop_size)

    print("\n音源: 帯域ホワイトノイズ (100-1000Hz)")
    np.random.seed(42)
    white_noise = np.random.randn(n_samples)
    source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)

    freqs_full = np.fft.fftfreq(l_fft, 1 / fs)
    control_low_freq = 100
    control_high_freq = 1000
    pos_band_indices = np.where((freqs_full >= control_low_freq) & (freqs_full <= control_high_freq))[0]

    mu_amplitude_vec, mu_phase_vec = compute_static_step_sizes(
        pos_band_indices,
        l_fft,
        mu_amplitude_low,
        mu_amplitude_high,
        phase_ratio,
    )

    print("\n厳密コヒーレンス設定")
    print(f"  解析MSC帯域: {control_low_freq} - {control_high_freq} Hz")
    print(f"  解析勾配重み: {coherence_update_weight:.3f}")
    print(f"  シミュレーション長: {sim_duration_s:.2f} 秒")

    w = fft(w_initial, n=l_fft, axis=1)
    desired_signal_b = np.zeros(n_samples)
    start_time_fdaf = time.time()
    x_buffer = np.zeros(l_fft)
    n_blocks = (n_samples - hop_size) // hop_size + 1

    error_history_a = []
    error_history_b = []
    ac_history = []
    coherence_mismatch_history = []
    coherence_grad_norm_history = []
    grad_a_norm_history = []
    grad_b_norm_history = []
    grad_complex_norm_history = []
    power_time_avg_control = np.zeros(l_fft)
    reference_signal_full = []
    output_signal_full = []
    block_execution_times = []
    second_execution_times = []
    filter_history = []
    phase_error_history = []

    h_a_model = np.copy(h_a1_true)
    h_b_model = np.copy(h_b1_true)

    print(f"\n2段階FDAF(Overlap-Save)適応処理を開始します... (ブロック数: {n_blocks})")
    if sim_duration_s < 30:
        print("注意: シミュレーションが 30秒 未満のため、非定常切替は発生しません。")
    else:
        print("注意: 30秒で環境が変化します。")

    delay_samples = 64
    welch_segment_length = max(128, hop_size // 2)
    welch_overlap = welch_segment_length // 2
    for i in range(n_blocks):
        block_start_time = time.time()
        current_time = i * hop_size / fs

        if is_non_stationary and current_time >= change_time_s:
            h_a_true, h_b_true = h_a2_true, h_b2_true
            h_a_true_direct, h_b_true_direct = h_a2_true_direct, h_b2_true_direct
        else:
            h_a_true, h_b_true = h_a1_true, h_b1_true
            h_a_true_direct, h_b_true_direct = h_a1_true_direct, h_b1_true_direct

        start = i * hop_size
        x_buffer[:hop_size] = x_buffer[hop_size:]
        x_buffer[hop_size:] = source_signal[start : start + hop_size]
        x_freq = fft(x_buffer, n=l_fft)

        u = w * x_freq

        p_a_time_block = ifft(np.sum(h_a_true * u[np.newaxis, :, :], axis=1), axis=1).real
        p_b_time_block = ifft(np.sum(h_b_true * u[np.newaxis, :, :], axis=1), axis=1).real

        p_a_observed = fft(p_a_time_block, axis=1)
        p_b_observed = fft(p_b_time_block, axis=1)

        p_model_a_freq = np.sum(h_a_model * u[np.newaxis, :, :], axis=1)
        p_model_b_freq = np.sum(h_b_model * u[np.newaxis, :, :], axis=1)

        e_ident_a = p_a_observed - p_model_a_freq
        e_ident_b = p_b_observed - p_model_b_freq

        norm_power_plant = np.sum(np.abs(u) ** 2, axis=0)
        grad_h_a = np.conj(u)[np.newaxis, :, :] * e_ident_a[:, np.newaxis, :]
        grad_h_b = np.conj(u)[np.newaxis, :, :] * e_ident_b[:, np.newaxis, :]
        h_a_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_h_a
        h_b_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_h_b

        delay_phase = np.exp(-1j * 2 * np.pi * freqs_full * delay_samples)
        d_a_primary_control_freq = h_a_true_direct[:, fixed_index, :] * x_freq * delay_phase
        d_a_primary_control_time = ifft(d_a_primary_control_freq, axis=1).real

        modeling_delay = delay_samples
        if modeling_delay > 0:
            n_cols = d_a_primary_control_time.shape[1]
            if modeling_delay < n_cols:
                tmp = np.zeros_like(d_a_primary_control_time)
                tmp[:, modeling_delay:] = d_a_primary_control_time[:, : n_cols - modeling_delay]
                d_a_primary_control_time = tmp
            else:
                d_a_primary_control_time = np.zeros_like(d_a_primary_control_time)

        d_a_primary_control_valid = d_a_primary_control_time[:, hop_size:]
        d_b_block_os = desired_signal_b[start : start + hop_size]
        p_a_valid_time = p_a_time_block[:, hop_size:]
        p_b_valid_time = p_b_time_block[:, hop_size:]

        e_a_block = d_a_primary_control_valid - p_a_valid_time
        e_b_block = d_b_block_os - p_b_valid_time

        e_a_control = fft(np.hstack([np.zeros((m_b, hop_size)), e_a_block]), n=l_fft)
        e_b_control = fft(np.hstack([np.zeros((m_d, hop_size)), e_b_block]), n=l_fft)

        bright_reference = np.maximum(np.mean(np.abs(d_a_primary_control_valid)), epsilon)
        bright_diff_ratio = np.mean(np.abs(e_a_block)) / bright_reference
        dark_diff_ratio = np.mean(np.abs(p_b_valid_time)) / bright_reference

        bright_reference_power = np.maximum(np.mean(np.abs(d_a_primary_control_valid) ** 2), epsilon)
        bright_power_error_ratio = np.mean(np.abs(e_a_block) ** 2) / bright_reference_power
        dark_power_error_ratio = np.mean(np.abs(p_b_valid_time) ** 2) / bright_reference_power

        coherence_mismatch, msc, grad_coherence_w = welch_coherence_mismatch_and_gradient(
            d_a_primary_control_valid,
            p_a_valid_time,
            source_signal[start : start + hop_size],
            h_a_true,
            pos_band_indices,
            welch_segment_length,
            welch_overlap,
            l_fft,
            epsilon=epsilon,
        )

        bright_combined_error = bright_power_error_ratio + coherence_mismatch
        dark_combined_error = dark_power_error_ratio

        x_filtered_a_per_mic = h_a_model * x_freq
        x_filtered_b_per_mic = h_b_model * x_freq

        grad_a_per_mic = np.conj(x_filtered_a_per_mic) * e_a_control[:, np.newaxis, :]
        grad_b_per_mic = np.conj(x_filtered_b_per_mic) * e_b_control[:, np.newaxis, :]
        grad_a = np.sum(grad_a_per_mic, axis=0)
        grad_b = np.sum(grad_b_per_mic, axis=0)

        grad_complex_raw = -1 * grad_a + alpha * grad_b + coherence_update_weight * grad_coherence_w
        grad_complex_raw_norm = np.linalg.norm(grad_complex_raw)
        grad_complex_data = grad_complex_raw / max(grad_complex_raw_norm, gradient_norm_epsilon)

        try:
            grad_a_norm = np.linalg.norm(grad_a)
            grad_b_norm = np.linalg.norm(grad_b)
            grad_complex_norm = np.linalg.norm(grad_complex_data)
            coherence_grad_norm = np.linalg.norm(grad_coherence_w)
        except Exception:
            grad_a_norm = np.nan
            grad_b_norm = np.nan
            grad_complex_norm = np.nan
            coherence_grad_norm = np.nan

        grad_a_norm_history.append(grad_a_norm)
        grad_b_norm_history.append(grad_b_norm)
        grad_complex_norm_history.append(grad_complex_norm)
        coherence_grad_norm_history.append(coherence_grad_norm)

        inst_power_a = np.sum(np.abs(x_filtered_a_per_mic) ** 2, axis=(0, 1))
        inst_power_b = np.sum(np.abs(x_filtered_b_per_mic) ** 2, axis=(0, 1))
        current_power = inst_power_a + alpha * inst_power_b
        power_time_avg_control = forgetting_factor * power_time_avg_control + (1 - forgetting_factor) * current_power

        w_amplitude = np.abs(w) + epsilon
        w_phase = np.angle(w)
        w_normalized = w / (w_amplitude + epsilon)
        gradient_amplitude_data = np.real(grad_complex_data * np.conj(w_normalized))
        gradient_phase = np.imag(grad_complex_data * np.conj(w_normalized))

        mu_amplitude_normalized = mu_amplitude_vec / (delta_norm + power_time_avg_control)
        mu_phase_normalized = mu_phase_vec / (delta_norm + power_time_avg_control)

        w_amplitude_new = w_amplitude + mu_amplitude_normalized * gradient_amplitude_data
        w_phase_new = w_phase + mu_phase_normalized * gradient_phase

        if tikhonov_enabled:
            w_amplitude_new = w_amplitude_new * (1.0 - leak_rate)

        w_amplitude_new = np.maximum(w_amplitude_new, epsilon)
        max_gain = 2.0
        w_amplitude_new = np.minimum(w_amplitude_new, max_gain)
        w = w_amplitude_new * np.exp(1j * w_phase_new)
        w[fixed_index, :] = fixed_gain

        w_time_current = ifft(w, n=l_fft, axis=1).real[:, :l]
        filter_history.append(w_time_current.copy())

        power_a = np.mean(p_a_valid_time**2)
        power_b = np.mean(p_b_valid_time**2)
        ac_block = 10 * np.log10(power_a / (power_b + epsilon) + epsilon)
        ac_history.append(ac_block)
        error_history_a.append(np.mean(e_a_block**2))
        error_history_b.append(np.mean(e_b_block**2))
        coherence_mismatch_history.append(coherence_mismatch)

        d_a_primary_time = ifft(h_a_true_direct[:, fixed_index, :] * x_freq * delay_phase, axis=1).real
        if modeling_delay > 0:
            n_cols_ref = d_a_primary_time.shape[1]
            if modeling_delay < n_cols_ref:
                tmp_ref = np.zeros_like(d_a_primary_time)
                tmp_ref[:, modeling_delay:] = d_a_primary_time[:, : n_cols_ref - modeling_delay]
                d_a_primary_time = tmp_ref
            else:
                d_a_primary_time = np.zeros_like(d_a_primary_time)
        d_a_primary_valid = d_a_primary_time[:, hop_size:]

        bright_desired_mean = np.mean(d_a_primary_valid, axis=0)
        bright_observed_mean = np.mean(p_a_valid_time, axis=0)
        reference_signal_full.append(bright_desired_mean.copy())
        output_signal_full.append(bright_observed_mean.copy())

        p_a_control_spec = np.sum(h_a_true * u[np.newaxis, :, :], axis=1)
        phase_diff_a_freq = np.angle(d_a_primary_control_freq * np.conj(p_a_control_spec))
        if len(pos_band_indices) > 0:
            phase_error_rad = np.mean(np.abs(phase_diff_a_freq[:, pos_band_indices]))
            phase_error_deg = np.degrees(phase_error_rad)
        else:
            phase_error_deg = 0.0
        phase_error_history.append(phase_error_deg)

        block_execution_times.append(time.time() - block_start_time)

        if i > 0 and (i + 1) % blocks_per_second == 0:
            avg_ac_last_second = np.mean(ac_history[-blocks_per_second:])
            avg_error_a_db = 10 * np.log10(np.mean(error_history_a[-blocks_per_second:]) + epsilon)
            avg_error_b_db = 10 * np.log10(np.mean(error_history_b[-blocks_per_second:]) + epsilon)
            second_exec_time = np.sum(block_execution_times[-blocks_per_second:])
            second_execution_times.append(second_exec_time)
            avg_coh = np.mean(coherence_mismatch_history[-blocks_per_second:])
            print(
                f"経過時間 {current_time+1:.0f}秒, AC: {avg_ac_last_second:.2f} dB, "
                f"誤差(BZ){avg_error_a_db:.2f} dB, (DZ){avg_error_b_db:.2f} dB, "
                f"coherence mismatch: {avg_coh:.4f}, 処理時間: {second_exec_time*1000:.2f} ms"
            )

    total_fdaf_time = time.time() - start_time_fdaf
    print(f"FDAF適応完了。 (所要時間: {total_fdaf_time:.2f}秒)")

    if len(block_execution_times) > 0:
        avg_block_time = np.mean(block_execution_times) * 1000
        max_block_time = np.max(block_execution_times) * 1000
        min_block_time = np.min(block_execution_times) * 1000
        print("\n--- 実行時間統計 ---")
        print(f"ブロック処理時間: 平均 {avg_block_time:.4f} ms, 最大 {max_block_time:.4f} ms, 最小 {min_block_time:.4f} ms")
        print(f"1ブロック = {hop_size}サンプル = {hop_size/fs*1000:.2f} ms")

    if len(second_execution_times) > 0:
        avg_second_time = np.mean(second_execution_times) * 1000
        max_second_time = np.max(second_execution_times) * 1000
        min_second_time = np.min(second_execution_times) * 1000
        print(f"\n1秒サンプル処理時間: 平均 {avg_second_time:.2f} ms, 最大 {max_second_time:.2f} ms, 最小 {min_second_time:.2f} ms")

    w_final_all = ifft(w, n=l_fft, axis=1).real
    w_final = w_final_all[:, :l]

    reference_full = np.concatenate(reference_signal_full) if len(reference_signal_full) > 0 else np.array([])
    output_full = np.concatenate(output_signal_full) if len(output_signal_full) > 0 else np.array([])

    window_length = int(1.0 * fs)
    hop_length = int(0.5 * fs)
    sdr_history = []
    pesq_history = []
    time_centers = []

    if len(reference_full) >= window_length:
        n_windows = (len(reference_full) - window_length) // hop_length + 1
        print(f"\n--- 3.5. SDRとPESQの時間推移を計算 --- (ウィンドウ数: {n_windows})")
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
                from scipy.signal import resample

                ref_8k = resample(ref_window_filtered, len(ref_window_filtered) * 2)
                out_8k = resample(out_window_filtered, len(out_window_filtered) * 2)
                pesq_history.append(pesq(8000, ref_8k, out_8k, "nb"))
            except Exception:
                pesq_history.append(np.nan)

        print("SDR/PESQ計算完了。")

    time_axis_ac = np.arange(len(ac_history)) * hop_size / fs
    time_axis_coh = np.arange(len(coherence_mismatch_history)) * hop_size / fs

    np.savez(
        comparison_result_path,
        ac_history=np.array(ac_history),
        ac_time=time_axis_ac,
        coherence_mismatch=np.array(coherence_mismatch_history),
        coherence_time=time_axis_coh,
        coherence_grad_norm=np.array(coherence_grad_norm_history),
        sdr_history=np.array(sdr_history),
        pesq_history=np.array(pesq_history),
        sdr_time=np.array(time_centers),
        method_label="厳密コヒーレンス",
        script_name=comparison_method_tag,
        change_time_s=change_time_s,
        is_non_stationary=is_non_stationary,
    )
    print(f"比較用履歴を保存しました: {comparison_result_path}")

    if save_figures and len(ac_history) > 0:
        fig1, ax1 = plt.subplots(figsize=(9, 4))
        ax1.plot(time_axis_ac, ac_history, label="AC", color="purple", linewidth=2)
        if sim_duration_s >= change_time_s:
            ax1.axvline(x=change_time_s, color="r", linestyle="--", label="プラント変化")
        ax1.set_xlabel("時間 [s]")
        ax1.set_ylabel("音響コントラスト [dB]")
        ax1.set_title("学習中の音響コントラスト(AC)の推移 - 厳密コヒーレンス")
        ax1.grid(True)
        ax1.legend()
        ac_fig_path = os.path.join(comparison_logs_dir, f"{comparison_method_tag}_ac_timeseries.png")
        fig1.tight_layout()
        fig1.savefig(ac_fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig1)

        fig2, ax2 = plt.subplots(figsize=(9, 4))
        ax2.plot(
            time_axis_coh,
            coherence_mismatch_history,
            label="coherence mismatch = 1 - MSC",
            color="tab:blue",
            linewidth=1.8,
        )
        if sim_duration_s >= change_time_s:
            ax2.axvline(x=change_time_s, color="r", linestyle="--", label="プラント変化")
        ax2.set_xlabel("時間 [s]")
        ax2.set_ylabel("coherence mismatch")
        ax2.set_title("ブライトゾーンの厳密な coherence mismatch の時間推移")
        ax2.grid(True)
        ax2.legend()
        coh_fig_path = os.path.join(comparison_logs_dir, f"{comparison_method_tag}_coherence_timeseries.png")
        fig2.tight_layout()
        fig2.savefig(coh_fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig2)

        fig3, ax3 = plt.subplots(figsize=(9, 4))
        ax3.plot(time_axis_coh, coherence_grad_norm_history, label="||grad_coh||", color="tab:green", linewidth=1.6)
        if sim_duration_s >= change_time_s:
            ax3.axvline(x=change_time_s, color="r", linestyle="--", label="プラント変化")
        ax3.set_xlabel("時間 [s]")
        ax3.set_ylabel("勾配ノルム")
        ax3.set_title("厳密 coherence 勾配ノルムの時間推移")
        ax3.grid(True)
        ax3.legend()
        grad_fig_path = os.path.join(comparison_logs_dir, f"{comparison_method_tag}_coherence_grad_norm.png")
        fig3.tight_layout()
        fig3.savefig(grad_fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig3)

        fig4, ax4 = plt.subplots(figsize=(9, 4))
        for j in range(n_speakers):
            ax4.plot(
                w_final[j, :],
                label=f"SPK {j + 1}" if j != fixed_index else f"SPK {j + 1} (fixed)",
                linestyle="--" if j == fixed_index else "-",
            )
        ax4.set_title("学習後の適応フィルタ係数 (時間領域) - 厳密コヒーレンス")
        ax4.set_xlabel("タップ数")
        ax4.set_ylabel("係数値")
        ax4.grid(True)
        ax4.legend(ncol=2, fontsize=8)
        filt_fig_path = os.path.join(comparison_logs_dir, f"{comparison_method_tag}_filter_coefficients.png")
        fig4.tight_layout()
        fig4.savefig(filt_fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig4)

        print(f"保存: {ac_fig_path}")
        print(f"保存: {coh_fig_path}")
        print(f"保存: {grad_fig_path}")
        print(f"保存: {filt_fig_path}")

    print("\n" + "=" * 80)
    print("厳密コヒーレンス版シミュレーション完了")
    print("=" * 80)

    if show_plots:
        plt.show()


if __name__ == "__main__":
    main()