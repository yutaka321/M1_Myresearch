import numpy as np
import matplotlib.pyplot as plt
import pyroomacoustics as pra
from scipy.fft import fft, ifft
from scipy.signal import butter, lfilter, resample
from pesq import pesq
import mir_eval
import japanize_matplotlib

# 基本設定
fs = 4000
c = 343.0
room_dim = [10, 8, 4]
n_speakers = 10

L = 128
L_fft = 2 * L
hop_size = L

is_non_stationary = True
change_time_s = 30.0
T = 100
n_samples = int(T * fs)

# 掃引する mic_separation 値
mic_separation_values = [0.2, 0.5, 0.8, 1.1, 1.4]
# Position 2 のシフトは固定（B4 提案法 と同じ値）
pos2_shift = 0.28

# 提案法パラメータ（既存コードに準拠）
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

# ユーティリティ

def butter_bandpass_filter(data, lowcut, highcut, fs_hz, order=6):
    nyq = 0.5 * fs_hz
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
            scale_factor_base * (1.0 - ac_transition_factor)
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


# 単一条件シミュレーション（mic_separation を引数に取る）
def run_single_experiment(mic_separation, pos2_shift, source_signal):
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

    # RIR
    room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
    for pos in speaker_positions:
        room.add_source(pos)
    room.add_microphone_array(mic_locations)
    room.compute_rir()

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

    # 初期化
    w_initial = np.zeros((n_speakers, L))
    w_initial[:, 0] = 1.0
    W = fft(w_initial, n=L_fft, axis=1)

    x_buffer = np.zeros(L_fft)
    n_blocks = (n_samples - hop_size) // hop_size + 1

    freqs_full = np.fft.fftfreq(L_fft, 1 / fs)
    pos_band_indices = np.where((freqs_full >= control_low_freq) & (freqs_full <= control_high_freq))[0]
    neg_band_indices = np.where((freqs_full <= -control_low_freq) & (freqs_full >= -control_high_freq))[0]

    current_phase_ratio = phase_ratio_initial
    base_mu_amplitude_vec, _ = compute_static_step_sizes(pos_band_indices, neg_band_indices, current_phase_ratio)
    mu_amplitude_vec, mu_phase_vec = compute_static_step_sizes(pos_band_indices, neg_band_indices, current_phase_ratio)

    adaptive_update_seconds = 0.1
    adaptive_update_blocks = max(1, int(adaptive_update_seconds * fs / hop_size))

    power_time_avg_control = np.zeros(L_fft)
    H_A_model = np.copy(H_A1_true)
    H_B_model = np.copy(H_B1_true)

    ac_history = []
    target_diff_bright_history = []
    target_diff_dark_history = []
    reference_signal_full = []
    output_signal_full = []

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
                        phase_ratio_initial * (1.0 - transition_factor)
                        + phase_ratio_converged * transition_factor
                    )
                else:
                    target_phase_ratio = phase_ratio_initial

                current_phase_ratio = (
                    phase_ratio_smoothing * current_phase_ratio
                    + (1.0 - phase_ratio_smoothing) * target_phase_ratio
                )

                base_mu_amplitude_vec, _ = compute_static_step_sizes(pos_band_indices, neg_band_indices, current_phase_ratio)
                mu_amplitude_vec, mu_phase_vec = compute_target_diff_step_sizes(
                    recent_diff_bright,
                    recent_diff_dark,
                    base_mu_amplitude_vec,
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

        # プラント同定
        p_model_A_freq = np.sum(H_A_model * U[np.newaxis, :, :], axis=1)
        p_model_B_freq = np.sum(H_B_model * U[np.newaxis, :, :], axis=1)

        E_ident_A = P_A_observed - p_model_A_freq
        E_ident_B = P_B_observed - p_model_B_freq

        norm_power_plant = np.sum(np.abs(U) ** 2, axis=0)
        grad_H_A = np.conj(U)[np.newaxis, :, :] * E_ident_A[:, np.newaxis, :]
        grad_H_B = np.conj(U)[np.newaxis, :, :] * E_ident_B[:, np.newaxis, :]

        H_A_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_A
        H_B_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_B

        # 音場制御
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
            forgetting_factor * power_time_avg_control + (1.0 - forgetting_factor) * current_power
        )

        # 極座標更新
        W_amplitude = np.abs(W) + epsilon
        W_phase = np.angle(W)

        gradient_complex = -1.0 * grad_A + alpha * grad_B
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

        d_A_primary_freq = H_A_true[:, fixed_index, :] * X
        d_A_primary_time = ifft(d_A_primary_freq, axis=1).real
        d_A_primary_valid = d_A_primary_time[:, hop_size:]

        reference_signal_full.append(d_A_primary_valid[0, :].copy())
        output_signal_full.append(p_A_valid_time[0, :].copy())

    # SDR/PESQ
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

    time_axis_ac = np.arange(len(ac_history)) * hop_size / fs

    return {
        "mic_separation": mic_separation,
        "time_ac": time_axis_ac,
        "ac_history": np.array(ac_history),
        "time_sdr_pesq": np.array(time_centers),
        "sdr_history": np.array(sdr_history),
        "pesq_history": np.array(pesq_history),
    }


# メイン
def main():
    np.random.seed(42)
    white_noise = np.random.randn(n_samples)
    source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)

    all_results = []

    for mic_sep in mic_separation_values:
        print("=" * 60)
        print(f"実験開始: mic_separation = {mic_sep}")
        res = run_single_experiment(mic_sep, pos2_shift, source_signal)
        all_results.append(res)

        ac_last_5s_samples = int(5 * fs / hop_size)
        if len(res["ac_history"]) >= ac_last_5s_samples:
            ac_last_5s = np.nanmean(res["ac_history"][-ac_last_5s_samples:])
        else:
            ac_last_5s = np.nanmean(res["ac_history"])

        sdr_last_5s_samples = int(5 / 0.5)
        if len(res["sdr_history"]) >= sdr_last_5s_samples:
            sdr_last_5s = np.nanmean(res["sdr_history"][-sdr_last_5s_samples:])
            pesq_last_5s = np.nanmean(res["pesq_history"][-sdr_last_5s_samples:])
        else:
            sdr_last_5s = np.nanmean(res["sdr_history"])
            pesq_last_5s = np.nanmean(res["pesq_history"])

        print(f"完了: mic_separation={mic_sep}, AC(最後5秒)={ac_last_5s:.2f} dB, SDR={sdr_last_5s:.2f}, PESQ={pesq_last_5s:.3f}")

    # AC 重ね描き
    plt.figure(figsize=(11, 5))
    for res in all_results:
        plt.plot(res["time_ac"], res["ac_history"], linewidth=1.6, label=f"sep={res['mic_separation']}")

    if is_non_stationary:
        plt.axvline(x=change_time_s, color="black", linestyle="--", linewidth=1.2, label="環境変化")

    plt.title("ACの時間推移比較 (mic_separation sweep)")
    plt.xlabel("時間 [s]")
    plt.ylabel("AC [dB]")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()

    # SDR/PESQ の重ね描き
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    for res in all_results:
        ax1.plot(res["time_sdr_pesq"], res["sdr_history"], linewidth=1.6, label=f"sep={res['mic_separation']}")
        ax2.plot(res["time_sdr_pesq"], res["pesq_history"], linewidth=1.6, label=f"sep={res['mic_separation']}")

    if is_non_stationary:
        ax1.axvline(x=change_time_s, color="black", linestyle="--", linewidth=1.2)
        ax2.axvline(x=change_time_s, color="black", linestyle="--", linewidth=1.2)

    ax1.set_title("SDRの時間推移比較 (mic_separation sweep)")
    ax1.set_ylabel("SDR [dB]")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    ax2.set_title("PESQの時間推移比較 (mic_separation sweep)")
    ax2.set_xlabel("時間 [s]")
    ax2.set_ylabel("PESQ")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
import numpy as np
import matplotlib.pyplot as plt
import pyroomacoustics as pra
from scipy.fft import fft, ifft
from scipy.signal import butter, lfilter, resample
from pesq import pesq
import mir_eval
import japanize_matplotlib


# ==============================
# 基本設定
# ==============================
fs = 4000
c = 343.0
room_dim = [10, 8, 4]
n_speakers = 10

L = 128
L_fft = 2 * L
hop_size = L

is_non_stationary = True
change_time_s = 30.0
T = 100
n_samples = int(T * fs)

# 実験する mic_separation 値
mic_separation_values = [0.2, 0.5, 0.8, 1.1, 1.4]

# 提案法パラメータ（B4提案法に合わせる）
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


# ==============================
# ユーティリティ
# ==============================
def butter_bandpass_filter(data, lowcut, highcut, fs_hz, order=6):
    nyq = 0.5 * fs_hz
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
            scale_factor_base * (1.0 - ac_transition_factor)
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


# ==============================
# 単一条件シミュレーション
# ==============================
def run_single_experiment(mic_separation, source_signal, pos2_shift=0.28):
    # 幾何設定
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

    # RIR
    room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
    for pos in speaker_positions:
        room.add_source(pos)
    room.add_microphone_array(mic_locations)
    room.compute_rir()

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

    # 初期化
    w_initial = np.zeros((n_speakers, L))
    w_initial[:, 0] = 1.0
    W = fft(w_initial, n=L_fft, axis=1)

    x_buffer = np.zeros(L_fft)
    n_blocks = (n_samples - hop_size) // hop_size + 1

    freqs_full = np.fft.fftfreq(L_fft, 1 / fs)
    pos_band_indices = np.where((freqs_full >= control_low_freq) & (freqs_full <= control_high_freq))[0]
    neg_band_indices = np.where((freqs_full <= -control_low_freq) & (freqs_full >= -control_high_freq))[0]

    current_phase_ratio = phase_ratio_initial
    base_mu_amplitude_vec, _ = compute_static_step_sizes(pos_band_indices, neg_band_indices, current_phase_ratio)
    mu_amplitude_vec, mu_phase_vec = compute_static_step_sizes(pos_band_indices, neg_band_indices, current_phase_ratio)

    adaptive_update_seconds = 0.1
    adaptive_update_blocks = max(1, int(adaptive_update_seconds * fs / hop_size))

    power_time_avg_control = np.zeros(L_fft)
    H_A_model = np.copy(H_A1_true)
    H_B_model = np.copy(H_B1_true)

    ac_history = []
    target_diff_bright_history = []
    target_diff_dark_history = []
    reference_signal_full = []
    output_signal_full = []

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
                        phase_ratio_initial * (1.0 - transition_factor)
                        + phase_ratio_converged * transition_factor
                    )
                else:
                    target_phase_ratio = phase_ratio_initial

                current_phase_ratio = (
                    phase_ratio_smoothing * current_phase_ratio
                    + (1.0 - phase_ratio_smoothing) * target_phase_ratio
                )

                base_mu_amplitude_vec, _ = compute_static_step_sizes(pos_band_indices, neg_band_indices, current_phase_ratio)
                mu_amplitude_vec, mu_phase_vec = compute_target_diff_step_sizes(
                    recent_diff_bright,
                    recent_diff_dark,
                    base_mu_amplitude_vec,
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

        # プラント同定
        p_model_A_freq = np.sum(H_A_model * U[np.newaxis, :, :], axis=1)
        p_model_B_freq = np.sum(H_B_model * U[np.newaxis, :, :], axis=1)

        E_ident_A = P_A_observed - p_model_A_freq
        E_ident_B = P_B_observed - p_model_B_freq

        norm_power_plant = np.sum(np.abs(U) ** 2, axis=0)
        grad_H_A = np.conj(U)[np.newaxis, :, :] * E_ident_A[:, np.newaxis, :]
        grad_H_B = np.conj(U)[np.newaxis, :, :] * E_ident_B[:, np.newaxis, :]

        H_A_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_A
        H_B_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_B

        # 音場制御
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
            forgetting_factor * power_time_avg_control + (1.0 - forgetting_factor) * current_power
        )

        # 極座標更新
        W_amplitude = np.abs(W) + epsilon
        W_phase = np.angle(W)

        gradient_complex = -1.0 * grad_A + alpha * grad_B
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

        d_A_primary_freq = H_A_true[:, fixed_index, :] * X
        d_A_primary_time = ifft(d_A_primary_freq, axis=1).real
        d_A_primary_valid = d_A_primary_time[:, hop_size:]

        reference_signal_full.append(d_A_primary_valid[0, :].copy())
        output_signal_full.append(p_A_valid_time[0, :].copy())

    # SDR/PESQ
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

    time_axis_ac = np.arange(len(ac_history)) * hop_size / fs

    return {
        "mic_separation": mic_separation,
        "time_ac": time_axis_ac,
        "ac_history": np.array(ac_history),
        "time_sdr_pesq": np.array(time_centers),
        "sdr_history": np.array(sdr_history),
        "pesq_history": np.array(pesq_history),
    }


# ==============================
# メイン実行
# ==============================
def main():
    np.random.seed(42)
    white_noise = np.random.randn(n_samples)
    source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)

    all_results = []

    for mic_sep in mic_separation_values:
        print("=" * 70)
        print(f"実験開始: mic_separation = {mic_sep}")
        result = run_single_experiment(mic_sep, source_signal)
        all_results.append(result)

        ac_last_5s_samples = int(5 * fs / hop_size)
        if len(result["ac_history"]) >= ac_last_5s_samples:
            ac_last_5s = np.nanmean(result["ac_history"][-ac_last_5s_samples:])
        else:
            ac_last_5s = np.nanmean(result["ac_history"])

        sdr_last_5s_samples = int(5 / 0.5)
        if len(result["sdr_history"]) >= sdr_last_5s_samples:
            sdr_last_5s = np.nanmean(result["sdr_history"][-sdr_last_5s_samples:])
            pesq_last_5s = np.nanmean(result["pesq_history"][-sdr_last_5s_samples:])
        else:
            sdr_last_5s = np.nanmean(result["sdr_history"])
            pesq_last_5s = np.nanmean(result["pesq_history"])

        print(f"完了: mic_separation={mic_sep}, AC(最後5秒)={ac_last_5s:.2f} dB, SDR={sdr_last_5s:.2f}, PESQ={pesq_last_5s:.3f}")

    # ACの重ね描き
    plt.figure(figsize=(11, 5))
    for res in all_results:
        plt.plot(res["time_ac"], res["ac_history"], linewidth=1.6, label=f"sep={res['mic_separation']}")

    if is_non_stationary:
        plt.axvline(x=change_time_s, color="black", linestyle="--", linewidth=1.2, label="環境変化")

    plt.title("ACの時間推移比較 (mic_separation sweep)")
    plt.xlabel("時間 [s]")
    plt.ylabel("AC [dB]")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()

    # SDR/PESQの重ね描き
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    for res in all_results:
        ax1.plot(
            res["time_sdr_pesq"],
            res["sdr_history"],
            linewidth=1.6,
            label=f"sep={res['mic_separation']}",
        )
        ax2.plot(
            res["time_sdr_pesq"],
            res["pesq_history"],
            linewidth=1.6,
            label=f"sep={res['mic_separation']}",
        )

    if is_non_stationary:
        ax1.axvline(x=change_time_s, color="black", linestyle="--", linewidth=1.2)
        ax2.axvline(x=change_time_s, color="black", linestyle="--", linewidth=1.2)

    ax1.set_title("SDRの時間推移比較 (mic_separation sweep)")
    ax1.set_ylabel("SDR [dB]")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    ax2.set_title("PESQの時間推移比較 (mic_separation sweep)")
    ax2.set_xlabel("時間 [s]")
    ax2.set_ylabel("PESQ")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
