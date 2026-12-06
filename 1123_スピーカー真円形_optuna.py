"""Optuna optimization for the circular-speaker acoustic-control simulation."""

import argparse
import json
from pathlib import Path
from typing import Any

import mir_eval
import numpy as np
import optuna
import pyroomacoustics as pra
from pesq import pesq
from scipy.fft import fft, ifft
from scipy.signal import butter, lfilter, resample


def butter_bandpass_filter(
    data: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: int,
    order: int = 6,
) -> np.ndarray:
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return lfilter(b, a, data)


def prepare_shared_environment() -> dict[str, Any]:
    """Build the circular-speaker layout and precompute its four-zone RIRs."""
    room_dim = [10, 8, 4]
    fs = 4000
    n_speakers = 10
    M_B = 8
    M_D = 8
    L = 128
    L_fft = 2 * L

    room_center = np.array([room_dim[0] / 2, room_dim[1] / 2, room_dim[2] / 2])
    speaker_radius = 2.0
    speaker_angles = np.linspace(0.0, 2.0 * np.pi, n_speakers, endpoint=False)
    speaker_positions = np.array(
        [
            room_center[0] + speaker_radius * np.cos(speaker_angles),
            room_center[1] + speaker_radius * np.sin(speaker_angles),
            np.full(n_speakers, room_center[2]),
        ]
    ).T

    arc_center = np.array([room_dim[0] / 2, 2.5, room_dim[2] / 2])
    mic_separation = 0.8
    mic_radius = 0.2
    mic_angles_B = np.linspace(0.0, 2.0 * np.pi, M_B, endpoint=False)
    mic_angles_D = np.linspace(0.0, 2.0 * np.pi, M_D, endpoint=False)
    zone_center_y = arc_center[1] + 2.0
    bright_zone_center_1 = np.array(
        [arc_center[0] - mic_separation / 2, zone_center_y, arc_center[2]]
    )
    dark_zone_center_1 = np.array(
        [arc_center[0] + mic_separation / 2, zone_center_y, arc_center[2]]
    )

    def circle_points(center: np.ndarray, angles: np.ndarray) -> np.ndarray:
        return np.array(
            [
                center[0] + mic_radius * np.cos(angles),
                center[1] + mic_radius * np.sin(angles),
                np.full(angles.size, center[2]),
            ]
        ).T

    points_A1 = circle_points(bright_zone_center_1, mic_angles_B)
    points_B1 = circle_points(dark_zone_center_1, mic_angles_D)
    pos2_shift = 0.28
    bright_zone_center_2 = bright_zone_center_1 + np.array([0, pos2_shift, 0])
    dark_zone_center_2 = dark_zone_center_1 + np.array([0, pos2_shift, 0])
    points_A2 = circle_points(bright_zone_center_2, mic_angles_B)
    points_B2 = circle_points(dark_zone_center_2, mic_angles_D)
    mic_locations = np.vstack((points_A1, points_B1, points_A2, points_B2)).T

    room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
    for position in speaker_positions:
        room.add_source(position)
    room.add_microphone_array(mic_locations)
    room.compute_rir()

    max_rir_len = max(
        len(rir)
        for mic_rirs in room.rir
        for rir in mic_rirs
    )
    max_len = min(max_rir_len, L)

    def get_transfer_function(rir_part: Any, microphone_count: int) -> np.ndarray:
        rir_array = np.zeros((microphone_count, n_speakers, max_len))
        for mic_idx in range(microphone_count):
            for speaker_idx in range(n_speakers):
                rir = rir_part[mic_idx][speaker_idx]
                copy_len = min(len(rir), max_len)
                rir_array[mic_idx, speaker_idx, :copy_len] = rir[:copy_len]
        return fft(rir_array, n=L_fft, axis=2)

    return {
        "H_A1": get_transfer_function(room.rir[:M_B], M_B),
        "H_B1": get_transfer_function(room.rir[M_B : M_B + M_D], M_D),
        "H_A2": get_transfer_function(
            room.rir[M_B + M_D : M_B + M_D + M_B], M_B
        ),
        "H_B2": get_transfer_function(room.rir[M_B + M_D + M_B :], M_D),
        "fs": fs,
        "n_speakers": n_speakers,
        "M_B": M_B,
        "M_D": M_D,
        "L": L,
        "L_fft": L_fft,
    }


ENV: dict[str, Any] | None = None


def get_env() -> dict[str, Any]:
    global ENV
    if ENV is None:
        print("RIR計算中...")
        ENV = prepare_shared_environment()
        print("RIR計算完了")
    return ENV


def run_simulation(params: dict[str, float]) -> dict[str, float]:
    env = get_env()
    fs = env["fs"]
    L = env["L"]
    L_fft = env["L_fft"]
    n_speakers = env["n_speakers"]
    M_B = env["M_B"]
    M_D = env["M_D"]

    T = 100
    change_time_s = 30.0
    hop_size = L
    n_samples = T * fs
    n_blocks = (n_samples - hop_size) // hop_size + 1
    change_block = int(change_time_s * fs / hop_size)
    adaptive_update_blocks = max(1, int(0.1 * fs / hop_size))
    delta_norm = 1e-5
    epsilon = 1e-12
    ref_idx = n_speakers // 2

    np.random.seed(42)
    source_signal = butter_bandpass_filter(
        np.random.randn(n_samples), 100.0, 1000.0, fs
    )
    freqs_full = np.fft.fftfreq(L_fft, 1 / fs)
    pos_band_indices = np.where((freqs_full >= 100) & (freqs_full <= 1000))[0]
    neg_band_indices = np.where((freqs_full <= -100) & (freqs_full >= -1000))[0]

    def compute_static_step_sizes(
        phase_ratio: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        mu_amp_vec = np.zeros(L_fft)
        mu_phase_vec = np.zeros(L_fft)
        if pos_band_indices.size > 0:
            amp_band = np.linspace(
                params["mu_amplitude_low"],
                params["mu_amplitude_high"],
                pos_band_indices.size,
            )
            phase_band = amp_band * phase_ratio
            mu_amp_vec[pos_band_indices] = amp_band
            mu_amp_vec[neg_band_indices] = amp_band[::-1]
            mu_phase_vec[pos_band_indices] = phase_band
            mu_phase_vec[neg_band_indices] = phase_band[::-1]
        else:
            mu_amp_vec.fill(params["mu_amplitude_high"])
            mu_phase_vec.fill(params["mu_amplitude_high"] * phase_ratio)
        return mu_amp_vec, mu_phase_vec

    def compute_target_diff_step_sizes(
        diff_ratio_bright: float,
        diff_ratio_dark: float,
        base_mu_amp: np.ndarray,
        base_mu_phase: np.ndarray,
        current_ac: float | None,
        current_phase_ratio: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        alignment_metric = (
            diff_ratio_bright + params["alpha"] * diff_ratio_dark
        ) / (1.0 + params["alpha"])
        deviation = alignment_metric - params["target_alignment_ratio"]
        scale_factor_base = 0.3 + params["alignment_sensitivity"] * deviation

        if current_ac is not None and not np.isnan(current_ac):
            ac_normalized = (
                current_ac - params["scale_factor_ac_center"]
            ) / params["scale_factor_ac_width"]
            ac_transition = 1.0 / (1.0 + np.exp(-ac_normalized))
            scale_factor_raw = (
                scale_factor_base * (1.0 - ac_transition)
                + params["converged_scale_target"] * ac_transition
            )
        else:
            scale_factor_raw = scale_factor_base

        scale_factor = np.clip(
            scale_factor_raw,
            params["scale_factor_min"],
            params["scale_factor_max"],
        )
        mu_amp_vec = base_mu_amp * scale_factor
        mu_phase_vec = base_mu_phase * scale_factor
        amp_min = params["mu_amplitude_high"] * params["scale_factor_min"]
        amp_max = params["mu_amplitude_low"] * params["scale_factor_max"]
        mu_amp_vec = np.clip(mu_amp_vec, amp_min, amp_max)
        phase_min = amp_min * current_phase_ratio
        phase_max = amp_max * current_phase_ratio
        mu_phase_vec = np.clip(mu_phase_vec, phase_min, phase_max)
        return mu_amp_vec, mu_phase_vec

    w_initial = np.zeros((n_speakers, L))
    w_initial[:, 0] = 1.0
    W = fft(w_initial, n=L_fft, axis=1)
    H_A_model = np.copy(env["H_A1"])
    H_B_model = np.copy(env["H_B1"])
    x_buffer = np.zeros(L_fft)
    power_time_avg_control = np.zeros(L_fft)
    ac_history: list[float] = []
    dark_error_power_history: list[float] = []
    target_diff_bright_history: list[float] = []
    target_diff_dark_history: list[float] = []
    reference_mic_signal_full: list[np.ndarray] = []
    output_mic_signal_full: list[np.ndarray] = []

    current_phase_ratio = params["phase_ratio_initial"]
    mu_amplitude_vec, mu_phase_vec = compute_static_step_sizes(current_phase_ratio)

    for block_idx in range(n_blocks):
        current_time = block_idx * hop_size / fs
        if current_time >= change_time_s:
            H_A_true = env["H_A2"]
            H_B_true = env["H_B2"]
        else:
            H_A_true = env["H_A1"]
            H_B_true = env["H_B1"]

        if block_idx % adaptive_update_blocks == 0 and block_idx != 0:
            if len(target_diff_bright_history) >= adaptive_update_blocks:
                recent_diff_bright = float(
                    np.mean(target_diff_bright_history[-adaptive_update_blocks:])
                )
                recent_diff_dark = float(
                    np.mean(target_diff_dark_history[-adaptive_update_blocks:])
                )
                current_ac_value = ac_history[-1] if ac_history else None
                if current_ac_value is not None:
                    ac_normalized = (
                        current_ac_value - params["phase_ratio_ac_center"]
                    ) / params["phase_ratio_ac_width"]
                    transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))
                    target_phase_ratio = (
                        params["phase_ratio_initial"] * (1.0 - transition_factor)
                        + params["phase_ratio_converged"] * transition_factor
                    )
                else:
                    target_phase_ratio = params["phase_ratio_initial"]

                smoothing = params["phase_ratio_smoothing"]
                current_phase_ratio = (
                    smoothing * current_phase_ratio
                    + (1.0 - smoothing) * target_phase_ratio
                )
                base_mu_amplitude_vec, base_mu_phase_vec = compute_static_step_sizes(
                    current_phase_ratio
                )
                mu_amplitude_vec, mu_phase_vec = compute_target_diff_step_sizes(
                    recent_diff_bright,
                    recent_diff_dark,
                    base_mu_amplitude_vec,
                    base_mu_phase_vec,
                    current_ac_value,
                    current_phase_ratio,
                )

        start = block_idx * hop_size
        x_buffer[:hop_size] = x_buffer[hop_size:]
        x_buffer[hop_size:] = source_signal[start : start + hop_size]
        X = fft(x_buffer, n=L_fft)
        U = W * X

        p_A_time_block = ifft(
            np.sum(H_A_true * U[np.newaxis, :, :], axis=1), axis=1
        ).real
        p_B_time_block = ifft(
            np.sum(H_B_true * U[np.newaxis, :, :], axis=1), axis=1
        ).real
        P_A_observed = fft(p_A_time_block, axis=1)
        P_B_observed = fft(p_B_time_block, axis=1)

        p_model_A_freq = np.sum(H_A_model * U[np.newaxis, :, :], axis=1)
        p_model_B_freq = np.sum(H_B_model * U[np.newaxis, :, :], axis=1)
        E_ident_A = P_A_observed - p_model_A_freq
        E_ident_B = P_B_observed - p_model_B_freq
        norm_power_plant = np.sum(np.abs(U) ** 2, axis=0)
        H_A_model += (params["mu_plant"] / (delta_norm + norm_power_plant)) * (
            np.conj(U)[np.newaxis, :, :] * E_ident_A[:, np.newaxis, :]
        )
        H_B_model += (params["mu_plant"] / (delta_norm + norm_power_plant)) * (
            np.conj(U)[np.newaxis, :, :] * E_ident_B[:, np.newaxis, :]
        )

        p_A_valid_time = p_A_time_block[:, hop_size:]
        p_B_valid_time = p_B_time_block[:, hop_size:]
        d_A_primary_freq = H_A_true[:, ref_idx, :] * X[np.newaxis, :]
        d_A_primary_time_block = ifft(d_A_primary_freq, axis=1).real
        d_A_primary_control_valid = d_A_primary_time_block[:, hop_size:]
        e_A_block = d_A_primary_control_valid - p_A_valid_time
        e_B_block = -p_B_valid_time
        E_A_control = fft(
            np.hstack([np.zeros((M_B, hop_size)), e_A_block]), n=L_fft
        )
        E_B_control = fft(
            np.hstack([np.zeros((M_D, hop_size)), e_B_block]), n=L_fft
        )

        bright_power = np.sum(p_A_valid_time**2)
        dark_power = np.sum(p_B_valid_time**2)
        bright_reference = max(float(np.sum(d_A_primary_control_valid**2)), epsilon)
        bright_diff_ratio = bright_power / bright_reference
        dark_diff_ratio = dark_power / max(float(bright_power), epsilon)
        target_diff_bright_history.append(float(bright_diff_ratio))
        target_diff_dark_history.append(float(dark_diff_ratio))

        X_filtered_A_per_mic = H_A_model * X
        X_filtered_B_per_mic = H_B_model * X
        grad_A_per_mic = (
            np.conj(X_filtered_A_per_mic) * E_A_control[:, np.newaxis, :]
        )
        grad_B_per_mic = (
            np.conj(X_filtered_B_per_mic) * E_B_control[:, np.newaxis, :]
        )
        grad_A = np.sum(grad_A_per_mic, axis=0)
        grad_B = np.sum(grad_B_per_mic, axis=0)

        inst_power_A = np.sum(np.abs(X_filtered_A_per_mic) ** 2, axis=(0, 1))
        inst_power_B = np.sum(np.abs(X_filtered_B_per_mic) ** 2, axis=(0, 1))
        current_power = inst_power_A + params["alpha"] * inst_power_B
        power_time_avg_control = (
            params["forgetting_factor"] * power_time_avg_control
            + (1.0 - params["forgetting_factor"]) * current_power
        )

        gradient_complex = grad_A + params["alpha"] * grad_B
        W_amplitude = np.abs(W) + epsilon
        W_phase = np.angle(W)
        W_normalized = W / (W_amplitude + epsilon)
        gradient_amplitude = np.real(gradient_complex * np.conj(W_normalized))
        gradient_phase = np.imag(gradient_complex * np.conj(W_normalized))
        mu_amplitude_normalized = mu_amplitude_vec / (
            delta_norm + power_time_avg_control
        )
        mu_phase_normalized = mu_phase_vec / (
            delta_norm + power_time_avg_control
        )
        W_amplitude_new = np.maximum(
            W_amplitude + mu_amplitude_normalized * gradient_amplitude, epsilon
        )
        W_amplitude_new = np.minimum(W_amplitude_new, params["max_gain"])
        W_phase_new = W_phase + mu_phase_normalized * gradient_phase
        W = W_amplitude_new * np.exp(1j * W_phase_new)

        power_A = np.sum(p_A_valid_time**2)
        power_B = np.sum(p_B_valid_time**2)
        ac_history.append(
            float(10 * np.log10(power_A / (power_B + epsilon) + epsilon))
        )
        dark_error_power_history.append(
            float(10 * np.log10(max(float(power_B), epsilon)))
        )
        reference_mic_signal_full.append(d_A_primary_control_valid.copy())
        output_mic_signal_full.append(p_A_valid_time.copy())

    ac_array = np.asarray(ac_history)
    ac_samples_5s = int(5 * fs / hop_size)
    final_ac = float(np.mean(ac_array[-ac_samples_5s:]))
    final_dark_error_power_db = float(
        np.mean(dark_error_power_history[-ac_samples_5s:])
    )
    if not np.isfinite(final_dark_error_power_db):
        raise RuntimeError("有効なダークゾーン誤差パワーを計算できませんでした。")

    time_per_block = hop_size / fs
    moving_avg_window = 10
    tau = 70.0
    if ac_array.size - change_block > moving_avg_window + 10:
        ac_after = ac_array[change_block:]
        ac_after_smooth = np.convolve(
            ac_after, np.ones(moving_avg_window) / moving_avg_window, mode="valid"
        )
        if ac_after_smooth.size > 0:
            search_window = min(156, max(1, ac_after_smooth.size // 2))
            min_index = int(np.argmin(ac_after_smooth[:search_window]))
            ac_after_recovery = ac_after_smooth[min_index:]
            if ac_after_recovery.size > 0:
                final_ac_start_index = int(ac_after_recovery.size * 0.8)
                if final_ac_start_index >= ac_after_recovery.size:
                    final_ac_start_index = ac_after_recovery.size - 1
                ac_final_after = float(
                    np.mean(ac_after_recovery[final_ac_start_index:])
                )
                ac_target_after = ac_final_after * (1 - 1 / np.e)
                convergence_indices = np.where(
                    ac_after_recovery > ac_target_after
                )[0]
                if convergence_indices.size > 0:
                    convergence_block_relative = min_index + int(
                        convergence_indices[0]
                    )
                    tau = float(convergence_block_relative * time_per_block)

    reference_mic_full = np.concatenate(reference_mic_signal_full, axis=1)
    output_mic_full = np.concatenate(output_mic_signal_full, axis=1)
    window_length = fs
    hop_length = int(0.5 * fs)
    n_windows = (reference_mic_full.shape[1] - window_length) // hop_length + 1
    sdr_history: list[float] = []
    pesq_history: list[float] = []

    for window_idx in range(n_windows):
        if window_idx < n_windows - 10:
            continue
        start_idx = window_idx * hop_length
        end_idx = start_idx + window_length
        sdr_values = []
        pesq_values = []
        for mic_idx in range(M_B):
            ref_filtered = butter_bandpass_filter(
                reference_mic_full[mic_idx, start_idx:end_idx], 100.0, 1000.0, fs
            )
            out_filtered = butter_bandpass_filter(
                output_mic_full[mic_idx, start_idx:end_idx], 100.0, 1000.0, fs
            )
            sdr_val, _, _, _ = mir_eval.separation.bss_eval_sources(
                ref_filtered.reshape(1, -1),
                out_filtered.reshape(1, -1),
                compute_permutation=False,
            )
            if np.isfinite(sdr_val[0]):
                sdr_values.append(float(sdr_val[0]))

            ref_8k = resample(ref_filtered, len(ref_filtered) * 2)
            out_8k = resample(out_filtered, len(out_filtered) * 2)
            pesq_value = pesq(8000, ref_8k, out_8k, "nb")
            if np.isfinite(pesq_value):
                pesq_values.append(float(pesq_value))

        sdr_history.append(float(np.mean(sdr_values)) if sdr_values else np.nan)
        pesq_history.append(float(np.mean(pesq_values)) if pesq_values else np.nan)

    def average_valid(values: list[float]) -> float:
        valid = np.asarray(values, dtype=float)
        valid = valid[np.isfinite(valid)]
        if not valid.size:
            raise RuntimeError("有効な評価指標を計算できませんでした。")
        return float(np.mean(valid))

    return {
        "ac": final_ac,
        "dark_error_power_db": final_dark_error_power_db,
        "tau": tau,
        "sdr": average_valid(sdr_history),
        "pesq": average_valid(pesq_history),
    }


def objective(trial: optuna.Trial) -> float:
    """Minimize post-change convergence time subject to AC, SDR, and PESQ limits."""
    params = {
        "mu_amplitude_low": trial.suggest_float(
            "mu_amplitude_low", 0.10, 0.50, step=0.05
        ),
        "mu_amplitude_high": trial.suggest_float(
            "mu_amplitude_high", 0.05, 0.40, step=0.05
        ),
        "phase_ratio_initial": trial.suggest_float(
            "phase_ratio_initial", 1.0, 2.0, step=0.1
        ),
        "phase_ratio_converged": trial.suggest_float(
            "phase_ratio_converged", 0.5, 1.5, step=0.1
        ),
        "mu_plant": trial.suggest_float("mu_plant", 0.05, 0.20, step=0.05),
        "alpha": trial.suggest_float("alpha", 1.0, 5.0, step=0.5),
        "forgetting_factor": trial.suggest_float(
            "forgetting_factor", 0.85, 0.99, step=0.05
        ),
        "target_alignment_ratio": trial.suggest_float(
            "target_alignment_ratio", 0.01, 0.10, step=0.01
        ),
        "alignment_sensitivity": trial.suggest_float(
            "alignment_sensitivity", 1.0, 5.0, step=0.5
        ),
        "scale_factor_min": trial.suggest_float(
            "scale_factor_min", 0.1, 1.5, step=0.1
        ),
        "scale_factor_max": trial.suggest_float(
            "scale_factor_max", 2.0, 5.0, step=0.5
        ),
        "scale_factor_ac_center": trial.suggest_float(
            "scale_factor_ac_center", 1.0, 11.0, step=0.5
        ),
        "scale_factor_ac_width": trial.suggest_float(
            "scale_factor_ac_width", 0.5, 5.0, step=0.5
        ),
        "converged_scale_target": trial.suggest_float(
            "converged_scale_target", 0.5, 1.5, step=0.5
        ),
        "phase_ratio_smoothing": trial.suggest_float(
            "phase_ratio_smoothing", 0.85, 0.99, step=0.05
        ),
        "phase_ratio_ac_center": trial.suggest_float(
            "phase_ratio_ac_center", 1.0, 11.0, step=0.5
        ),
        "phase_ratio_ac_width": trial.suggest_float(
            "phase_ratio_ac_width", 0.5, 5.0, step=0.5
        ),
        "max_gain": 2.0,
    }

    for key in (
        "mu_amplitude_low",
        "mu_amplitude_high",
        "phase_ratio_initial",
        "phase_ratio_converged",
        "mu_plant",
        "forgetting_factor",
        "target_alignment_ratio",
        "phase_ratio_smoothing",
    ):
        params[key] = round(params[key], 2)
    for key in (
        "alpha",
        "alignment_sensitivity",
        "scale_factor_min",
        "scale_factor_max",
        "scale_factor_ac_center",
        "scale_factor_ac_width",
        "converged_scale_target",
        "phase_ratio_ac_center",
        "phase_ratio_ac_width",
    ):
        params[key] = round(params[key], 1)

    results = run_simulation(params)

    constraint_ac = results["ac"] >= 8.00
    constraint_sdr = results["sdr"] >= 12.0
    constraint_pesq = results["pesq"] >= 4.000
    constraint_dark_error_power = results["dark_error_power_db"] <= 10.0
    constraints_satisfied = (
        constraint_ac
        and constraint_sdr
        and constraint_pesq
        and constraint_dark_error_power
    )

    if constraints_satisfied:
        score = results["tau"]
    else:
        score = 50000.0
        if not constraint_ac:
            score += (8.00 - results["ac"]) * 1000.0
        if not constraint_sdr:
            score += (12.0 - results["sdr"]) * 1000.0
        if not constraint_pesq:
            score += (4.000 - results["pesq"]) * 5000.0
        if not constraint_dark_error_power:
            score += (results["dark_error_power_db"] - 10.0) * 1000.0

    print(
        f"Trial {trial.number}: AC={results['ac']:.2f} dB, "
        f"Dark error power={results['dark_error_power_db']:.2f} dB, "
        f"SDR={results['sdr']:.2f} dB, PESQ={results['pesq']:.3f}, "
        f"Tau={results['tau']:.3f} s, Score={score:.3f}"
    )
    trial.set_user_attr("ac", results["ac"])
    trial.set_user_attr("dark_error_power_db", results["dark_error_power_db"])
    trial.set_user_attr("sdr", results["sdr"])
    trial.set_user_attr("pesq", results["pesq"])
    trial.set_user_attr("tau", results["tau"])
    trial.set_user_attr("constraints_satisfied", int(constraints_satisfied))
    return score


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optuna optimization: circular-speaker simulation"
    )
    parser.add_argument("--trials", type=int, default=100, help="試行回数")
    parser.add_argument("--timeout", type=int, default=None, help="タイムアウト（秒）")
    parser.add_argument(
        "--study-name",
        type=str,
        default="1123-circular-speaker-dark-power",
        help="スタディ名",
    )
    parser.add_argument("--sqlite-path", type=str, default=None, help="SQLite DBパス")
    parser.add_argument(
        "--summary-path",
        type=str,
        default="optuna_summary.json",
        help="結果サマリーパス",
    )
    parser.add_argument(
        "--trials-csv", type=str, default="optuna_trials.csv", help="試行履歴CSVパス"
    )
    args = parser.parse_args()

    storage = None
    if args.sqlite_path:
        storage_path = Path(args.sqlite_path).resolve().as_posix()
        storage = f"sqlite:///{storage_path}"
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        direction="minimize",
        load_if_exists=bool(storage),
    )

    known_params = {
        "mu_amplitude_low": 0.15,
        "mu_amplitude_high": 0.10,
        "phase_ratio_initial": 1.1,
        "phase_ratio_converged": 1.0,
        "mu_plant": 0.10,
        "alpha": 2.0,
        "forgetting_factor": 0.85,
        "target_alignment_ratio": 0.08,
        "alignment_sensitivity": 2.0,
        "scale_factor_min": 0.4,
        "scale_factor_max": 4.0,
        "scale_factor_ac_center": 15.0,
        "scale_factor_ac_width": 2.0,
        "converged_scale_target": 1.0,
        "phase_ratio_smoothing": 0.95,
        "phase_ratio_ac_center": 12.5,
        "phase_ratio_ac_width": 1.0,
        "max_gain": 2.0,
    }
    study.enqueue_trial(known_params)
    print(f"Optuna最適化開始: study={args.study_name}, trials={args.trials}")
    study.optimize(
        objective,
        n_trials=args.trials,
        timeout=args.timeout,
        show_progress_bar=True,
    )

    best_trial = study.best_trial
    constraints_satisfied = bool(
        best_trial.user_attrs.get("constraints_satisfied", 0)
    )
    summary = {
        "study_name": args.study_name,
        "n_trials": len(study.trials),
        "best_value": study.best_value,
        "best_trial_number": best_trial.number,
        "constraints_satisfied": constraints_satisfied,
        "best_params": study.best_params,
        "best_metrics": {
            key: best_trial.user_attrs.get(key)
            for key in ("ac", "dark_error_power_db", "sdr", "pesq", "tau")
        },
        "constraints": {
            "min_ac": 8.00,
            "min_sdr": 12.0,
            "min_pesq": 4.000,
            "max_dark_error_power_db": 10.0,
        },
    }
    with open(args.summary_path, "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, ensure_ascii=False)
    print(f"サマリーを保存: {args.summary_path}")

    if args.trials_csv:
        study.trials_dataframe().to_csv(
            args.trials_csv, index=False, encoding="utf-8-sig"
        )
        print(f"試行履歴を保存: {args.trials_csv}")

    print(f"最良スコア: {study.best_value:.3f}")
    print(f"最良試行番号: {best_trial.number}")
    best_dark_error_power_db = best_trial.user_attrs.get(
        "dark_error_power_db", float("nan")
    )
    print(
        f"最良指標: AC={best_trial.user_attrs['ac']:.2f} dB, "
        f"Dark error power={best_dark_error_power_db:.2f} dB, "
        f"SDR={best_trial.user_attrs['sdr']:.2f} dB, "
        f"PESQ={best_trial.user_attrs['pesq']:.3f}, "
        f"Tau={best_trial.user_attrs['tau']:.3f} s"
    )
    print(f"制約条件: {'満足' if constraints_satisfied else '未達'}")
    print(f"最良パラメータ: {study.best_params}")


if __name__ == "__main__":
    main()
