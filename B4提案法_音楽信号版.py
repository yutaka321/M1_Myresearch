import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pyroomacoustics as pra
import time
from scipy.fft import fft, ifft
import japanize_matplotlib # 日本語表示を有効化
from scipy.signal import butter, lfilter, spectrogram
from pesq import pesq
import mir_eval
import soundfile as sf  # 音楽ファイル読み込み用

# ▼▼▼【モード選択】▼▼▼
# True: 非定常環境 (指定した時間でプラントが変化)
# False: 定常環境 (プラントは変化しない)
is_non_stationary = True
change_time_s = 30  # プラントが変化する時間 (秒)
# ▲▲▲▲▲▲▲▲▲▲▲▲▲

# === 0. シミュレーション設定 ===
# --- 物理的な条件 ---
room_dim = [10, 8, 4]
fs = 4000
c = 343.0
n_speakers = 10

# --- スピーカー位置 ---
arc_center = np.array([room_dim[0]/2, 2.5, room_dim[2]/2])
radius = 1.5
angles = np.linspace(-0.45, 0.45, n_speakers) # 角度はラジアン
speaker_positions = np.array([
    arc_center[0] + radius * np.cos(angles),
    arc_center[1] + radius * np.sin(angles),
    np.full(n_speakers, arc_center[2])
]).T

fixed_index = n_speakers - 1
fixed_gain = 1 + 0j

# --- 制御点（エラーマイク位置） ---
M_B = 8     # Bright zoneのマイク数
M_D = 8     # Dark zoneのマイク数
mic_separation = 0.8
mic_interval = 0.04

# --- Position 1 のマイク位置 ---
mic_line_B = np.linspace(- (M_B - 1) * mic_interval / 2, (M_B - 1) * mic_interval / 2, M_B)
mic_line_D = np.linspace(- (M_D - 1) * mic_interval / 2, (M_D - 1) * mic_interval / 2, M_D)
zone_center_y = arc_center[1] + 2.0
bright_zone_center_1 = np.array([arc_center[0] - mic_separation/2, zone_center_y, arc_center[2]])
dark_zone_center_1 = np.array([arc_center[0] + mic_separation/2, zone_center_y, arc_center[2]])
points_A1 = np.array([
    bright_zone_center_1[0] + mic_line_B,
    np.full(M_B, bright_zone_center_1[1]),
    np.full(M_B, bright_zone_center_1[2])
]).T
points_B1 = np.array([
    dark_zone_center_1[0] + mic_line_D,
    np.full(M_D, dark_zone_center_1[1]),
    np.full(M_D, dark_zone_center_1[2])
]).T

# --- Position 2 のマイク位置 (非定常環境用) ---
pos2_shift = 0.28
bright_zone_center_2 = bright_zone_center_1 + np.array([0, pos2_shift, 0])
dark_zone_center_2 = dark_zone_center_1 + np.array([0, pos2_shift, 0])
points_A2 = np.array([
    bright_zone_center_2[0] + mic_line_B,
    np.full(M_B, bright_zone_center_2[1]),
    np.full(M_B, bright_zone_center_2[2])
]).T
points_B2 = np.array([
    dark_zone_center_2[0] + mic_line_D,
    np.full(M_D, dark_zone_center_2[1]),
    np.full(M_D, dark_zone_center_2[2])
]).T

mic_locations = np.vstack((points_A1, points_B1, points_A2, points_B2)).T


# === 1. RIR(部屋インパルス応答)の計算 ===
print("--- 1. RIR計算 (Position 1 & 2) ---")
start_time_rir = time.time()
room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
for pos in speaker_positions:
    room.add_source(pos)
room.add_microphone_array(mic_locations)
room.compute_rir()
end_time_rir = time.time()
print(f"RIR計算完了。 (所要時間: {end_time_rir - start_time_rir:.4f}秒)")

L = 128
L_fft = 2 * L
hop_size = L

rir_A1 = room.rir[:M_B]
rir_B1 = room.rir[M_B : M_B + M_D]
rir_A2 = room.rir[M_B + M_D : M_B + M_D + M_B]
rir_B2 = room.rir[M_B + M_D + M_B:]

def get_per_mic_rir(s_all_mics, n_speakers, M_zone, max_len):
    s_per_mic = np.zeros((M_zone, n_speakers, max_len))
    for m_idx in range(M_zone):
        for s_idx in range(n_speakers):
            rir = s_all_mics[m_idx][s_idx]
            len_to_copy = min(len(rir), max_len)
            s_per_mic[m_idx, s_idx, :len_to_copy] = rir[:len_to_copy]
    return s_per_mic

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

# マイクごとの周波数伝達関数
H_A1_true = fft(S_A1, n=L_fft, axis=2)
H_B1_true = fft(S_B1, n=L_fft, axis=2)
H_A2_true = fft(S_A2, n=L_fft, axis=2)
H_B2_true = fft(S_B2, n=L_fft, axis=2)

# === 2. 初期フィルタ設定 ===
print("\n--- 2. 初期フィルタ設定 ---")
w_initial = np.zeros((n_speakers, L))
w_initial[:, 0] = 1.0
print("初期フィルタ(時間領域)を設定完了。")

# === 3. 非線形スケール係数制御による極座標分離学習 ===
print("\n--- 3. 非線形スケール係数制御による極座標分離学習 ---")

# パラメータ設定（高周波数帯でステップサイズを低く設定）
mu_amplitude_low = 0.15     # 振幅学習の低周波数ステップサイズ (100 Hz)
mu_amplitude_high = 0.10    # 振幅学習の高周波数ステップサイズ (1000 Hz)
# 位相ステップサイズは動的に調整されるため、初期値のみ設定
phase_ratio_initial = 1.0   # 初期の位相/振幅ステップサイズ比率
phase_ratio_converged = 0.5 # 収束後の位相/振幅ステップサイズ比率
mu_plant = 0.05
alpha = 10.0
delta_norm = 1e-5
forgetting_factor = 0.90
epsilon = 1e-12

# 真値差分ベースのステップサイズ制御パラメータ
target_alignment_ratio = 0.05  # 目標差分比(最適値)
alignment_sensitivity = 2.0    # 感度(2.0に設定)
scale_factor_min = 0.5         # 拡大した下限
scale_factor_max = 3.0         # 拡大した上限

# 非線形スケール係数制御のパラメータ（シグモイド関数ベース）
scale_factor_ac_center = 14.0  # Sigmoid関数の中心AC値 [dB]
scale_factor_ac_width = 2.0    # Sigmoid関数の幅 [dB]
converged_scale_target = 1.0   # 収束後の目標スケール係数

# 位相ステップサイズ比率の動的調整パラメータ（ACベース、固定スムージング）
phase_ratio_smoothing = 0.90  # 固定スムージング係数（シンプル化）
phase_ratio_ac_center = 8.5  # Sigmoid関数の中心AC値
phase_ratio_ac_width = 2.5    # Sigmoid関数の幅

T = 100
n_samples = int(T * fs)

def butter_bandpass_filter(data, lowcut, highcut, fs, order=6):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, data)

# === 音楽信号の読み込み ===
print("\n音源: 音楽信号 (A_cool_old_rider.wav)")
music_file = 'A_cool_old_rider.wav'
try:
    music_data, music_fs = sf.read(music_file)
    print(f"音楽ファイル読み込み成功: {music_file}")
    print(f"  サンプリングレート: {music_fs} Hz")
    print(f"  チャンネル数: {music_data.shape[1] if len(music_data.shape) > 1 else 1}")
    print(f"  総サンプル数: {len(music_data)}")
    
    # ステレオの場合はモノラルに変換
    if len(music_data.shape) > 1:
        music_data = np.mean(music_data, axis=1)
        print("  ステレオからモノラルに変換しました。")
    
    # サンプリングレートが異なる場合はリサンプリング
    if music_fs != fs:
        print(f"  サンプリングレート変換: {music_fs} Hz -> {fs} Hz")
        from scipy.signal import resample
        n_samples_resampled = int(len(music_data) * fs / music_fs)
        music_data = resample(music_data, n_samples_resampled)
    
    # 必要なサンプル数を確保（繰り返しまたは切り詰め）
    if len(music_data) < n_samples:
        print(f"  音楽信号が短いため、繰り返して使用します。")
        # 繰り返し回数を計算
        n_repeats = int(np.ceil(n_samples / len(music_data)))
        music_data = np.tile(music_data, n_repeats)
    
    # 必要なサンプル数に切り詰め
    source_signal = music_data[:n_samples]
    
    # 100-1000Hzにフィルタリング（ホワイトノイズと同じ条件）
    source_signal = butter_bandpass_filter(source_signal, 100.0, 1000.0, fs)
    
    # 振幅を正規化
    source_signal = source_signal / (np.max(np.abs(source_signal)) + epsilon)
    
    print(f"  処理後のサンプル数: {len(source_signal)}")
    print(f"  振幅範囲: [{np.min(source_signal):.3f}, {np.max(source_signal):.3f}]")
    
except FileNotFoundError:
    print(f"エラー: 音楽ファイルが見つかりません: {music_file}")
    print("ホワイトノイズにフォールバックします。")
    np.random.seed(42)
    white_noise = np.random.randn(n_samples)
    source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)
except Exception as e:
    print(f"エラー: 音楽ファイルの読み込み中にエラーが発生しました: {e}")
    print("ホワイトノイズにフォールバックします。")
    np.random.seed(42)
    white_noise = np.random.randn(n_samples)
    source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)

# === 周波数帯域設定 ===
freqs_full = np.fft.fftfreq(L_fft, 1/fs)
control_low_freq = 100
control_high_freq = 1000

pos_band_indices = np.where((freqs_full >= control_low_freq) & (freqs_full <= control_high_freq))[0]
neg_band_indices = np.where((freqs_full <= -control_low_freq) & (freqs_full >= -control_high_freq))[0]

# === 基本ステップサイズの計算（周波数依存） ===
def compute_static_step_sizes(phase_ratio=1.5):
    """
    周波数依存の基本ステップサイズを計算
    Args:
        phase_ratio: 位相/振幅のステップサイズ比率
    """
    mu_amp_vec = np.zeros(L_fft)
    mu_phase_vec = np.zeros(L_fft)
    if len(pos_band_indices) > 0:
        mu_amp_band = np.linspace(mu_amplitude_low, mu_amplitude_high, len(pos_band_indices))
        mu_phase_band = mu_amp_band * phase_ratio  # 振幅に比率を乗算
        mu_amp_vec[pos_band_indices] = mu_amp_band
        mu_amp_vec[neg_band_indices] = mu_amp_band[::-1]
        mu_phase_vec[pos_band_indices] = mu_phase_band
        mu_phase_vec[neg_band_indices] = mu_phase_band[::-1]
    else:
        mu_amp_vec.fill(mu_amplitude_high)
        mu_phase_vec.fill(mu_amplitude_high * phase_ratio)

    stats = {
        "amp_mean": float(np.mean(mu_amp_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(mu_amplitude_high),
        "amp_min": float(np.min(mu_amp_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(mu_amplitude_high),
        "amp_max": float(np.max(mu_amp_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(mu_amplitude_high),
        "phase_mean": float(np.mean(mu_phase_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(mu_amplitude_high * phase_ratio),
        "phase_min": float(np.min(mu_phase_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(mu_amplitude_high * phase_ratio),
        "phase_max": float(np.max(mu_phase_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(mu_amplitude_high * phase_ratio),
    }

    return mu_amp_vec, mu_phase_vec, stats

def compute_target_diff_step_sizes(diff_ratio_bright: float, diff_ratio_dark: float,
                                   base_mu_amp: np.ndarray, base_mu_phase: np.ndarray,
                                   current_ac: float = None, current_phase_ratio: float = 1.5):
    """
    真値との差分比(振幅基準)を用いてステップサイズを調整（非線形AC適応版）
    """
    # alpha を用いた整合性メトリクス
    alignment_metric = (diff_ratio_bright + alpha * diff_ratio_dark) / (1.0 + alpha)

    # 差分偏差に基づく基本スケーリング係数
    deviation = alignment_metric - target_alignment_ratio
    scale_factor_base = 0.3 + alignment_sensitivity * deviation
    
    # AC収束状態に基づく非線形補正（シグモイド関数ベース）
    if current_ac is not None and not np.isnan(current_ac):
        ac_normalized = (current_ac - scale_factor_ac_center) / scale_factor_ac_width
        ac_transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))
        scale_factor_raw = scale_factor_base * (1 - ac_transition_factor) + \
                          converged_scale_target * ac_transition_factor
    else:
        scale_factor_raw = scale_factor_base
    
    scale_factor = np.clip(scale_factor_raw, scale_factor_min, scale_factor_max)

    # 基本ステップサイズにスケール係数を適用
    mu_amp_vec = base_mu_amp * scale_factor
    mu_phase_vec = mu_amp_vec * current_phase_ratio

    # 絶対値範囲の制限
    mu_amp_vec = np.clip(mu_amp_vec, mu_amplitude_high * scale_factor_min, mu_amplitude_low * scale_factor_max)
    mu_phase_vec = np.clip(mu_phase_vec, mu_amplitude_high * scale_factor_min * current_phase_ratio, 
                           mu_amplitude_low * scale_factor_max * current_phase_ratio)

    stats = {
        "amp_mean": float(np.mean(mu_amp_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(np.mean(mu_amp_vec)),
        "amp_min": float(np.min(mu_amp_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(np.min(mu_amp_vec)),
        "amp_max": float(np.max(mu_amp_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(np.max(mu_amp_vec)),
        "phase_mean": float(np.mean(mu_phase_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(np.mean(mu_phase_vec)),
        "phase_min": float(np.min(mu_phase_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(np.min(mu_phase_vec)),
        "phase_max": float(np.max(mu_phase_vec[pos_band_indices])) if len(pos_band_indices) > 0 else float(np.max(mu_phase_vec)),
        "alignment_metric": alignment_metric,
        "diff_ratio_bright": diff_ratio_bright,
        "diff_ratio_dark": diff_ratio_dark,
        "scale_factor": scale_factor,
    }

    return mu_amp_vec, mu_phase_vec, stats

# グラフ用に一定間隔の目盛りを設定
def set_uniform_yticks(ax: plt.Axes, data, step: float):
    finite_vals = np.asarray(data)[np.isfinite(data)]
    if finite_vals.size == 0:
        return
    ymin = step * np.floor(finite_vals.min() / step)
    ymax = step * np.ceil(finite_vals.max() / step)
    if np.isclose(ymin, ymax):
        ymax = ymin + step
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(np.arange(ymin, ymax + step * 0.5, step))

# 基本ステップサイズを計算(初期位相比率で)
current_phase_ratio = phase_ratio_initial
base_mu_amplitude_vec, base_mu_phase_vec, mu_stats = compute_static_step_sizes(current_phase_ratio)
mu_amplitude_vec = base_mu_amplitude_vec.copy()
mu_phase_vec = base_mu_phase_vec.copy()

print("\n非線形スケール係数制御の設定")
print("  基本振幅学習率: 平均={amp_mean:.4f}, 最小={amp_min:.4f}, 最大={amp_max:.4f}".format(**mu_stats))
print("  基本位相学習率 : 平均={phase_mean:.4f}, 最小={phase_min:.4f}, 最大={phase_max:.4f}".format(**mu_stats))
print(f"  初期位相/振幅比率: {phase_ratio_initial:.2f}")
print(f"  収束後位相/振幅比率: {phase_ratio_converged:.2f}")

# 真値差分ベースの更新頻度
adaptive_update_seconds = 0.1
adaptive_update_blocks = max(1, int(adaptive_update_seconds * fs / hop_size))

# 初期化
W = fft(w_initial, n=L_fft, axis=1)
desired_signal_A = np.zeros(n_samples)
desired_signal_B = np.zeros(n_samples)

start_time_fdaf = time.time()
x_buffer = np.zeros(L_fft)
n_blocks = (n_samples - hop_size) // hop_size + 1
error_history_A, error_history_B, ac_history = [], [], []
power_time_avg_control = np.zeros(L_fft)

# プラントモデルをマイクごとの伝達関数として初期化
H_A_model = np.copy(H_A1_true)
H_B_model = np.copy(H_B1_true)

# 履歴記録用
filter_history = []
mu_amplitude_history = []
mu_phase_history = []
adaptive_scale_factor_history = []
target_diff_bright_history = []
target_diff_dark_history = []
alignment_metric_history = []
phase_ratio_history = []

# 音声データ記録用（ブライトゾーンとダークゾーンの出力）
bright_zone_output = []  # ブライトゾーン第1マイクの出力
dark_zone_output = []    # ダークゾーン第1マイクの出力

# SDR/PESQ評価用の参照信号と出力信号
reference_signal_full = []  # 参照信号（目標信号）
output_signal_full = []     # 実際の出力信号

# 実行時間測定用
block_execution_times = []
second_execution_times = []
blocks_per_second = fs // hop_size

print(f"\n2段階FDAF適応処理を開始します... (ブロック数: {n_blocks})")
print(f"ステップサイズ更新間隔: {adaptive_update_seconds}秒 ({adaptive_update_blocks}ブロックごと)")
if is_non_stationary:
    print(f"注意: {change_time_s}秒で環境が変化します。")

for i in range(n_blocks):
    block_start_time = time.time()
    
    # 環境変化の処理
    current_time = i * hop_size / fs
    if is_non_stationary and current_time >= change_time_s:
        H_A_true, H_B_true = H_A2_true, H_B2_true
    else:
        H_A_true, H_B_true = H_A1_true, H_B1_true

    # ステップサイズの真値差分ベース適応更新
    if i % adaptive_update_blocks == 0 and i != 0:
        if (len(target_diff_bright_history) >= adaptive_update_blocks and
                len(target_diff_dark_history) >= adaptive_update_blocks):
            recent_diff_bright = np.mean(target_diff_bright_history[-adaptive_update_blocks:])
            recent_diff_dark = np.mean(target_diff_dark_history[-adaptive_update_blocks:])
            current_ac_value = ac_history[-1] if len(ac_history) > 0 else None
            
            # ACに基づいて位相ステップサイズ比率を適応的に調整
            if current_ac_value is not None:
                ac_normalized = (current_ac_value - phase_ratio_ac_center) / phase_ratio_ac_width
                transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))
                target_phase_ratio = phase_ratio_initial * (1 - transition_factor) + \
                                   phase_ratio_converged * transition_factor
                smoothing = phase_ratio_smoothing
            else:
                target_phase_ratio = phase_ratio_initial
                smoothing = phase_ratio_smoothing
            
            # スムージングを適用
            if i == 0:
                current_phase_ratio = target_phase_ratio
            else:
                current_phase_ratio = smoothing * current_phase_ratio + \
                                    (1 - smoothing) * target_phase_ratio
            
            base_mu_amplitude_vec, base_mu_phase_vec, _ = compute_static_step_sizes(current_phase_ratio)
            
            mu_amplitude_vec, mu_phase_vec, update_stats = compute_target_diff_step_sizes(
                recent_diff_bright, recent_diff_dark, base_mu_amplitude_vec, base_mu_phase_vec,
                current_ac=current_ac_value, current_phase_ratio=current_phase_ratio
            )
            adaptive_scale_factor_history.append(update_stats.get("scale_factor", 1.0))
    
    # ステップサイズを記録
    if len(pos_band_indices) > 0:
        mu_amplitude_history.append(np.mean(mu_amplitude_vec[pos_band_indices]))
        mu_phase_history.append(np.mean(mu_phase_vec[pos_band_indices]))
    else:
        mu_amplitude_history.append(np.mean(mu_amplitude_vec))
        mu_phase_history.append(np.mean(mu_phase_vec))
    
    phase_ratio_history.append(current_phase_ratio)
    
    start = i * hop_size
    x_buffer[:hop_size] = x_buffer[hop_size:]
    x_buffer[hop_size:] = source_signal[start : start + hop_size]
    X = fft(x_buffer, n=L_fft)
    
    U = W * X

    # マイクごとの音圧を計算
    p_A_time_block = ifft(np.sum(H_A_true * U[np.newaxis, :, :], axis=1), axis=1).real
    p_B_time_block = ifft(np.sum(H_B_true * U[np.newaxis, :, :], axis=1), axis=1).real
    
    P_A_observed = fft(p_A_time_block, axis=1)
    P_B_observed = fft(p_B_time_block, axis=1)

    # ステージ1: プラント同定 NLMS
    p_model_A_freq = np.sum(H_A_model * U[np.newaxis, :, :], axis=1)
    p_model_B_freq = np.sum(H_B_model * U[np.newaxis, :, :], axis=1)
    
    E_ident_A = P_A_observed - p_model_A_freq
    E_ident_B = P_B_observed - p_model_B_freq

    norm_power_plant = np.sum(np.abs(U)**2, axis=0)
    grad_H_A = np.conj(U)[np.newaxis, :, :] * E_ident_A[:, np.newaxis, :]
    grad_H_B = np.conj(U)[np.newaxis, :, :] * E_ident_B[:, np.newaxis, :]
    
    H_A_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_A
    H_B_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_B

    # ステージ2: 音場制御 FxNLMS（極座標分離学習版）
    d_A_primary_control_freq = H_A_true[:, fixed_index, :] * X
    d_A_primary_control_time = ifft(d_A_primary_control_freq, axis=1).real
    d_A_primary_control_valid = d_A_primary_control_time[:, hop_size:]
    
    d_B_block_os = desired_signal_B[start : start + hop_size]
    
    p_A_valid_time = p_A_time_block[:, hop_size:]
    p_B_valid_time = p_B_time_block[:, hop_size:]

    e_A_block = d_A_primary_control_valid - p_A_valid_time
    e_B_block = d_B_block_os - p_B_valid_time

    E_A_control = fft(np.hstack([np.zeros((M_B, hop_size)), e_A_block]), n=L_fft)
    E_B_control = fft(np.hstack([np.zeros((M_D, hop_size)), e_B_block]), n=L_fft)

    # 真値差分ベースの指標
    bright_reference = np.maximum(np.mean(np.abs(d_A_primary_control_valid)), epsilon)
    bright_diff_ratio = np.mean(np.abs(e_A_block)) / bright_reference
    dark_diff_ratio = np.mean(np.abs(p_B_valid_time)) / bright_reference
    target_diff_bright_history.append(bright_diff_ratio)
    target_diff_dark_history.append(dark_diff_ratio)
    alignment_metric_history.append((bright_diff_ratio + alpha * dark_diff_ratio) / (1.0 + alpha))

    # マイクごとに勾配を計算
    X_filtered_A_per_mic = H_A_model * X
    X_filtered_B_per_mic = H_B_model * X
    
    grad_A_per_mic = np.conj(X_filtered_A_per_mic) * E_A_control[:, np.newaxis, :]
    grad_B_per_mic = np.conj(X_filtered_B_per_mic) * E_B_control[:, np.newaxis, :]
    
    grad_A = np.sum(grad_A_per_mic, axis=0)
    grad_B = np.sum(grad_B_per_mic, axis=0)

    # 正規化のためのパワー計算
    inst_power_A = np.sum(np.abs(X_filtered_A_per_mic)**2, axis=(0,1))
    inst_power_B = np.sum(np.abs(X_filtered_B_per_mic)**2, axis=(0,1))
    current_power = inst_power_A + alpha * inst_power_B
    power_time_avg_control = forgetting_factor * power_time_avg_control + (1 - forgetting_factor) * current_power

    # 極座標分離学習による更新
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
    
    # # スピーカーゲインの上限を2倍に制限
    # max_gain = 2.0
    # W_amplitude_new = np.minimum(W_amplitude_new, max_gain)

    W = W_amplitude_new * np.exp(1j * W_phase_new)
    W[fixed_index, :] = fixed_gain
    
    # フィルタ係数を保存
    w_time_current = ifft(W, n=L_fft, axis=1).real[:, :L]
    filter_history.append(w_time_current.copy())

    # パフォーマンス評価
    power_A = np.mean(p_A_valid_time**2)
    power_B = np.mean(p_B_valid_time**2)
    ac_block = 10 * np.log10(power_A / (power_B + epsilon) + epsilon)
    ac_history.append(ac_block)
    error_history_A.append(np.mean(e_A_block**2))
    error_history_B.append(np.mean(e_B_block**2))
    
    # ブライトゾーンとダークゾーンの出力を記録（第1マイク）
    bright_zone_output.append(p_A_valid_time[0, :].copy())
    dark_zone_output.append(p_B_valid_time[0, :].copy())
    
    # SDR/PESQ評価用: 参照信号と出力信号を記録
    reference_signal_full.append(d_A_primary_control_valid[0, :].copy())  # ブライトゾーン第1マイクの目標信号
    output_signal_full.append(p_A_valid_time[0, :].copy())  # ブライトゾーン第1マイクの実際の出力

    # ブロック処理終了時刻と記録
    block_end_time = time.time()
    block_execution_time = block_end_time - block_start_time
    block_execution_times.append(block_execution_time)
    
    # 1秒ごとの進捗表示
    if i > 0 and (i + 1) % blocks_per_second == 0:
        avg_ac_last_second = np.mean(ac_history[-blocks_per_second:])
        avg_error_A_db = 10 * np.log10(np.mean(error_history_A[-blocks_per_second:]) + epsilon)
        avg_error_B_db = 10 * np.log10(np.mean(error_history_B[-blocks_per_second:]) + epsilon)
        
        second_exec_time = np.sum(block_execution_times[-blocks_per_second:])
        second_execution_times.append(second_exec_time)
        
        print(f"経過時間 {current_time+1:.0f}秒, AC: {avg_ac_last_second:.2f} dB, 誤差(BZ){avg_error_A_db:.2f} dB, (DZ){avg_error_B_db:.2f} dB, 処理時間: {second_exec_time*1000:.2f} ms")

total_fdaf_time = time.time() - start_time_fdaf
print(f"FDAF適応完了。 (所要時間: {total_fdaf_time:.2f}秒)")

# 実行時間の統計を出力
if len(block_execution_times) > 0:
    avg_block_time = np.mean(block_execution_times) * 1000
    max_block_time = np.max(block_execution_times) * 1000
    min_block_time = np.min(block_execution_times) * 1000
    print(f"\n--- 実行時間統計 ---")
    print(f"ブロック処理時間: 平均 {avg_block_time:.4f} ms, 最大 {max_block_time:.4f} ms, 最小 {min_block_time:.4f} ms")
    print(f"1ブロック = {hop_size}サンプル = {hop_size/fs*1000:.2f} ms")
    
if len(second_execution_times) > 0:
    avg_second_time = np.mean(second_execution_times) * 1000
    max_second_time = np.max(second_execution_times) * 1000
    min_second_time = np.min(second_execution_times) * 1000
    print(f"\n1秒サンプル処理時間: 平均 {avg_second_time:.2f} ms, 最大 {max_second_time:.2f} ms, 最小 {min_second_time:.2f} ms")
    print(f"リアルタイム率: {avg_second_time/1000*100:.3f}% (平均), {max_second_time/1000*100:.3f}% (最大)")

w_final_all = ifft(W, n=L_fft, axis=1).real
w_final = w_final_all[:, :L]

# === 結果の保存 ===
output_dir = '音楽信号版_出力'
os.makedirs(output_dir, exist_ok=True)

if len(ac_history) > 0:
    print(f"\nAC履歴を保存中...")
    np.savez(
        os.path.join(output_dir, 'ac_history.npz'),
        ac_history=np.array(ac_history),
        time=np.arange(len(ac_history)) * (hop_size / fs),
    )
    print(f"AC履歴を保存しました: {os.path.join(output_dir, 'ac_history.npz')}")

if len(filter_history) > 0:
    print(f"\nフィルタ係数を保存中...")
    filter_history_array = np.array(filter_history)
    print(f"  フィルタ係数の形状: {filter_history_array.shape}")
    print(f"  ファイルサイズ推定: {filter_history_array.nbytes / 1024 / 1024:.2f} MB")
    np.savez(
        os.path.join(output_dir, 'filter_coefficients.npz'),
        filter_coefficients=filter_history_array,
        time=np.arange(filter_history_array.shape[0]) * (hop_size / fs),
        n_speakers=n_speakers,
        n_taps=L,
    )
    print(f"フィルタ係数を保存しました: {os.path.join(output_dir, 'filter_coefficients.npz')}")

# === SDRとPESQの時間推移を計算 ===
print("\n--- SDRとPESQの時間推移を計算 ---")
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
    
    # 入力信号と同じ帯域（100-1000Hz）でフィルタリング
    ref_window_filtered = butter_bandpass_filter(ref_window, 100.0, 1000.0, fs)
    out_window_filtered = butter_bandpass_filter(out_window, 100.0, 1000.0, fs)
    
    time_center = (start_idx + end_idx) / 2 / fs
    time_centers.append(time_center)
    
    # SDR計算（帯域フィルタ後の信号で評価）
    try:
        sdr_val, _, _, _ = mir_eval.separation.bss_eval_sources(
            ref_window_filtered.reshape(1, -1), 
            out_window_filtered.reshape(1, -1),
            compute_permutation=False
        )
        sdr_history.append(sdr_val[0])
    except:
        sdr_history.append(np.nan)
    
    # PESQ計算（帯域フィルタ後の信号で評価）
    try:
        from scipy.signal import resample
        ref_8k = resample(ref_window_filtered, len(ref_window_filtered) * 2)
        out_8k = resample(out_window_filtered, len(out_window_filtered) * 2)
        pesq_val = pesq(8000, ref_8k, out_8k, 'nb')
        pesq_history.append(pesq_val)
    except Exception as e:
        pesq_history.append(np.nan)
        if w_idx == 0:
            print(f"PESQ計算エラー: {e}")

print(f"SDR/PESQ計算完了。")

# SDR/PESQデータの保存
sdr_pesq_file = os.path.join(output_dir, 'sdr_pesq.npz')
np.savez(
    sdr_pesq_file,
    sdr_history=np.array(sdr_history),
    pesq_history=np.array(pesq_history),
    time_centers=np.array(time_centers)
)
print(f"SDR/PESQ履歴を保存: {sdr_pesq_file}")

# SDRとPESQのグラフ化
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax1.plot(time_centers, sdr_history, linewidth=1.5)
if is_non_stationary:
    ax1.axvline(x=change_time_s, color='r', linestyle='--')
ax1.set_ylabel('SDR [dB]', fontsize=18)
ax1.tick_params(axis='both', labelsize=16)
ax1.grid(True)
ax1.set_xlim(0, 100)
ax1.tick_params(axis='x', labelbottom=True)
set_uniform_yticks(ax1, sdr_history, 5.0)

ax2.plot(time_centers, pesq_history, linewidth=1.5, color='orange')
if is_non_stationary:
    ax2.axvline(x=change_time_s, color='r', linestyle='--')
ax2.set_xlabel('Time [s]', fontsize=18)
ax2.set_ylabel('PESQ', fontsize=18)
ax2.tick_params(axis='both', labelsize=16)
ax2.grid(True)
ax2.set_xlim(0, 100)
set_uniform_yticks(ax2, pesq_history, 0.50)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'sdr_pesq_history.png'), dpi=300)
print(f"SDR/PESQ推移グラフを保存: {os.path.join(output_dir, 'sdr_pesq_history.png')}")
plt.close()

# === 結果の評価 ===
print("\n--- シミュレーション結果の評価 ---")
freq_axis = np.fft.rfftfreq(L_fft, 1/fs)
n_freq_bins = len(freq_axis)
W_final_freq = W[:, :n_freq_bins]

if is_non_stationary:
    H_A_final_eval = np.mean(H_A2_true, axis=0)[:,:n_freq_bins]
    H_B_final_eval = np.mean(H_B2_true, axis=0)[:,:n_freq_bins]
else:
    H_A_final_eval = np.mean(H_A1_true, axis=0)[:,:n_freq_bins]
    H_B_final_eval = np.mean(H_B1_true, axis=0)[:,:n_freq_bins]

P_A = np.sum(H_A_final_eval * W_final_freq, axis=0)
P_B = np.sum(H_B_final_eval * W_final_freq, axis=0)
acoustic_contrast = 20 * np.log10(np.abs(P_A) + epsilon) - 20 * np.log10(np.abs(P_B) + epsilon)

plt.figure(figsize=(8, 4))
ax = plt.gca()
plt.plot(freq_axis, acoustic_contrast, label='音響コントラスト (A-B)', color='purple', linewidth=2)
ax.axvspan(0, control_low_freq, color='lightgray', alpha=0.7, label='制御範囲外', zorder=1)
ax.axvspan(control_high_freq, fs / 2, color='lightgray', alpha=0.7, zorder=1)
plt.xlim(0, fs / 2)
plt.xlabel('周波数 [Hz]')
plt.ylabel('音響コントラスト [dB]')
plt.title('学習後のフィルタによる音響コントラストの周波数特性（音楽信号版）')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'acoustic_contrast_frequency.png'), dpi=300)
plt.close()

# 平均性能の評価
eval_lowcut = 100.0
eval_highcut = 1000.0
band_indices = np.where((freq_axis >= eval_lowcut) & (freq_axis <= eval_highcut))[0]
if len(band_indices) > 0:
    avg_contrast_in_band = np.mean(acoustic_contrast[band_indices])
    print(f"\n--- 全体の平均性能 ({eval_lowcut:.0f} - {eval_highcut:.0f} Hz) ---")
    print(f"平均音響コントラスト: {avg_contrast_in_band:.2f} dB")

print("\n--- 全体の平均性能 (時間領域・最終値) ---")
if len(ac_history) >= blocks_per_second:
    final_ac_time_domain = np.mean(ac_history[-blocks_per_second:])
    print(f"最終音響コントラスト (時間領域): {final_ac_time_domain:.2f} dB")
else:
    final_ac_time_domain = np.mean(ac_history)
    print(f"最終音響コントラスト (時間領域): {final_ac_time_domain:.2f} dB")

# AC推移グラフ
plt.figure(figsize=(8, 4))
time_axis_ac = np.arange(len(ac_history)) * hop_size / fs
plt.plot(time_axis_ac, ac_history, color='purple', linewidth=2)
if is_non_stationary:
    plt.axvline(x=change_time_s, color='r', linestyle='--')
# plt.title('学習中の音響コントラスト(AC)の推移（音楽信号版）')
# plt.xlabel('時間 [s]')
# plt.ylabel('音響コントラスト [dB]')
# plt.grid(True)
# plt.legend()
# plt.tight_layout()
plt.xlabel('Time (s)', fontsize=18, fontweight='bold')
plt.ylabel('Acoustic Contrast (dB)', fontsize=18, fontweight='bold')
plt.grid(True, alpha=0.3, linewidth=1.5)
plt.ylim(-5, 20)
plt.xlim(0, 100)
plt.savefig(os.path.join(output_dir, 'ac_history.png'), dpi=300)
plt.close()

# 誤差の収束曲線
time_axis_err = np.arange(len(error_history_B)) * hop_size / fs
plt.figure(figsize=(8, 4))
plt.plot(time_axis_err, 10 * np.log10(np.maximum(epsilon, error_history_A)), label='ブライトゾーン誤差 $E_A$')
plt.plot(time_axis_err, 10 * np.log10(np.maximum(epsilon, error_history_B)), label=f'ダークゾーン誤差 $E_B$ (重み $\\alpha$={alpha})')
if is_non_stationary:
    plt.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
plt.title('学習中の誤差信号パワー（音楽信号版）')
plt.xlabel('時間 [s]')
plt.ylabel('誤差パワー [dB]')
plt.ylim(bottom=-50)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'error_power_history.png'), dpi=300)
plt.close()

# === 音声データの連結と保存 ===
print("\n--- 音声データの保存 ---")

# ブライトゾーンとダークゾーンの出力を連結
bright_zone_signal = np.concatenate(bright_zone_output)
dark_zone_signal = np.concatenate(dark_zone_output)

# 音声ファイルとして保存（正規化なし、32ビット浮動小数点フォーマット）
print(f"音声ファイルを保存中...")
sf.write(os.path.join(output_dir, 'input_signal.wav'), source_signal, fs, subtype='FLOAT')
sf.write(os.path.join(output_dir, 'bright_zone_output.wav'), bright_zone_signal, fs, subtype='FLOAT')
sf.write(os.path.join(output_dir, 'dark_zone_output.wav'), dark_zone_signal, fs, subtype='FLOAT')
print(f"  入力信号: {os.path.join(output_dir, 'input_signal.wav')}")
print(f"  ブライトゾーン出力: {os.path.join(output_dir, 'bright_zone_output.wav')}")
print(f"  ダークゾーン出力: {os.path.join(output_dir, 'dark_zone_output.wav')}")

# === 波形とスペクトログラムの描画 ===
print("\n--- 波形とスペクトログラムの描画 ---")

# 全期間（100秒）を描画
plot_duration = 100  # 秒
plot_samples = int(plot_duration * fs)

# 全期間のデータ
start_samples = 0
end_samples = min(plot_samples, len(source_signal))

# 時間軸
t_axis = np.arange(start_samples, end_samples) / fs

# 100秒間の波形とスペクトログラム
fig, axes = plt.subplots(3, 2, figsize=(16, 12))
fig.suptitle('入力信号とゾーン出力の比較（100秒間）', fontsize=16, fontweight='bold')

# 入力信号の波形
axes[0, 0].plot(t_axis, source_signal[start_samples:end_samples], linewidth=0.3)
axes[0, 0].set_ylabel('振幅', fontsize=10)
axes[0, 0].set_title('入力信号（音楽）', fontsize=12)
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].set_xlim([t_axis[0], t_axis[-1]])

# 入力信号のスペクトログラム
f, t, Sxx = spectrogram(source_signal[start_samples:end_samples], 
                        fs=fs, nperseg=512, noverlap=256)
axes[0, 1].pcolormesh(t, f, 10 * np.log10(Sxx + epsilon), shading='gouraud', cmap='viridis')
axes[0, 1].set_ylabel('周波数 [Hz]', fontsize=10)
axes[0, 1].set_title('入力信号スペクトログラム', fontsize=12)
axes[0, 1].set_ylim([0, 2000])

# ブライトゾーン出力の波形
axes[1, 0].plot(t_axis, bright_zone_signal[start_samples:end_samples], 
                linewidth=0.3, color='blue')
axes[1, 0].set_ylabel('振幅', fontsize=10)
axes[1, 0].set_title('ブライトゾーン出力', fontsize=12)
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].set_xlim([t_axis[0], t_axis[-1]])

# ブライトゾーン出力のスペクトログラム
f, t, Sxx = spectrogram(bright_zone_signal[start_samples:end_samples], 
                        fs=fs, nperseg=512, noverlap=256)
axes[1, 1].pcolormesh(t, f, 10 * np.log10(Sxx + epsilon), shading='gouraud', cmap='viridis')
axes[1, 1].set_ylabel('周波数 [Hz]', fontsize=10)
axes[1, 1].set_title('ブライトゾーンスペクトログラム', fontsize=12)
axes[1, 1].set_ylim([0, 2000])

# ダークゾーン出力の波形
axes[2, 0].plot(t_axis, dark_zone_signal[start_samples:end_samples], 
                linewidth=0.3, color='red')
axes[2, 0].set_xlabel('時間 [s]', fontsize=10)
axes[2, 0].set_ylabel('振幅', fontsize=10)
axes[2, 0].set_title('ダークゾーン出力', fontsize=12)
axes[2, 0].grid(True, alpha=0.3)
axes[2, 0].set_xlim([t_axis[0], t_axis[-1]])

# ダークゾーン出力のスペクトログラム
f, t, Sxx = spectrogram(dark_zone_signal[start_samples:end_samples], 
                        fs=fs, nperseg=512, noverlap=256)
axes[2, 1].pcolormesh(t, f, 10 * np.log10(Sxx + epsilon), shading='gouraud', cmap='viridis')
axes[2, 1].set_xlabel('時間 [s]', fontsize=10)
axes[2, 1].set_ylabel('周波数 [Hz]', fontsize=10)
axes[2, 1].set_title('ダークゾーンスペクトログラム', fontsize=12)
axes[2, 1].set_ylim([0, 2000])

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'waveform_spectrogram_100s.png'), dpi=300, bbox_inches='tight')
print(f"  100秒間の図を保存: {os.path.join(output_dir, 'waveform_spectrogram_100s.png')}")
plt.close()

print(f"\n音楽信号を用いたシミュレーション完了")
print(f"結果は {output_dir} ディレクトリに保存されました。")
print("\n保存されたファイル:")
print(f"  - 音声ファイル: input_signal.wav, bright_zone_output.wav, dark_zone_output.wav")
print(f"  - 波形・スペクトログラム: waveform_spectrogram_100s.png")
print(f"  - AC履歴: ac_history.npz, ac_history.png")
print(f"  - SDR/PESQ履歴: sdr_pesq.npz, sdr_pesq_history.png")
print(f"  - フィルタ係数: filter_coefficients.npz")
print(f"  - 音響コントラスト周波数特性: acoustic_contrast_frequency.png")
print("="*80)
