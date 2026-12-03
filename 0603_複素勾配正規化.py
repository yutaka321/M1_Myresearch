import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pyroomacoustics as pra
import time
from scipy.fft import fft, ifft
import japanize_matplotlib # 日本語表示を有効化
from scipy.signal import butter, lfilter
from pesq import pesq
import mir_eval

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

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
max_order = 3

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
room = pra.ShoeBox(room_dim, fs=fs, max_order=max_order, sigma2_awgn=0)
for pos in speaker_positions:
    room.add_source(pos)
room.add_microphone_array(mic_locations)
room.compute_rir()
end_time_rir = time.time()
print(f"RIR計算完了。 (所要時間: {end_time_rir - start_time_rir:.4f}秒)")

L = 512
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

# --- 直接音のみ抽出 ---
def extract_direct_s(S_all, thresh=1e-8):
    S_direct = np.zeros_like(S_all)
    M_zone, n_spk, Ls = S_all.shape
    for m in range(M_zone):
        for s in range(n_spk):
            rir = S_all[m, s, :]
            inds = np.where(np.abs(rir) > thresh)[0]
            if inds.size > 0:
                first_idx = int(inds[0])
                S_direct[m, s, first_idx] = rir[first_idx]
    return S_direct

S_A1_direct = extract_direct_s(S_A1)
S_B1_direct = extract_direct_s(S_B1)
S_A2_direct = extract_direct_s(S_A2)
S_B2_direct = extract_direct_s(S_B2)

H_A1_true_direct = fft(S_A1_direct, n=L_fft, axis=2)
H_B1_true_direct = fft(S_B1_direct, n=L_fft, axis=2)
H_A2_true_direct = fft(S_A2_direct, n=L_fft, axis=2)
H_B2_true_direct = fft(S_B2_direct, n=L_fft, axis=2)

# === 2. 初期フィルタ設定 ===
print("\n--- 2. 初期フィルタ設定 ---")
w_initial = np.zeros((n_speakers, L))
w_initial[:, 0] = 1.0
print("初期フィルタ(時間領域)を設定完了。")

# === 3. 非線形スケール係数制御による極座標分離学習 ===
print("\n--- 3. 非線形スケール係数制御による極座標分離学習 ---")

# パラメータ設定（高周波数帯でステップサイズを低く設定）
mu_amplitude_low = 0.15    # 振幅学習の低周波数ステップサイズ (100 Hz)
mu_amplitude_high = 0.10    # 振幅学習の高周波数ステップサイズ (1000 Hz)
# 位相ステップサイズは動的に調整されるため、初期値のみ設定
phase_ratio_initial = 1.1   # 初期の位相/振幅ステップサイズ比率
phase_ratio_converged = 1.0 # 収束後の位相/振幅ステップサイズ比率
mu_plant = 0.1
alpha = 10.0
delta_norm = 1e-5
forgetting_factor = 0.85
epsilon = 1e-12

# 真値差分ベースのステップサイズ制御パラメータ
target_alignment_ratio = 1.50  # 目標差分比(最適値)
alignment_sensitivity = 3.0    # 感度
scale_factor_min = 0.4         # 拡大した下限
scale_factor_max = 4.0         # 拡大した上限

# 非線形スケール係数制御のパラメータ（シグモイド関数ベース）
scale_factor_ac_center = 15.0  # Sigmoid関数の中心AC値 [dB]
scale_factor_ac_width = 2.0    # Sigmoid関数の幅 [dB]
converged_scale_target = 1.0   # 収束後の目標スケール係数

# 位相ステップサイズ比率の動的調整パラメータ（ACベース、固定スムージング）
phase_ratio_smoothing = 0.95  # 固定スムージング係数（シンプル化）
phase_ratio_ac_center = 12.5  # Sigmoid関数の中心AC値
phase_ratio_ac_width = 1.0    # Sigmoid関数の幅
leak_rate = 0.000
delay_samples = 64  # ブライトゾーン目標信号への意図的遅延（サンプル数）
coherence_update_weight = 0.35  # コヒーレンスずれを更新へ反映する重み
gradient_norm_epsilon = 1e-12    # 複素勾配の正規化用ゼロ除算防止項
tikhonov_enabled = leak_rate > 0.0
tikhonov_tag = "with_tikhonov" if tikhonov_enabled else "without_tikhonov"
tikhonov_label = "導入後" if tikhonov_enabled else "導入前"

# 勾配の項別正規化を使うかどうか (True: 0603の正規化, False: 0519の未正規化挙動)
USE_GRADIENT_TERM_NORMALIZATION = False

comparison_logs_dir = os.path.join(SCRIPT_DIR, "comparison_logs")
os.makedirs(comparison_logs_dir, exist_ok=True)
comparison_method_tag = os.path.splitext(os.path.basename(__file__))[0]
comparison_result_path = os.path.join(comparison_logs_dir, f"{comparison_method_tag}.npz")

# comparison_logs_dir = "comparison_logs"
# os.makedirs(comparison_logs_dir, exist_ok=True)
# ac_history_file = os.path.join(comparison_logs_dir, f"proposed49_ac_{tikhonov_tag}.npz")
# sdr_pesq_file = os.path.join(comparison_logs_dir, f"proposed49_sdr_pesq_{tikhonov_tag}.npz")

# counter_tikhonov_tag = "without_tikhonov" if tikhonov_enabled else "with_tikhonov"
# counter_tikhonov_label = "導入前" if tikhonov_enabled else "導入後"
# counter_ac_history_file = os.path.join(comparison_logs_dir, f"proposed49_ac_{counter_tikhonov_tag}.npz")
# counter_sdr_pesq_file = os.path.join(comparison_logs_dir, f"proposed49_sdr_pesq_{counter_tikhonov_tag}.npz")

T = 100
n_samples = int(T * fs)

def butter_bandpass_filter(data, lowcut, highcut, fs, order=6):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, data)

print("\n音源: 帯域ホワイトノイズ (100-1000Hz)")
np.random.seed(42)  # 再現性のため
white_noise = np.random.randn(n_samples)
source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)


# 初期化
W = fft(w_initial, n=L_fft, axis=1)
# ブライトゾーンの目標信号: 固定スピーカーからの直接音を再現
# ダークゾーンの目標信号: 0 (消音)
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

# 学習過程の統計用（ブライト/ダークゾーンの各マイク平均・分散）
bright_mean_history = []
bright_var_history = []
dark_mean_history = []
dark_var_history = []

# フィルタ係数統計（各スピーカーの平均・分散）
filter_mean_history = []
filter_var_history = []

# フィルタ係数の完全な履歴（全スピーカー × 全タップ）
filter_history = []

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

    制御戦略:
    - 真値との差が大きい → ステップサイズを大きくして追従を加速
    - 真値との差が小さい → ステップサイズを抑えて微調整モードに移行
    - AC収束後 → スケール係数を1.0に近づけて安定化

    Parameters
    ----------
    diff_ratio_bright : float
        ブライトゾーンで観測された真値との差分比 (平均絶対値を真値振幅で正規化)
    diff_ratio_dark : float
        ダークゾーン残留音の振幅を真値振幅で正規化した値
    base_mu_amp : np.ndarray
        基本振幅ステップサイズ（周波数依存）
    base_mu_phase : np.ndarray
        基本位相ステップサイズ（周波数依存）
    current_ac : float, optional
        現在のAC値 [dB]（収束判定に使用）

    Returns
    -------
    mu_amp_vec : np.ndarray
        調整後の振幅ステップサイズ
    mu_phase_vec : np.ndarray
        調整後の位相ステップサイズ
    stats : dict
        差分指標とスケール係数の統計
    """
    # alpha を用いた整合性メトリクス
    alignment_metric = (diff_ratio_bright + alpha * diff_ratio_dark) / (1.0 + alpha)

    # 差分偏差に基づく基本スケーリング係数
    deviation = alignment_metric - target_alignment_ratio
    scale_factor_base = 0.3 + alignment_sensitivity * deviation
     
    # AC収束状態に基づく非線形補正（シグモイド関数ベース）
    if current_ac is not None and not np.isnan(current_ac):
        # ACが高いほど収束していると判定し、スケール係数を1.0に近づける
        # sigmoid関数で滑らかに変化
        ac_normalized = (current_ac - scale_factor_ac_center) / scale_factor_ac_width
        ac_transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))  # 0〜1のsigmoid
        
        # 最終スケール係数: 収束後(ac_transition_factor→1)は1.0、未収束時(ac_transition_factor→0)は差分ベース
        scale_factor_raw = scale_factor_base * (1 - ac_transition_factor) + \
                          converged_scale_target * ac_transition_factor
    else:
        # AC情報がない場合は差分ベースのみ
        scale_factor_raw = scale_factor_base
    
    scale_factor = np.clip(scale_factor_raw, scale_factor_min, scale_factor_max)

    # 基本ステップサイズにスケール係数を適用
    mu_amp_vec = base_mu_amp * scale_factor
    # 位相は振幅に現在の位相比率を乗算
    mu_phase_vec = mu_amp_vec * current_phase_ratio

    # 絶対値範囲の制限（安全のため）
    mu_amp_vec = np.clip(mu_amp_vec, mu_amplitude_high * scale_factor_min, mu_amplitude_low * scale_factor_max)
    # 位相の範囲制限は現在の位相比率を考慮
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


# 基本ステップサイズを計算(初期位相比率で)
current_phase_ratio = phase_ratio_initial
base_mu_amplitude_vec, base_mu_phase_vec, mu_stats = compute_static_step_sizes(current_phase_ratio)
mu_amplitude_vec = base_mu_amplitude_vec.copy()
mu_phase_vec = base_mu_phase_vec.copy()

print("\n非線形スケール係数制御の設定")
print(
    "  基本振幅学習率: 平均={amp_mean:.4f}, 最小={amp_min:.4f}, 最大={amp_max:.4f}".format(
        **mu_stats
    )
)
print(
    "  基本位相学習率 : 平均={phase_mean:.4f}, 最小={phase_min:.4f}, 最大={phase_max:.4f}".format(
        **mu_stats
    )
)
print(f"  初期位相/振幅比率: {phase_ratio_initial:.2f}")
print(f"  収束後位相/振幅比率: {phase_ratio_converged:.2f}")
if len(pos_band_indices) > 0:
    low_idx = pos_band_indices[0]
    high_idx = pos_band_indices[-1]
    print(f"  100 Hz 近傍: 振幅≈{mu_amplitude_vec[low_idx]:.4f}, 位相≈{mu_phase_vec[low_idx]:.4f}")
    print(f"  1000 Hz 近傍: 振幅≈{mu_amplitude_vec[high_idx]:.4f}, 位相≈{mu_phase_vec[high_idx]:.4f}")

# 真値差分ベースの更新頻度
adaptive_update_seconds = 0.1  # 0.1秒ごとに更新（リアルタイムな適応性）
adaptive_update_blocks = max(1, int(adaptive_update_seconds * fs / hop_size))

print(f"\n2段階FDAF(Overlap-Save)適応処理を開始します... (ブロック数: {n_blocks})")
print(f"ステップサイズ更新間隔: {adaptive_update_seconds}秒 ({adaptive_update_blocks}ブロックごと)")
if is_non_stationary:
    print(f"注意: {change_time_s}秒で環境が変化します。")

# SDR/PESQ計算用
reference_signal_full = []
output_signal_full = []

# 極座標分離学習の統計記録用
amplitude_update_history = []
phase_update_history = []

# Tikhonov正則化効果の診断用
reg_to_data_grad_ratio_history = []
data_grad_norm_history = []
reg_grad_norm_history = []
amp_update_data_history = []
amp_update_reg_history = []
amp_update_reg_to_data_ratio_history = []

# 勾配ノルム履歴
grad_A_norm_history = []
grad_B_norm_history = []
grad_A_coherence_norm_history = []
grad_complex_norm_history = []
# 正規化後の勾配ノルム履歴
grad_A_normalized_norm_history = []
grad_B_normalized_norm_history = []

# ステップサイズの履歴記録用
mu_amplitude_history = []
mu_phase_history = []
adaptive_scale_factor_history = []
target_diff_bright_history = []
target_diff_dark_history = []
alignment_metric_history = []

phase_ratio_history = []  # 位相比率の履歴

# 位相ずれの履歴記録用
phase_error_history = []  # ブライトゾーン目標信号と観測信号の位相差の時間推移

# 実行時間測定用
block_execution_times = []  # 各ブロックの処理時間
second_execution_times = []  # 1秒ごとの累積処理時間
blocks_per_second = fs // hop_size
# ★★★ ここまで追加 ★★★

for i in range(n_blocks):
    # ブロック処理開始時刻
    block_start_time = time.time()
    
    # --- 共通の信号準備 ---
    current_time = i * hop_size / fs
    if is_non_stationary and current_time >= change_time_s:
        H_A_true, H_B_true = H_A2_true, H_B2_true
        H_A_true_direct, H_B_true_direct = H_A2_true_direct, H_B2_true_direct
    else:
        H_A_true, H_B_true = H_A1_true, H_B1_true
        H_A_true_direct, H_B_true_direct = H_A1_true_direct, H_B1_true_direct

    # ステップサイズの真値差分ベース適応更新
    if i % adaptive_update_blocks == 0 and i != 0:
        if (len(target_diff_bright_history) >= adaptive_update_blocks and
                len(target_diff_dark_history) >= adaptive_update_blocks):
            recent_diff_bright = np.mean(target_diff_bright_history[-adaptive_update_blocks:])
            recent_diff_dark = np.mean(target_diff_dark_history[-adaptive_update_blocks:])
            # 現在のAC値を取得（収束判定に使用）
            current_ac_value = ac_history[-1] if len(ac_history) > 0 else None
            
            # ACに基づいて位相ステップサイズ比率を適応的に調整
            if current_ac_value is not None:
                # AC値から目標比率を計算（収束に近づくほど0.8に、低いほど1.5に）
                # sigmoid関数で滑らかに変化
                ac_normalized = (current_ac_value - phase_ratio_ac_center) / phase_ratio_ac_width
                transition_factor = 1.0 / (1.0 + np.exp(-ac_normalized))  # 0〜1のsigmoid
                target_phase_ratio = phase_ratio_initial * (1 - transition_factor) + \
                                   phase_ratio_converged * transition_factor
                
                # 固定スムージングを適用（シンプル化）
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
            
            # 基本ステップサイズを現在の位相比率で再計算
            base_mu_amplitude_vec, base_mu_phase_vec, _ = compute_static_step_sizes(current_phase_ratio)
            
            mu_amplitude_vec, mu_phase_vec, update_stats = compute_target_diff_step_sizes(
                recent_diff_bright, recent_diff_dark, base_mu_amplitude_vec, base_mu_phase_vec,
                current_ac=current_ac_value, current_phase_ratio=current_phase_ratio
            )
            adaptive_scale_factor_history.append(update_stats.get("scale_factor", 1.0))
    
    # ステップサイズを記録 (制御帯域の平均)
    if len(pos_band_indices) > 0:
        mu_amplitude_history.append(np.mean(mu_amplitude_vec[pos_band_indices]))
        mu_phase_history.append(np.mean(mu_phase_vec[pos_band_indices]))
    else:
        mu_amplitude_history.append(np.mean(mu_amplitude_vec))
        mu_phase_history.append(np.mean(mu_phase_vec))
    
    # 位相比率を記録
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

    # --- ステージ1: プラント同定 NLMS (マイクごと) ---
    p_model_A_freq = np.sum(H_A_model * U[np.newaxis, :, :], axis=1)
    p_model_B_freq = np.sum(H_B_model * U[np.newaxis, :, :], axis=1)
    
    E_ident_A = P_A_observed - p_model_A_freq
    E_ident_B = P_B_observed - p_model_B_freq

    norm_power_plant = np.sum(np.abs(U)**2, axis=0)
    grad_H_A = np.conj(U)[np.newaxis, :, :] * E_ident_A[:, np.newaxis, :]
    grad_H_B = np.conj(U)[np.newaxis, :, :] * E_ident_B[:, np.newaxis, :]
    
    H_A_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_A
    H_B_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_B

    # --- ステージ2: 音場制御 FxNLMS（極座標分離学習版） ---
    # 意図的な遅延（モデリングディレイ）を付与
    delay_phase = np.exp(-1j * 2 * np.pi * freqs_full * delay_samples)
    
    # ブライトゾーンの目標信号を計算: 現在位置での固定スピーカーからの理想信号（遅延付き）
    # 目標は固定スピーカーからの伝達全成分（直接音 + 反射等）を使用
    d_A_primary_control_freq = H_A_true[:, fixed_index, :] * X * delay_phase
    d_A_primary_control_time = ifft(d_A_primary_control_freq, axis=1).real
    # --- モデリングディレイ（整数サンプル）を時間領域で適用 ---
    modeling_delay = delay_samples
    if modeling_delay > 0:
        n_cols = d_A_primary_control_time.shape[1]
        if modeling_delay < n_cols:
            tmp = np.zeros_like(d_A_primary_control_time)
            tmp[:, modeling_delay:] = d_A_primary_control_time[:, :n_cols - modeling_delay]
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

    # alignment_metric用：振幅基準の差分指標（B4提案法と同じ）
    bright_reference = np.maximum(np.mean(np.abs(d_A_primary_control_valid)), epsilon)
    bright_diff_ratio = np.mean(np.abs(e_A_block)) / bright_reference
    dark_diff_ratio = np.mean(np.abs(p_B_valid_time)) / bright_reference

    # コスト関数用：パワー基準の誤差計算（勾配計算に使用）
    bright_reference_power = np.maximum(np.mean(np.abs(d_A_primary_control_valid) ** 2), epsilon)
    bright_power_error_ratio = np.mean(np.abs(e_A_block) ** 2) / bright_reference_power
    dark_power_error_ratio = np.mean(np.abs(p_B_valid_time) ** 2) / bright_reference_power

    # 周波数領域のスペクトル
    D_A_freq = fft(d_A_primary_control_valid, n=L_fft, axis=1)
    P_A_freq = fft(p_A_valid_time, n=L_fft, axis=1)
    P_B_freq = fft(p_B_valid_time, n=L_fft, axis=1)

    # コヒーレンス計算
    # ブライトゾーン: 参照信号と観測信号の周波数領域でのコヒーレンス(Magnitude-Squared Coherence)を計算
    # マイク間平均によりスペクトルエスティメートを作成
    Sxy = np.mean(D_A_freq * np.conj(P_A_freq), axis=0)
    Sxx = np.mean(np.abs(D_A_freq) ** 2, axis=0)
    Syy = np.mean(np.abs(P_A_freq) ** 2, axis=0)
    msc = np.abs(Sxy) ** 2 / (Sxx * Syy + epsilon)
    # 制御帯域で平均化してコヒーレンス誤差に変換 (コヒーレンスが高いほど誤差は小さい)
    if len(pos_band_indices) > 0:
        msc_band = msc[pos_band_indices]
        bright_coherence_error = 1.0 - np.mean(msc_band)
    else:
        bright_coherence_error = 1.0 - np.mean(msc)

    # ブライトはパワー誤差 + コヒーレンス誤差
    bright_combined_error = bright_power_error_ratio + bright_coherence_error
    # ダークゾーンは目標がゼロのためコヒーレンスは定義しづらい。
    # ここでは従来どおりパワー誤差のみを使用する。
    dark_combined_error = dark_power_error_ratio

    # コヒーレンス誤差 (MSC) に基づく厳密な勾配を計算する
    # 参照/観測の周波数スペクトルはすでに計算済み: D_A_freq, P_A_freq
    # MSC = |Sxy|^2 / (Sxx * Syy + eps)
    # ここでは MSC の各周波数ビンにおける P_A_freq（観測スペクトル）の共役に対する偏微分
    # dmsc/d(conj(P_n)) を導出し、コスト J_coh = 1 - mean(msc_band) の dJ/d(conj(P_n)) を得る。
    # その周波数ごとの偏微分を E_A_coherence として扱い、既存の勾配合成フローに渡す。

    # 周波数ごとのクロススペクトル／自己スペクトル
    Sxy = np.mean(D_A_freq * np.conj(P_A_freq), axis=0)      # [freq]
    Sxx = np.mean(np.abs(D_A_freq)**2, axis=0)               # [freq]
    Syy = np.mean(np.abs(P_A_freq)**2, axis=0)               # [freq]

    Num = np.abs(Sxy)**2
    Den = Sxx * Syy + epsilon

    M = float(M_B)

    # dN/d(conj(P_n)) = conj(Sxy) * (1/M) * D_n
    dN_dconjP = np.conj(Sxy)[None, :] * (1.0 / M) * D_A_freq

    # dDen/d(conj(P_n)) = Sxx * (1/M) * P_n
    dDen_dconjP = Sxx[None, :] * (1.0 / M) * P_A_freq

    # dmsc/d(conj(P_n)) = (dN*Den - Num*dDen) / Den^2
    # 形状: [mic, freq]
    dmsc_dconjP = (dN_dconjP * Den[None, :] - Num[None, :] * dDen_dconjP) / (Den[None, :]**2 + epsilon)

    # コスト J_coh = 1 - mean(msc_band) に対する偏微分 (周波数帯域で平均されるため、各ビンは1/nbandで寄与)
    E_A_coherence = np.zeros_like(P_A_freq, dtype=complex)
    if len(pos_band_indices) > 0:
        nband = float(len(pos_band_indices))
        # 各マイク・各周波数ビンでの dJ/d(conj(P)) を設定（帯域外はゼロ）
        E_A_coherence[:, pos_band_indices] = - (1.0 / nband) * dmsc_dconjP[:, pos_band_indices]
    else:
        # 全帯域で平均している場合
        nband = float(D_A_freq.shape[1])
        E_A_coherence = - (1.0 / nband) * dmsc_dconjP

    # alignment_metric: 真値差分ベースの指標を使用（0519と同じ定義）
    target_diff_bright_history.append(bright_diff_ratio)
    target_diff_dark_history.append(dark_diff_ratio)
    alignment_metric = (bright_diff_ratio + alpha * dark_diff_ratio) / (1.0 + alpha)
    alignment_metric_history.append(alignment_metric)

    # 各マイク毎の平均値・分散を記録
    bright_means = np.mean(p_A_valid_time, axis=1)
    bright_vars = np.var(p_A_valid_time, axis=1)
    dark_means = np.mean(p_B_valid_time, axis=1)
    dark_vars = np.var(p_B_valid_time, axis=1)

    bright_mean_history.append(bright_means)
    bright_var_history.append(bright_vars)
    dark_mean_history.append(dark_means)
    dark_var_history.append(dark_vars)

    # マイクごとに勾配を計算
    X_filtered_A_per_mic = H_A_model * X
    X_filtered_B_per_mic = H_B_model * X
    
    grad_A_per_mic = np.conj(X_filtered_A_per_mic) * E_A_control[:, np.newaxis, :]
    grad_B_per_mic = np.conj(X_filtered_B_per_mic) * E_B_control[:, np.newaxis, :]
    grad_A_coherence_per_mic = np.conj(X_filtered_A_per_mic) * E_A_coherence[:, np.newaxis, :]
    
    grad_A = np.sum(grad_A_per_mic, axis=0)
    grad_B = np.sum(grad_B_per_mic, axis=0)
    grad_A_coherence = np.sum(grad_A_coherence_per_mic, axis=0)

    # 複素勾配を各項ごとに正規化して更新を安定化
    # 各項の「微分する前の値」の二乗和を分母に用いる（NLMS風の項別正規化）
    # 入力（微分前）に相当するのは X_filtered_*_per_mic（形状: [mic, speaker, freq]）
    # これをマイク方向で二乗和すると grad_* と同じ形 (speaker, freq) になる。
    denom_A = np.sum(np.abs(X_filtered_A_per_mic)**2, axis=0)  # (n_speakers, L_fft)
    denom_B = np.sum(np.abs(X_filtered_B_per_mic)**2, axis=0)  # (n_speakers, L_fft)
    # coherence 用の勾配は A 系列の入力で生成されるため denom_A を使用
    denom_coh = denom_A

    # 安全のため下限を適用してゼロ除算を防ぐ
    denom_A_safe = denom_A + gradient_norm_epsilon
    denom_B_safe = denom_B + gradient_norm_epsilon
    denom_coh_safe = denom_coh + gradient_norm_epsilon

    if USE_GRADIENT_TERM_NORMALIZATION:
        term_A = (-1.0) * (grad_A / denom_A_safe)
        term_B = (alpha) * (grad_B / denom_B_safe)
        term_coh = coherence_update_weight * (grad_A_coherence / denom_coh_safe)

        # 項ごとに正規化した結果を合成して最終勾配とする
        gradient_complex_data = term_A + term_B + term_coh
    else:
        # 0519と同じ未正規化の合成（デバッグや比較用）
        gradient_complex_data = -1 * grad_A + alpha * grad_B + coherence_update_weight * grad_A_coherence

    # 勾配ノルムを記録 (全スピーカ×全周波数成分のL2ノルム)
    try:
        grad_A_norm = np.linalg.norm(grad_A)
        grad_B_norm = np.linalg.norm(grad_B)
        grad_A_coherence_norm = np.linalg.norm(grad_A_coherence)
        grad_complex_norm = np.linalg.norm(gradient_complex_data)
    except Exception:
        grad_A_norm = np.nan
        grad_B_norm = np.nan
        grad_A_coherence_norm = np.nan
        grad_complex_norm = np.nan

    grad_A_norm_history.append(grad_A_norm)
    grad_B_norm_history.append(grad_B_norm)
    grad_A_coherence_norm_history.append(grad_A_coherence_norm)
    grad_complex_norm_history.append(grad_complex_norm)
    grad_A_normalized_norm_history.append(np.linalg.norm(grad_A / denom_A_safe))
    grad_B_normalized_norm_history.append(np.linalg.norm(grad_B / denom_B_safe))

    # 正規化のためのパワー計算
    inst_power_A = np.sum(np.abs(X_filtered_A_per_mic)**2, axis=(0,1))
    inst_power_B = np.sum(np.abs(X_filtered_B_per_mic)**2, axis=(0,1))
    current_power = inst_power_A + alpha * inst_power_B
    power_time_avg_control = forgetting_factor * power_time_avg_control + (1 - forgetting_factor) * current_power

    # === 極座標分離学習による更新 ===
    # 1. 現在のフィルタを極座標表現に変換
    W_amplitude = np.abs(W) + epsilon  # 振幅（ゼロ除算防止）
    W_phase = np.angle(W)              # 位相
    
    # 2. 正規化済みの複素勾配から振幅・位相方向の勾配を計算
    W_normalized = W / (W_amplitude + epsilon)
    gradient_amplitude_data = np.real(gradient_complex_data * np.conj(W_normalized))
    gradient_phase = np.imag(gradient_complex_data * np.conj(W_normalized))
    
    # 3. 正規化されたステップサイズ
    mu_amplitude_normalized = mu_amplitude_vec / (delta_norm + power_time_avg_control)
    mu_phase_normalized = mu_phase_vec / (delta_norm + power_time_avg_control)
    
    # 4. 振幅と位相を別々に更新 (データ項のみで更新)
    W_amplitude_new = W_amplitude + mu_amplitude_normalized * gradient_amplitude_data
    W_phase_new = W_phase + mu_phase_normalized * gradient_phase
    
    # ★★★ ここで直接 Tikhonov正則化 (Leak) を適用 ★★★
    if tikhonov_enabled:
        W_amplitude_new = W_amplitude_new * (1.0 - leak_rate)
    
    # 振幅は正の値に制限
    W_amplitude_new = np.maximum(W_amplitude_new, epsilon)

    max_gain = 2.0
    W_amplitude_new = np.minimum(W_amplitude_new, max_gain)
    
    # 5. 極座標から複素数に再変換
    W = W_amplitude_new * np.exp(1j * W_phase_new)
    W[fixed_index, :] = fixed_gain
    
    # 統計記録(制御帯域内の平均)
    if len(pos_band_indices) > 0:
        amp_update_data = np.mean(np.abs(mu_amplitude_normalized[pos_band_indices] * gradient_amplitude_data[fixed_index-1, pos_band_indices]))

        # データ項の勾配ノルムを記録
        grad_data_band = gradient_complex_data[:, pos_band_indices]
        data_norm = np.linalg.norm(grad_data_band)

        amplitude_update_history.append(amp_update_data)
        phase_update_history.append(np.mean(np.abs(mu_phase_normalized[pos_band_indices] * gradient_phase[fixed_index-1, pos_band_indices])))
        data_grad_norm_history.append(data_norm)
        reg_grad_norm_history.append(0.0)  # 正則化項なし
        reg_to_data_grad_ratio_history.append(0.0)  # 正則化項なし
        amp_update_data_history.append(amp_update_data)
        amp_update_reg_history.append(0.0)  # 正則化項なし
        amp_update_reg_to_data_ratio_history.append(0.0)  # 正則化項なし
    else:
        amp_update_data = np.mean(np.abs(mu_amplitude_normalized * gradient_amplitude_data[fixed_index-1, :]))
        data_norm = np.linalg.norm(gradient_complex_data)

        amplitude_update_history.append(amp_update_data)
        phase_update_history.append(np.mean(np.abs(mu_phase_normalized * gradient_phase[fixed_index-1, :])))
        data_grad_norm_history.append(data_norm)
        reg_grad_norm_history.append(0.0)  # 正則化項なし
        reg_to_data_grad_ratio_history.append(0.0)  # 正則化項なし
        amp_update_data_history.append(amp_update_data)
        amp_update_reg_history.append(0.0)  # 正則化項なし
        amp_update_reg_to_data_ratio_history.append(0.0)  # 正則化項なし

    # フィルタ係数の時間領域統計（各スピーカー）
    w_time_current = ifft(W, n=L_fft, axis=1).real[:, :L]
    filter_mean_history.append(np.mean(w_time_current, axis=1))
    filter_var_history.append(np.var(w_time_current, axis=1))
    
    # すべてのスピーカーのフィルタ係数を保存
    filter_history.append(w_time_current.copy())

    # --- パフォーマンス評価 ---
    power_A = np.mean(p_A_valid_time**2)
    power_B = np.mean(p_B_valid_time**2)
    ac_block = 10 * np.log10(power_A / (power_B + epsilon) + epsilon)
    ac_history.append(ac_block)
    error_history_A.append(np.mean(e_A_block**2))
    error_history_B.append(np.mean(e_B_block**2))
    
    # --- 位相ずれの計算（ブライトゾーン目標と観測） ---
    # 目標信号と観測信号をFFT領域に変換
    D_A_block_freq = fft(np.hstack([np.zeros((M_B, hop_size)), d_A_primary_control_valid]), n=L_fft)
    P_A_block_freq = fft(np.hstack([np.zeros((M_B, hop_size)), p_A_valid_time]), n=L_fft)
    
    # クロススペクトラムの位相差を計算
    cross_spectrum_A = D_A_block_freq * np.conj(P_A_block_freq)
    phase_diff_A_freq = np.angle(cross_spectrum_A)  # [mic, freq]
    
    # 制御帯域での平均位相差（ラジアン → 度数法に変換）
    if len(pos_band_indices) > 0:
        phase_diff_band = phase_diff_A_freq[:, pos_band_indices]  # [mic, freq in band]
        phase_error_rad = np.mean(np.abs(phase_diff_band))
        phase_error_deg = np.degrees(phase_error_rad)
    else:
        phase_error_deg = 0.0
    
    phase_error_history.append(phase_error_deg)
    
    # SDR/PESQ用の信号記録
    # アプローチ2: 現在のブライトゾーン位置での音質を評価
    # 参照信号: 現在位置での理想信号 (固定スピーカーからの直接音、遅延付き)
    # 出力信号: 現在位置での実際の音圧 (全スピーカーの合成音)
    # 意味: 制御系が現在制御している位置での音質を評価
    # 参照信号も直接音のみを使用
    d_A_primary_freq = H_A_true_direct[:, fixed_index, :] * X * delay_phase
    d_A_primary_time = ifft(d_A_primary_freq, axis=1).real
    modeling_delay = delay_samples
    if modeling_delay > 0:
        n_cols_ref = d_A_primary_time.shape[1]
        if modeling_delay < n_cols_ref:
            tmp_ref = np.zeros_like(d_A_primary_time)
            tmp_ref[:, modeling_delay:] = d_A_primary_time[:, :n_cols_ref - modeling_delay]
            d_A_primary_time = tmp_ref
        else:
            d_A_primary_time = np.zeros_like(d_A_primary_time)
    d_A_primary_valid = d_A_primary_time[:, hop_size:]
    
    # 参照/出力を単純な波形比較に合わせる:
    # 参照 = ブライトゾーン目標のマイク平均
    # 出力 = ブライト観測の平均
    bright_desired_mean = np.mean(d_A_primary_valid, axis=0)
    bright_observed_mean = np.mean(p_A_valid_time, axis=0)
    composite_output = bright_observed_mean

    reference_signal_full.append(bright_desired_mean.copy())
    output_signal_full.append(composite_output.copy())

    # ブロック処理終了時刻と記録
    block_end_time = time.time()
    block_execution_time = block_end_time - block_start_time
    block_execution_times.append(block_execution_time)
    
    # 1秒ごとの進捗表示と実行時間計測
    if i > 0 and (i + 1) % blocks_per_second == 0:
        avg_ac_last_second = np.mean(ac_history[-blocks_per_second:])
        avg_error_A_db = 10 * np.log10(np.mean(error_history_A[-blocks_per_second:]) + epsilon)
        avg_error_B_db = 10 * np.log10(np.mean(error_history_B[-blocks_per_second:]) + epsilon)
        
        # 1秒分の処理時間を計算
        second_exec_time = np.sum(block_execution_times[-blocks_per_second:])
        second_execution_times.append(second_exec_time)
        
        print(f"経過時間 {current_time+1:.0f}秒, AC: {avg_ac_last_second:.2f} dB, 誤差(BZ){avg_error_A_db:.2f} dB, (DZ){avg_error_B_db:.2f} dB, 処理時間: {second_exec_time*1000:.2f} ms")

total_fdaf_time = time.time() - start_time_fdaf
print(f"FDAF適応完了。 (所要時間: {total_fdaf_time:.2f}秒)")

# 実行時間の統計を出力
if len(block_execution_times) > 0:
    avg_block_time = np.mean(block_execution_times) * 1000  # ms
    max_block_time = np.max(block_execution_times) * 1000
    min_block_time = np.min(block_execution_times) * 1000
    print(f"\n--- 実行時間統計 ---")
    print(f"ブロック処理時間: 平均 {avg_block_time:.4f} ms, 最大 {max_block_time:.4f} ms, 最小 {min_block_time:.4f} ms")
    print(f"1ブロック = {hop_size}サンプル = {hop_size/fs*1000:.2f} ms")
    
if len(second_execution_times) > 0:
    avg_second_time = np.mean(second_execution_times) * 1000  # ms
    max_second_time = np.max(second_execution_times) * 1000
    min_second_time = np.min(second_execution_times) * 1000
    print(f"\n1秒サンプル処理時間: 平均 {avg_second_time:.2f} ms, 最大 {max_second_time:.2f} ms, 最小 {min_second_time:.2f} ms")
    print(f"1秒サンプル = {fs}サンプル = {blocks_per_second}ブロック")
    print(f"リアルタイム率: {avg_second_time/1000*100:.3f}% (平均), {max_second_time/1000*100:.3f}% (最大)")
    
    # FLOPs計算
    total_flops_per_sample = 17570.0  # 計算量分析から
    total_flops_per_second = total_flops_per_sample * fs
    estimated_cpu_performance = total_flops_per_second / (avg_second_time / 1000)  # FLOPs/秒
    print(f"\n推定CPU性能: {estimated_cpu_performance/1e9:.2f} GFLOPs/秒 (理論計算量 {total_flops_per_second/1e6:.2f} MFLOPs/秒)")
    
    # レイテンシー
    algorithmic_latency = hop_size / fs * 1000  # ms
    processing_latency = avg_block_time  # ms
    total_latency = algorithmic_latency + processing_latency
    print(f"\nレイテンシー:")
    print(f"  アルゴリズム的遅延: {algorithmic_latency:.2f} ms (ブロックサイズ)")
    print(f"  処理時間遅延: {processing_latency:.4f} ms (平均)")
    print(f"  総レイテンシー: {total_latency:.2f} ms")

w_final_all = ifft(W, n=L_fft, axis=1).real
w_final = w_final_all[:, :L]

# === フィルタ係数絶対値の時間推移を保存 ===
if len(filter_history) > 0:
    filter_history_array = np.array(filter_history)  # [block, speaker, tap]
    coeff_abs = np.abs(filter_history_array)
    time_axis_filter = np.arange(filter_history_array.shape[0]) * (hop_size / fs)

    coeff_abs_dir = os.path.join(comparison_logs_dir, "filter_abs_timeseries")
    os.makedirs(coeff_abs_dir, exist_ok=True)

    coeff_abs_npz_path = os.path.join(
        coeff_abs_dir,
        f"{comparison_method_tag}_filter_abs_timeseries.npz",
    )
    np.savez(
        coeff_abs_npz_path,
        coeff_abs=coeff_abs,
        time=time_axis_filter,
        n_speakers=n_speakers,
        n_taps=L,
    )

    vmax = np.percentile(coeff_abs, 99.5)
    fig_coeff, axes_coeff = plt.subplots(2, 5, figsize=(18, 7), sharex=True, sharey=True)
    axes_coeff = axes_coeff.ravel()
    for s_idx in range(n_speakers):
        im = axes_coeff[s_idx].imshow(
            coeff_abs[:, s_idx, :].T,
            aspect='auto',
            origin='lower',
            extent=[time_axis_filter[0], time_axis_filter[-1], 0, L - 1],
            cmap='viridis',
            vmin=0.0,
            vmax=vmax,
        )
        axes_coeff[s_idx].set_title(f"SPK {s_idx + 1}")
        axes_coeff[s_idx].set_xlabel('時間 [s]')
        axes_coeff[s_idx].set_ylabel('タップ番号')

    cbar = fig_coeff.colorbar(im, ax=axes_coeff.tolist(), shrink=0.95)
    cbar.set_label('|w|')
    fig_coeff.suptitle('各フィルタ係数の絶対値の時間推移', fontsize=14)
    fig_coeff.tight_layout(rect=[0, 0.03, 1, 0.95])

    coeff_abs_fig_path = os.path.join(
        coeff_abs_dir,
        f"{comparison_method_tag}_filter_abs_timeseries.png",
    )
    fig_coeff.savefig(coeff_abs_fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig_coeff)

    print(f"フィルタ係数絶対値の時系列を保存: {coeff_abs_fig_path}")
    print(f"フィルタ係数絶対値データを保存: {coeff_abs_npz_path}")

# === AC履歴とSDR/PESQ履歴の保存 ===

# === フィルタ係数分散履歴の集計と保存 ===
filter_var_history_array = np.array(filter_var_history) if len(filter_var_history) > 0 else np.empty((0, n_speakers))
if filter_var_history_array.size > 0:
    filter_variance_time_axis = np.arange(filter_var_history_array.shape[0]) * (hop_size / fs)
    filter_variance_mean = np.mean(filter_var_history_array, axis=1)
    filter_variance_min = np.min(filter_var_history_array, axis=1)
    filter_variance_max = np.max(filter_var_history_array, axis=1)
else:
    filter_variance_time_axis = np.array([])
    filter_variance_mean = np.array([])
    filter_variance_min = np.array([])
    filter_variance_max = np.array([])

# comparison_dir = os.path.join("comparison_logs", "filter_variance_histories")
# os.makedirs(comparison_dir, exist_ok=True)
# current_method_tag = "proposed4_8"
# current_method_label = "提案法4-7"
# current_color = "tab:red"
# current_variance_path = os.path.join(comparison_dir, f"{current_method_tag}.npz")

# if filter_var_history_array.size > 0:
#     np.savez(
#         current_variance_path,
#         time=filter_variance_time_axis,
#         per_speaker=filter_var_history_array,
#         mean=filter_variance_mean,
#         min=filter_variance_min,
#         max=filter_variance_max,
#         method=current_method_label,
#     )
#     print(f"フィルタ係数分散履歴を保存: {current_variance_path}")
# else:
#     print("フィルタ係数分散履歴が空のため、保存をスキップしました。")

# === 3.5. SDRとPESQの時間推移を計算 ===
print("\n--- 3.5. SDRとPESQの時間推移を計算 ---")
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

if len(ac_history) > 0:
    np.savez(
        comparison_result_path,
        ac_history=np.array(ac_history),
        ac_time=np.arange(len(ac_history)) * (hop_size / fs),
        sdr_history=np.array(sdr_history),
        pesq_history=np.array(pesq_history),
        sdr_time=np.array(time_centers),
        method_label="パワー+コヒーレンス",
        script_name=comparison_method_tag,
        change_time_s=change_time_s,
        is_non_stationary=is_non_stationary,
    )
    print(f"比較用履歴を保存しました: {comparison_result_path}")

# SDR/PESQデータは上記の比較用 npz にまとめて保存済み


def load_ac_history_npz(file_path):
    if not os.path.exists(file_path):
        return None, None
    with np.load(file_path) as data:
        if "ac_history" in data.files and "time" in data.files:
            return data["time"], data["ac_history"]
    return None, None


def load_sdr_pesq_npz(file_path):
    if not os.path.exists(file_path):
        return None, None, None
    with np.load(file_path) as data:
        required = {"time_centers", "sdr_history", "pesq_history"}
        if required.issubset(set(data.files)):
            return data["time_centers"], data["sdr_history"], data["pesq_history"]
    return None, None, None

# SDRとPESQのグラフ化（単独表示）
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

ax1.plot(time_centers, sdr_history, label=f'SDR ({tikhonov_label})', linewidth=1.5)
if is_non_stationary:
    ax1.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
ax1.set_ylabel('SDR [dB]')
ax1.set_title('Signal-to-Distortion Ratio (SDR) の時間推移')
ax1.text(0.98, 0.95, f'max_order={max_order}', transform=ax1.transAxes,
         ha='right', va='top', fontsize=9,
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
ax1.text(0.98, 0.88, f'leak_rate={leak_rate:.4f}', transform=ax1.transAxes,
         ha='right', va='top', fontsize=9,
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
ax1.grid(True)
ax1.legend()

ax2.plot(time_centers, pesq_history, label=f'PESQ ({tikhonov_label})', linewidth=1.5, color='orange')
if is_non_stationary:
    ax2.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
ax2.set_xlabel('時間 [s]')
ax2.set_ylabel('PESQ')
ax2.set_title('Perceptual Evaluation of Speech Quality (PESQ) の時間推移')
ax2.text(0.98, 0.95, f'leak_rate={leak_rate:.4f}', transform=ax2.transAxes,
         ha='right', va='top', fontsize=9,
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
ax2.grid(True)
ax2.legend()

plt.tight_layout()

# === 位相ずれの時間推移をグラフ化 ===
if len(phase_error_history) > 0:
    print("位相ずれの時間推移を描画中...")
    time_axis_phase = np.arange(len(phase_error_history)) * (hop_size / fs)
    
    fig_phase, ax_phase = plt.subplots(figsize=(10, 4))
    ax_phase.plot(time_axis_phase, phase_error_history, label='位相ずれ (度)', linewidth=1.5, color='blue')
    if is_non_stationary:
        ax_phase.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
    ax_phase.set_xlabel('時間 [s]')
    ax_phase.set_ylabel('位相ずれ [度]')
    ax_phase.set_title('ブライトゾーン目標信号からの位相ずれの時間推移 (パワー+コヒーレンス)')
    ax_phase.grid(True, alpha=0.3)
    ax_phase.legend()
    ax_phase.text(0.02, 0.95, f'平均: {np.mean(phase_error_history):.2f}°', 
                  transform=ax_phase.transAxes, fontsize=10, verticalalignment='top',
                  bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    fig_phase.tight_layout()
    
    # 比較ログへの保存
    phase_error_fig_path = os.path.join(comparison_logs_dir, f"{comparison_method_tag}_phase_error_timeseries.png")
    fig_phase.savefig(phase_error_fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig_phase)
    print(f"位相ずれグラフを保存: {phase_error_fig_path}")
    
    # NPZ へも保存
    phase_error_npz_path = os.path.join(comparison_logs_dir, f"{comparison_method_tag}_phase_error_timeseries.npz")
    np.savez(
        phase_error_npz_path,
        phase_error=np.array(phase_error_history),
        time=time_axis_phase,
        method_label="パワー+コヒーレンス",
        script_name=comparison_method_tag,
    )
    print(f"位相ずれデータを保存: {phase_error_npz_path}")

# === ステップサイズの推移を可視化 ===
if len(mu_amplitude_history) > 0 and len(mu_phase_history) > 0:
    print("ステップサイズの推移を描画中...")
    time_axis_mu = np.arange(len(mu_amplitude_history)) * hop_size / fs
    
    fig_mu, axes_mu = plt.subplots(4, 1, figsize=(12, 12))
    
    # 上段: 振幅ステップサイズ
    axes_mu[0].plot(time_axis_mu, mu_amplitude_history, 'b-', linewidth=1.5, alpha=0.8, label='振幅μ')
    if is_non_stationary:
        axes_mu[0].axvline(x=change_time_s, color='r', linestyle='--', alpha=0.5, label='環境変化')
    axes_mu[0].set_ylabel('振幅ステップサイズ μ_amp', fontsize=12)
    axes_mu[0].set_title('真値差分ベースのステップサイズ推移（位相比率動的調整）', 
                         fontsize=14, fontweight='bold')
    axes_mu[0].grid(True, alpha=0.3)
    axes_mu[0].legend(loc='best')
    axes_mu[0].set_xlim([0, T])
    # y軸の範囲を自動調整
    amp_min, amp_max = np.min(mu_amplitude_history), np.max(mu_amplitude_history)
    amp_margin = (amp_max - amp_min) * 0.05
    axes_mu[0].set_ylim([amp_min - amp_margin, amp_max + amp_margin])
    # 統計情報をテキストで表示
    amp_stats_text = f'Min: {amp_min:.4f}, Max: {amp_max:.4f}, Mean: {np.mean(mu_amplitude_history):.4f}'
    axes_mu[0].text(0.02, 0.98, amp_stats_text, transform=axes_mu[0].transAxes, 
                    fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 中段: 位相ステップサイズ
    axes_mu[1].plot(time_axis_mu, mu_phase_history, 'r-', linewidth=1.5, alpha=0.8, label='位相μ')
    if is_non_stationary:
        axes_mu[1].axvline(x=change_time_s, color='r', linestyle='--', alpha=0.5, label='環境変化')
    axes_mu[1].set_ylabel('位相ステップサイズ μ_phase', fontsize=12)
    axes_mu[1].grid(True, alpha=0.3)
    axes_mu[1].legend(loc='best')
    axes_mu[1].set_xlim([0, T])
    # y軸の範囲を自動調整
    phase_min, phase_max = np.min(mu_phase_history), np.max(mu_phase_history)
    phase_margin = (phase_max - phase_min) * 0.05
    axes_mu[1].set_ylim([phase_min - phase_margin, phase_max + phase_margin])
    # 統計情報をテキストで表示
    phase_stats_text = f'Min: {phase_min:.4f}, Max: {phase_max:.4f}, Mean: {np.mean(mu_phase_history):.4f}'
    axes_mu[1].text(0.02, 0.98, phase_stats_text, transform=axes_mu[1].transAxes, 
                    fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 第3段: ACに基づく位相ステップサイズ比率の動的調整
    if len(phase_ratio_history) > 0:
        axes_mu[2].plot(time_axis_mu, phase_ratio_history, 'm-', linewidth=2, alpha=0.8, label='位相/振幅比率')
        axes_mu[2].axhline(y=phase_ratio_initial, color='b', linestyle=':', alpha=0.5, linewidth=1, label=f'初期比率 ({phase_ratio_initial:.1f})')
        axes_mu[2].axhline(y=phase_ratio_converged, color='g', linestyle=':', alpha=0.5, linewidth=1, label=f'収束値 ({phase_ratio_converged:.1f})')
        if is_non_stationary:
            axes_mu[2].axvline(x=change_time_s, color='r', linestyle='--', alpha=0.5, label='環境変化')
        axes_mu[2].set_ylabel('位相/振幅ステップサイズ比率', fontsize=12)
        axes_mu[2].grid(True, alpha=0.3)
        axes_mu[2].legend(loc='best')
        axes_mu[2].set_xlim([0, T])
        ratio_min, ratio_max = np.min(phase_ratio_history), np.max(phase_ratio_history)
        ratio_margin = (ratio_max - ratio_min) * 0.05 if ratio_max > ratio_min else 0.1
        axes_mu[2].set_ylim([ratio_min - ratio_margin, ratio_max + ratio_margin])
        ratio_stats_text = f'Min: {ratio_min:.2f}, Max: {ratio_max:.2f}, Mean: {np.mean(phase_ratio_history):.2f}'
        axes_mu[2].text(0.02, 0.98, ratio_stats_text, transform=axes_mu[2].transAxes, 
                        fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 下段: 真値差分ベースのスケール係数
    if len(adaptive_scale_factor_history) > 0:
        # 実際の更新間隔はブロック単位で行われるため、
        # adaptive_update_blocks と hop_size/fs を掛け合わせた秒数を使用する。
        actual_update_interval = adaptive_update_blocks * hop_size / fs
        time_axis_scale = np.arange(len(adaptive_scale_factor_history)) * actual_update_interval
        axes_mu[3].plot(time_axis_scale, adaptive_scale_factor_history, 'g-', 
                       linewidth=1.5, alpha=0.8, label='真値差分ベーススケール係数')
        axes_mu[3].axhline(y=1.0, color='k', linestyle=':', alpha=0.3, linewidth=1)
        if is_non_stationary:
            axes_mu[3].axvline(x=change_time_s, color='r', linestyle='--', alpha=0.5, label='環境変化')
        axes_mu[3].set_xlabel('時間 [s]', fontsize=12)
        axes_mu[3].set_ylabel('スケール係数', fontsize=12)
        axes_mu[3].set_title('真値差分に基づく適応スケール係数', fontsize=12)
        axes_mu[3].grid(True, alpha=0.3)
        axes_mu[3].legend(loc='best')
        axes_mu[3].set_xlim([0, T])
        # y軸の範囲を自動調整
        scale_min, scale_max = np.min(adaptive_scale_factor_history), np.max(adaptive_scale_factor_history)
        scale_margin = max(scale_max - 1.0, 1.0 - scale_min) * 0.1
        axes_mu[3].set_ylim([scale_min - scale_margin, scale_max + scale_margin])
        # 統計情報をテキストで表示
        scale_stats_text = f'Min: {scale_min:.4f}, Max: {scale_max:.4f}, Mean: {np.mean(adaptive_scale_factor_history):.4f}'
        axes_mu[3].text(0.02, 0.98, scale_stats_text, transform=axes_mu[3].transAxes, 
                        fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    # plt.savefig('step_size_history_target_diff.png', dpi=300, bbox_inches='tight')
    # print("ステップサイズ推移グラフ保存: step_size_history_target_diff.png")

# === 4. シミュレーション結果の評価 ===
print("\n--- 4. シミュレーション結果の評価 ---")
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
plt.title('学習後のフィルタによる音響コントラストの周波数特性（非線形スケール係数制御）')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.tight_layout()

# --- 全体の平均性能の評価 ---
eval_lowcut = 100.0
eval_highcut = 1000.0
band_indices = np.where((freq_axis >= eval_lowcut) & (freq_axis <= eval_highcut))[0]
if len(band_indices) > 0:
    avg_contrast_in_band = np.mean(acoustic_contrast[band_indices])
    print(f"\n--- 全体の平均性能 ({eval_lowcut:.0f} - {eval_highcut:.0f} Hz) ---")
    print(f"平均音響コントラスト: {avg_contrast_in_band:.2f} dB")

print("\n--- 全体の平均性能 (時間領域・最終値) ---")
blocks_per_second = fs // hop_size
if len(ac_history) >= blocks_per_second:
    final_ac_time_domain = np.mean(ac_history[-blocks_per_second:])
    print(f"最終音響コントラスト (時間領域): {final_ac_time_domain:.2f} dB")
else:
    final_ac_time_domain = np.mean(ac_history)
    print(f"最終音響コントラスト (時間領域): {final_ac_time_domain:.2f} dB")

# === 5. 学習過程の可視化 ===
print("\n--- 5. 学習過程の可視化 ---")

# 収束速度の評価（AC値ベース、0dBを初期値として）
print("\n--- 収束速度の評価 (AC値ベース、0dB基準) ---")
ac_array = np.array(ac_history)
time_per_block = hop_size / fs

# 移動平均ウィンドウサイズ
moving_avg_window = 10

if is_non_stationary:
    # プラント変化時刻のブロックインデックス
    change_block_index = int(change_time_s / time_per_block)
    
    # プラント変化前の評価（0dBから最終値までの時定数）
    transient_period_ratio = 0.05
    start_eval_index = int(change_block_index * transient_period_ratio)
    
    if change_block_index - start_eval_index > moving_avg_window:
        ac_before = ac_array[start_eval_index:change_block_index]
        
        # 移動平均を計算
        ac_before_smooth = np.convolve(ac_before, np.ones(moving_avg_window)/moving_avg_window, mode='valid')
        
        AC_initial = 0.0  # 0dBを初期値とする
        final_ac_start_index = int(len(ac_before_smooth) * 0.8)
        AC_final = np.mean(ac_before_smooth[final_ac_start_index:])
        total_rise = AC_final - AC_initial
        AC_target = AC_initial + total_rise * (1 - 1 / np.e)
        convergence_indices = np.where(ac_before_smooth > AC_target)[0]
        
        if len(convergence_indices) > 0:
            # 移動平均により遅延した分を補正
            convergence_block_index = convergence_indices[0] + start_eval_index + (moving_avg_window // 2)
            convergence_time = convergence_block_index * time_per_block
            print(f"学習の時定数 (プラント変化前): {convergence_time:.4f} 秒  ({convergence_block_index} ブロック)")
            print(f"  初期AC: {AC_initial:.2f} dB -> 最終AC: {AC_final:.2f} dB (上昇量: {total_rise:.2f} dB)")
            print(f"  目標AC (63.2%): {AC_target:.2f} dB")
        else:
            print("プラント変化前: 収束が完了しなかったか、評価期間が短すぎます。")
    else:
        print("プラント変化前: 評価するにはデータが少なすぎます。")
    
    # プラント変化後の評価（一度最小値まで下がってから上昇する過程で時定数を計算）
    if len(ac_array) - change_block_index > moving_avg_window + 10:
        ac_after = ac_array[change_block_index:]
        
        # 移動平均を計算
        ac_after_smooth = np.convolve(ac_after, np.ones(moving_avg_window)/moving_avg_window, mode='valid')
        
        # 最初の156ブロック（約5秒）以内で最小値を探す（ACが下がりきった地点）
        search_window = min(156, len(ac_after_smooth) // 2)
        min_index = np.argmin(ac_after_smooth[:search_window])
        AC_min = ac_after_smooth[min_index]
        
        # 最小値以降のデータで時定数を計算
        ac_after_recovery = ac_after_smooth[min_index:]
        AC_initial_after = 0.0  # 0dBを初期値とする
        final_ac_start_index = int(len(ac_after_recovery) * 0.8)
        AC_final_after = np.mean(ac_after_recovery[final_ac_start_index:])
        total_rise_after = AC_final_after - AC_initial_after
        AC_target_after = AC_initial_after + total_rise_after * (1 - 1 / np.e)
        
        convergence_indices_after = np.where(ac_after_recovery > AC_target_after)[0]
        
        if len(convergence_indices_after) > 0:
            # プラント変化後のブロック数：最小値地点 + 収束地点
            convergence_block_relative = min_index + convergence_indices_after[0]
            convergence_time_after = convergence_block_relative * time_per_block
            absolute_time = change_time_s + convergence_time_after
                        
            print(f"\n学習の時定数 (プラント変化後、30秒地点から): {convergence_time_after:.4f} 秒  ({convergence_block_relative} ブロック)")
            print(f"  最小AC: {AC_min:.2f} dB (プラント変化後 {min_index * time_per_block:.2f} 秒)")
            print(f"  初期AC: {AC_initial_after:.2f} dB -> 最終AC: {AC_final_after:.2f} dB (上昇量: {total_rise_after:.2f} dB)")
            print(f"  目標AC (63.2%): {AC_target_after:.2f} dB")
        else:
            print("プラント変化後: 収束が完了しなかったか、評価期間が短すぎます。")
    else:
        print("プラント変化後: 評価するにはデータが少なすぎます。")
else:
    # 非定常でない場合（AC値ベース、0dBを初期値として）
    transient_period_ratio = 0.05
    start_eval_index = int(len(ac_array) * transient_period_ratio)
    
    # 移動平均ウィンドウサイズ
    moving_avg_window = 10
    
    if len(ac_array) - start_eval_index > moving_avg_window:
        ac_eval = ac_array[start_eval_index:]
        
        # 移動平均を計算
        ac_eval_smooth = np.convolve(ac_eval, np.ones(moving_avg_window)/moving_avg_window, mode='valid')
        
        AC_initial = 0.0  # 0dBを初期値とする
        final_ac_start_index = int(len(ac_eval_smooth) * 0.8)
        AC_final = np.mean(ac_eval_smooth[final_ac_start_index:])
        total_rise = AC_final - AC_initial
        AC_target = AC_initial + total_rise * (1 - 1 / np.e)
        convergence_indices = np.where(ac_eval_smooth > AC_target)[0]
        
        if len(convergence_indices) > 0:
            # 移動平均により遅延した分を補正
            convergence_block_index = convergence_indices[0] + start_eval_index + (moving_avg_window // 2)
            convergence_time = convergence_block_index * time_per_block
            print(f"学習の時定数: {convergence_time:.4f} 秒  ({convergence_block_index} ブロック)")
            print(f"  初期AC: {AC_initial:.2f} dB -> 最終AC: {AC_final:.2f} dB (上昇量: {total_rise:.2f} dB)")
            print(f"  目標AC (63.2%): {AC_target:.2f} dB")
        else:
            print("収束が完了しなかったか、評価期間が短すぎます。")
    else:
        print("評価するにはデータが少なすぎます。")

# 誤差の収束曲線
time_axis_err = np.arange(len(error_history_B)) * hop_size / fs
plt.figure(figsize=(8, 4))
plt.plot(time_axis_err, 10 * np.log10(np.maximum(epsilon, error_history_A)), label='ブライトゾーン誤差 $E_A$')
plt.plot(time_axis_err, 10 * np.log10(np.maximum(epsilon, error_history_B)), label=f'ダークゾーン誤差 $E_B$ (重み $\\alpha$={alpha})')
if is_non_stationary:
    plt.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
plt.title('学習中の誤差信号パワー（非線形スケール係数制御）')
plt.xlabel('時間 [s]')
plt.ylabel('誤差パワー [dB]')
plt.grid(True)
plt.legend()
plt.tight_layout()

# === 整合性メトリクスの推移 ===
if len(alignment_metric_history) > 0:
    print("整合性メトリクスの推移を描画中...")
    time_axis_alignment = np.arange(len(alignment_metric_history)) * hop_size / fs
    alignment_array = np.array(alignment_metric_history)
    moving_avg_window_alignment = min(10, len(alignment_array))
    if moving_avg_window_alignment >= 2:
        alignment_smooth = np.convolve(
            alignment_array,
            np.ones(moving_avg_window_alignment) / moving_avg_window_alignment,
            mode='valid'
        )
        alignment_time_smooth = time_axis_alignment[moving_avg_window_alignment - 1:]
    else:
        alignment_smooth = alignment_array
        alignment_time_smooth = time_axis_alignment

    plt.figure(figsize=(8, 4))
    plt.plot(time_axis_alignment, alignment_array, label='整合性メトリクス', color='teal', alpha=0.4, linewidth=1.0)
    if len(alignment_smooth) > 0:
        plt.plot(alignment_time_smooth, alignment_smooth, label=f'移動平均 ({moving_avg_window_alignment}点)', color='teal', linewidth=2.0)
    if is_non_stationary:
        plt.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
    plt.title('学習中の整合性メトリクスの推移')
    plt.xlabel('時間 [s]')
    plt.ylabel('整合性メトリクス')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    # plt.savefig('alignment_metric_history.png', dpi=300, bbox_inches='tight')
    # print('整合性メトリクス推移グラフ保存: alignment_metric_history.png')

# 学習後のフィルタ係数
plt.figure(figsize=(8, 4))
for j in range(n_speakers):
    if j == fixed_index:
        plt.plot(w_final[j, :], label=f'スピーカー {j+1} (固定)', linestyle='--')
    else:
        plt.plot(w_final[j, :], label=f'スピーカー {j+1}')
plt.title('学習後の適応フィルタ係数 (時間領域) - 非線形スケール係数制御')
plt.xlabel('タップ数')
plt.ylabel('係数値')
plt.grid(True)
plt.legend()
plt.tight_layout()

# === 6. 学習過程のAC推移を可視化 ===
print("\n--- 6. 学習過程のAC推移を可視化 ---")
plt.figure(figsize=(8, 4))
time_axis_ac = np.arange(len(ac_history)) * hop_size / fs

plt.plot(time_axis_ac, ac_history, label=f'音響コントラスト (AC, {tikhonov_label})', color='purple', linewidth=2)
if is_non_stationary:
    plt.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
plt.title('学習中の音響コントラスト(AC)の推移')
plt.xlabel('時間 [s]')
plt.ylabel('音響コントラスト [dB]')
plt.grid(True)
plt.legend()
plt.gca().text(0.98, 0.95, f'max_order={max_order}', transform=plt.gca().transAxes,
               ha='right', va='top', fontsize=9,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
plt.gca().text(0.98, 0.88, f'leak_rate={leak_rate:.4f}', transform=plt.gca().transAxes,
               ha='right', va='top', fontsize=9,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
plt.tight_layout()


# === Tikhonov正則化効果の数値レポート ===
print("\n" + "=" * 60)
print("【Tikhonov正則化 効果レポート】")
print("=" * 60)

if len(reg_to_data_grad_ratio_history) > 0:
    grad_ratio_arr = np.array(reg_to_data_grad_ratio_history)
    amp_ratio_arr = np.array(amp_update_reg_to_data_ratio_history)
    amp_data_arr = np.array(amp_update_data_history)
    amp_reg_arr = np.array(amp_update_reg_history)
    data_norm_arr = np.array(data_grad_norm_history)
    reg_norm_arr = np.array(reg_grad_norm_history)

    print("1) 勾配ノルム比 r = ||-lambda*W|| / ||-grad_A + alpha*grad_B||")
    print(f"  平均: {np.mean(grad_ratio_arr):.6e}")
    print(f"  中央値: {np.median(grad_ratio_arr):.6e}")
    print(f"  90パーセンタイル: {np.percentile(grad_ratio_arr, 90):.6e}")
    print(f"  最大: {np.max(grad_ratio_arr):.6e}")

    print("2) 振幅更新量の寄与分離 |mu*grad_amp|")
    print(f"  データ項 平均: {np.mean(amp_data_arr):.6e}")
    print(f"  正則化項 平均: {np.mean(amp_reg_arr):.6e}")
    print(f"  比率(正則化/データ) 平均: {np.mean(amp_ratio_arr):.6e}")
    print(f"  比率(正則化/データ) 中央値: {np.median(amp_ratio_arr):.6e}")
    print(f"  比率(正則化/データ) 最大: {np.max(amp_ratio_arr):.6e}")

#     report_path = os.path.join(comparison_logs_dir, f"tikhonov_effect_report_{tikhonov_tag}.npz")
#     np.savez(
#         report_path,
#         leak_rate=leak_rate,
#         reg_to_data_grad_ratio=grad_ratio_arr,
#         amp_update_data=amp_data_arr,
#         amp_update_reg=amp_reg_arr,
#         amp_update_reg_to_data_ratio=amp_ratio_arr,
#         data_grad_norm=data_norm_arr,
#         reg_grad_norm=reg_norm_arr,
#         time=np.arange(len(grad_ratio_arr)) * (hop_size / fs),
#     )
#     print(f"レポート保存: {report_path}")
else:
    print("診断データが空のため、Tikhonov効果レポートを作成できませんでした。")

print("=" * 60)


# === 25~30秒間の平均性能を計算 ===
print("\n" + "=" * 60)
print("【25~30秒間の平均性能】")
print("=" * 60)

# ACの25~30秒間
ac_sample_rate = fs / hop_size  # サンプル/秒
ac_samples_25s = int(25 * ac_sample_rate)  # 25秒のサンプル数
ac_samples_30s = int(30 * ac_sample_rate)  # 30秒のサンプル数
if len(ac_history) >= ac_samples_30s:
    ac_25_30s = np.mean(ac_history[ac_samples_25s:ac_samples_30s])
    print(f"AC (25~30秒): {ac_25_30s:.2f} dB")
elif len(ac_history) >= ac_samples_25s:
    ac_after_25s = np.mean(ac_history[ac_samples_25s:])
    print(f"AC (25秒以降): {ac_after_25s:.2f} dB (30秒未満のデータ)")
else:
    print(f"AC (25~30秒): データ不足 (25秒未満のデータ)")

# SDR/PESQの25~30秒間
sdr_pesq_sample_rate = 1.0 / (hop_length / fs)  # サンプル/秒
sdr_pesq_samples_25s = int(25 * sdr_pesq_sample_rate)  # 25秒のサンプル数
sdr_pesq_samples_30s = int(30 * sdr_pesq_sample_rate)  # 30秒のサンプル数
if len(sdr_history) >= sdr_pesq_samples_30s:
    sdr_25_30s = np.mean(sdr_history[sdr_pesq_samples_25s:sdr_pesq_samples_30s])
    pesq_25_30s = np.mean(pesq_history[sdr_pesq_samples_25s:sdr_pesq_samples_30s])
    print(f"SDR (25~30秒): {sdr_25_30s:.2f} dB")
    print(f"PESQ (25~30秒): {pesq_25_30s:.3f}")
elif len(sdr_history) >= sdr_pesq_samples_25s:
    sdr_after_25s = np.mean(sdr_history[sdr_pesq_samples_25s:])
    pesq_after_25s = np.mean(pesq_history[sdr_pesq_samples_25s:])
    print(f"SDR (25秒以降): {sdr_after_25s:.2f} dB (30秒未満のデータ)")
    print(f"PESQ (25秒以降): {pesq_after_25s:.3f} (30秒未満のデータ)")
else:
    print(f"SDR/PESQ (25~30秒): データ不足 (25秒未満のデータ)")

print("=" * 60)

# === 最後の5秒間の平均性能を計算 ===
print("\n" + "=" * 60)
print("【最後の5秒間の平均性能】")
print("=" * 60)

# ACの最後の5秒間（ac_historyはhop_size/fs秒ごとのサンプル）
ac_sample_rate = fs / hop_size  # サンプル/秒
ac_samples_5s = int(5 * ac_sample_rate)  # 5秒分のサンプル数
if len(ac_history) >= ac_samples_5s:
    ac_final_5s = np.mean(ac_history[-ac_samples_5s:])
    print(f"AC (最後の5秒): {ac_final_5s:.2f} dB")
else:
    ac_final_all = np.mean(ac_history)
    print(f"AC (全期間): {ac_final_all:.2f} dB (5秒未満のデータ)")

# SDR/PESQの最後の5秒間（0.5秒ごとのサンプル）
sdr_pesq_sample_rate = 1.0 / (hop_length / fs)  # サンプル/秒
sdr_pesq_samples_5s = int(5 * sdr_pesq_sample_rate)  # 5秒分のサンプル数
if len(sdr_history) >= sdr_pesq_samples_5s:
    sdr_final_5s = np.mean(sdr_history[-sdr_pesq_samples_5s:])
    pesq_final_5s = np.mean(pesq_history[-sdr_pesq_samples_5s:])
    print(f"SDR (最後の5秒): {sdr_final_5s:.2f} dB")
    print(f"PESQ (最後の5秒): {pesq_final_5s:.3f}")
else:
    sdr_final_all = np.mean(sdr_history)
    pesq_final_all = np.mean(pesq_history)
    print(f"SDR (全期間): {sdr_final_all:.2f} dB (5秒未満のデータ)")
    print(f"PESQ (全期間): {pesq_final_all:.3f} (5秒未満のデータ)")

# === 勾配ノルムの可視化と保存 ===
if len(grad_A_normalized_norm_history) > 0:
    print("勾配ノルムの時間推移を描画・保存中...")
    time_axis_grad = np.arange(len(grad_A_normalized_norm_history)) * hop_size / fs
    fig_grad, axg = plt.subplots(figsize=(10, 4))
    axg.plot(time_axis_grad, grad_A_normalized_norm_history, label='||grad_A / denom_A_safe||', linewidth=1.5)
    axg.plot(time_axis_grad, grad_B_normalized_norm_history, label='||grad_B / denom_B_safe||', linewidth=1.5)
    axg.plot(time_axis_grad, grad_A_coherence_norm_history, label='||grad_A_coherence||', linewidth=1.5)
    axg.plot(time_axis_grad, grad_complex_norm_history, label='||normalized_combined_grad||', linewidth=1.2, linestyle=':')
    if is_non_stationary:
        axg.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
    axg.set_xlabel('時間 [s]')
    axg.set_ylabel('勾配ノルム (L2)')
    axg.set_title('正規化後 grad_A / denom_A_safe, grad_B / denom_B_safe のノルムの時間推移')
    axg.grid(True)
    axg.legend()
    fig_grad.tight_layout()

    grad_dir = os.path.join(comparison_logs_dir, "grad_timeseries")
    os.makedirs(grad_dir, exist_ok=True)
    grad_fig_path = os.path.join(grad_dir, f"{comparison_method_tag}_grad_AB_timeseries.png")
    fig_grad.savefig(grad_fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig_grad)

    grad_npz_path = os.path.join(grad_dir, f"{comparison_method_tag}_grad_AB_timeseries.npz")
    np.savez(grad_npz_path,
             time=time_axis_grad,
             grad_A_normalized_norm=np.array(grad_A_normalized_norm_history),
             grad_B_normalized_norm=np.array(grad_B_normalized_norm_history),
             grad_A_coherence_norm=np.array(grad_A_coherence_norm_history),
             grad_complex_norm=np.array(grad_complex_norm_history))
    print(f"勾配ノルムの時系列を保存: {grad_fig_path}")
    print(f"勾配ノルムデータを保存: {grad_npz_path}")

    # ----- 追加: 生の勾配ノルム (grad_A, grad_B, grad_A_coherence) を重ねてプロット -----
    if len(grad_A_norm_history) > 0:
        print("生の勾配ノルムの時間推移を描画・保存中...")
        time_axis_grad_raw = np.arange(len(grad_A_norm_history)) * hop_size / fs
        fig_grad_raw, axg_raw = plt.subplots(figsize=(10, 4))
        axg_raw.plot(time_axis_grad_raw, grad_A_norm_history, label='||grad_A||', linewidth=1.5, color='C0')
        axg_raw.plot(time_axis_grad_raw, grad_B_norm_history, label='||grad_B||', linewidth=1.5, color='C1')
        axg_raw.plot(time_axis_grad_raw, grad_A_coherence_norm_history, label='||grad_A_coherence||', linewidth=1.5, color='C2')
        axg_raw.plot(time_axis_grad_raw, grad_complex_norm_history, label='||normalized_combined_grad||', linewidth=1.2, linestyle=':', color='C3')
        if is_non_stationary:
            axg_raw.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
        axg_raw.set_xlabel('時間 [s]')
        axg_raw.set_ylabel('勾配ノルム (L2)')
        axg_raw.set_title('生の勾配ノルムの時間推移 (||grad_A||, ||grad_B||, ||grad_A_coherence||)')
        axg_raw.grid(True)
        axg_raw.legend()
        fig_grad_raw.tight_layout()

        grad_raw_fig_path = os.path.join(grad_dir, f"{comparison_method_tag}_grad_raw_timeseries.png")
        fig_grad_raw.savefig(grad_raw_fig_path, dpi=150, bbox_inches='tight')
        plt.close(fig_grad_raw)

        grad_raw_npz_path = os.path.join(grad_dir, f"{comparison_method_tag}_grad_raw_timeseries.npz")
        np.savez(grad_raw_npz_path,
             time=time_axis_grad_raw,
             grad_A_norm=np.array(grad_A_norm_history),
             grad_B_norm=np.array(grad_B_norm_history),
             grad_A_coherence_norm=np.array(grad_A_coherence_norm_history),
             grad_complex_norm=np.array(grad_complex_norm_history))
        print(f"生の勾配ノルムの時系列を保存: {grad_raw_fig_path}")
        print(f"生の勾配ノルムデータを保存: {grad_raw_npz_path}")

plt.show()

print("\n" + "="*80)
print("非線形スケール係数制御によるシミュレーション完了")
print("="*80)
