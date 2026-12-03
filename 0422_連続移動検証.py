import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import builtins
import pyroomacoustics as pra
import time
from scipy.fft import fft, ifft
import japanize_matplotlib # 日本語表示を有効化
from scipy.signal import butter, lfilter
from pesq import pesq
import mir_eval
from scipy.io import wavfile  # ★★★ 音声ファイル保存用に追加 ★★★

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
show_main_graphs_only = True
builtins.print = lambda *args, **kwargs: None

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

# --- サウンドゾーンの移動設定 ---
zone_motion_speed = 0.01  # 30秒以降の移動速度 [m/s]
zone_motion_stop_distance = 0.28  # ここで移動を停止する距離 [m]
stop_after_reaching_distance = True  # True: 0.28m到達で停止, False: 実験終了まで連続移動

def get_zone_shift_y(current_time: float) -> float:
    if not is_non_stationary or current_time < change_time_s:
        return 0.0

    elapsed_time = current_time - change_time_s
    zone_shift_y = elapsed_time * zone_motion_speed

    if stop_after_reaching_distance:
        zone_shift_y = min(zone_shift_y, zone_motion_stop_distance)

    return zone_shift_y

def build_zone_mic_locations(zone_shift_y: float):
    bright_center = bright_zone_center_1 + np.array([0.0, zone_shift_y, 0.0])
    dark_center = dark_zone_center_1 + np.array([0.0, zone_shift_y, 0.0])
    points_A = np.array([
        bright_center[0] + mic_line_B,
        np.full(M_B, bright_center[1]),
        np.full(M_B, bright_center[2])
    ]).T
    points_B = np.array([
        dark_center[0] + mic_line_D,
        np.full(M_D, dark_center[1]),
        np.full(M_D, dark_center[2])
    ]).T
    return np.vstack((points_A, points_B))

mic_locations = build_zone_mic_locations(0.0)


L = 128
L_fft = 2 * L
hop_size = L

def get_per_mic_rir(s_all_mics, n_speakers, M_zone, max_len):
    s_per_mic = np.zeros((M_zone, n_speakers, max_len))
    for m_idx in range(M_zone):
        for s_idx in range(n_speakers):
            rir = s_all_mics[m_idx][s_idx]
            len_to_copy = min(len(rir), max_len)
            s_per_mic[m_idx, s_idx, :len_to_copy] = rir[:len_to_copy]
    return s_per_mic

def compute_true_transfer_functions(zone_shift_y: float, max_len: int):
    """指定したゾーン位置に対する真値の伝達関数を直接波モデルで作成する"""
    mic_locations_current = build_zone_mic_locations(zone_shift_y)
    n_mics_current = mic_locations_current.shape[0]
    rir_all = [[None for _ in range(n_speakers)] for _ in range(n_mics_current)]

    for mic_idx, mic_pos in enumerate(mic_locations_current):
        for src_idx, src_pos in enumerate(speaker_positions):
            distance = np.linalg.norm(mic_pos - src_pos)
            safe_distance = max(distance, 1e-9)
            delay_samples = distance * fs / c
            delay_floor = int(np.floor(delay_samples))
            delay_frac = delay_samples - delay_floor
            rir = np.zeros(max_len)
            gain = 1.0 / (4.0 * np.pi * safe_distance)
            if delay_floor < max_len:
                rir[delay_floor] += gain * (1.0 - delay_frac)
            if delay_floor + 1 < max_len:
                rir[delay_floor + 1] += gain * delay_frac
            rir_all[mic_idx][src_idx] = rir

    return (
        get_per_mic_rir(rir_all[:M_B], n_speakers, M_B, max_len),
        get_per_mic_rir(rir_all[M_B:], n_speakers, M_D, max_len),
    )

max_len_L = L

S_A1, S_B1 = compute_true_transfer_functions(0.0, max_len_L)

# マイクごとの周波数伝達関数
H_A1_true = fft(S_A1, n=L_fft, axis=2)
H_B1_true = fft(S_B1, n=L_fft, axis=2)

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
target_alignment_ratio = 0.08  # 目標差分比(最適値)
alignment_sensitivity = 2.0    # 感度(2.0に設定)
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

# # === 制御難易度の数式的分析 ===
# print("\n--- ブライトゾーンとダークゾーンの制御難易度分析 ---")

# def analyze_control_difficulty(H_A, H_B, control_band_indices):
#     """
#     伝達関数行列の制御難易度を数式的に分析
    
#     Parameters:
#     -----------
#     H_A : ndarray (M_B, n_speakers, L_fft)
#         ブライトゾーンの伝達関数
#     H_B : ndarray (M_D, n_speakers, L_fft)
#         ダークゾーンの伝達関数
#     control_band_indices : ndarray
#         制御周波数帯域のインデックス
    
#     Returns:
#     --------
#     results : dict
#         分析結果
#     """
#     results = {
#         'condition_number_A': [],
#         'condition_number_B': [],
#         'singular_values_A': [],
#         'singular_values_B': [],
#         'gradient_norm_ratio': [],
#         'sensitivity_ratio': [],
#         'frequencies': []
#     }
    
#     M_B, n_spk, _ = H_A.shape
#     M_D = H_B.shape[0]
    
#     # 制御帯域内の各周波数ビンで分析
#     for k in control_band_indices[:len(control_band_indices)//2]:  # 正の周波数のみ
#         freq = freqs_full[k]
#         results['frequencies'].append(freq)
        
#         # 各ゾーンの伝達関数行列 (マイク × スピーカー)
#         H_A_k = H_A[:, :, k]  # (M_B, n_speakers)
#         H_B_k = H_B[:, :, k]  # (M_D, n_speakers)
        
#         # 1. 条件数 (Condition Number)
#         # 条件数が大きい = 制御が難しい（数値的に不安定）
#         try:
#             cond_A = np.linalg.cond(H_A_k)
#             cond_B = np.linalg.cond(H_B_k)
#             results['condition_number_A'].append(cond_A)
#             results['condition_number_B'].append(cond_B)
#         except:
#             results['condition_number_A'].append(np.nan)
#             results['condition_number_B'].append(np.nan)
        
#         # 2. 特異値分解 (SVD)
#         # 最小特異値が小さい = 制御が難しい方向が存在
#         try:
#             U_A, S_A, Vh_A = np.linalg.svd(H_A_k)
#             U_B, S_B, Vh_B = np.linalg.svd(H_B_k)
#             results['singular_values_A'].append(S_A)
#             results['singular_values_B'].append(S_B)
#         except:
#             results['singular_values_A'].append(None)
#             results['singular_values_B'].append(None)
        
#         # 3. 勾配ノルム比（感度分析）
#         # テスト用のフィルタ更新量
#         delta_W = np.random.randn(n_spk) + 1j * np.random.randn(n_spk)
#         delta_W = delta_W / np.linalg.norm(delta_W)  # 正規化
        
#         # フィルタ更新による音圧変化
#         delta_P_A = H_A_k @ delta_W  # (M_B,)
#         delta_P_B = H_B_k @ delta_W  # (M_D,)
        
#         # 音圧変化のノルム（勾配の大きさ）
#         norm_grad_A = np.linalg.norm(delta_P_A)
#         norm_grad_B = np.linalg.norm(delta_P_B)
        
#         if norm_grad_B > 1e-10:
#             grad_ratio = norm_grad_A / norm_grad_B
#         else:
#             grad_ratio = np.inf
#         results['gradient_norm_ratio'].append(grad_ratio)
        
#         # 4. 誤差感度（同じ更新量に対する誤差変化）
#         # 目標: ブライトゾーンは大きく、ダークゾーンは小さく
#         # 同じフィルタ更新で達成しやすいかどうか
#         target_P_A = np.ones(M_B)  # ブライトゾーンの理想音圧
#         target_P_B = np.zeros(M_D)  # ダークゾーンの理想音圧（消音）
        
#         # フィルタ更新前の誤差（仮にゼロフィルタから開始）
#         error_A_before = np.linalg.norm(target_P_A)
#         error_B_before = np.linalg.norm(target_P_B)
        
#         # フィルタ更新後の誤差
#         error_A_after = np.linalg.norm(target_P_A - delta_P_A)
#         error_B_after = np.linalg.norm(target_P_B - delta_P_B)
        
#         # 誤差減少率
#         error_reduction_A = (error_A_before - error_A_after) / (error_A_before + 1e-10)
#         error_reduction_B = (error_B_before - error_B_after) / (error_B_before + 1e-10)
        
#         # ダークゾーンの方が誤差が減りにくい = 制御が難しい
#         if abs(error_reduction_B) > 1e-10:
#             sensitivity_ratio = abs(error_reduction_A) / abs(error_reduction_B)
#         else:
#             sensitivity_ratio = np.inf
#         results['sensitivity_ratio'].append(sensitivity_ratio)
    
#     return results

# def analyze_dark_zone_nulling_difficulty(H_A, H_B, control_band_indices):
#     """
#     ダークゾーンの消音（ヌル形成）が難しい理由を数式的に分析
    
#     理論的背景:
#     -----------
#     ダークゾーンで完全消音を達成するには、以下の条件が必要:
#         H_B @ w = 0  (すべてのマイクで音圧ゼロ)
    
#     これは H_B のヌル空間 (null space) に w が含まれる必要がある。
#     しかし同時に、ブライトゾーンでは音圧を大きくする必要:
#         H_A @ w ≠ 0  (できるだけ大きく)
    
#     この2つの条件は一般に矛盾する → 完全消音は達成不可能
    
#     Parameters:
#     -----------
#     H_A : ndarray
#         ブライトゾーン伝達関数
#     H_B : ndarray
#         ダークゾーン伝達関数
#     control_band_indices : ndarray
#         制御周波数帯域
    
#     Returns:
#     --------
#     analysis : dict
#         分析結果
#     """
#     results = {
#         'null_space_dim': [],           # ヌル空間の次元
#         'achievable_attenuation': [],   # 理論的に達成可能な減衰量
#         'interference_ratio': [],       # ブライトゾーンとの干渉度
#         'spatial_correlation': [],      # ゾーン間の空間相関
#         'controllability_index': [],    # 制御可能性指標
#         'frequencies': []
#     }
    
#     M_B, n_spk, _ = H_A.shape
#     M_D = H_B.shape[0]
    
#     for k in control_band_indices[:len(control_band_indices)//2]:
#         freq = freqs_full[k]
#         results['frequencies'].append(freq)
        
#         H_A_k = H_A[:, :, k]  # (M_B, n_speakers)
#         H_B_k = H_B[:, :, k]  # (M_D, n_speakers)
        
#         # === 1. ヌル空間の次元解析 ===
#         # rank(H_B) < n_speakers ならヌル空間が存在
#         # dim(null space) = n_speakers - rank(H_B)
#         try:
#             rank_B = np.linalg.matrix_rank(H_B_k, tol=1e-6)
#             null_dim = n_spk - rank_B
#             results['null_space_dim'].append(null_dim)
#         except:
#             results['null_space_dim'].append(0)
        
#         # === 2. 理論的達成可能減衰量 ===
#         # 最小二乗解での残差から評価
#         # min ||H_B @ w||^2 subject to ||H_A @ w||^2 = const
#         try:
#             # SVDによる解析
#             U_B, S_B, Vh_B = np.linalg.svd(H_B_k, full_matrices=True)
            
#             # 最小特異値が小さい → 消音しやすい方向が存在
#             # しかしその方向がブライトゾーンと干渉する可能性
#             min_sv_B = S_B[-1] if len(S_B) > 0 else 1.0
            
#             # 理論的減衰量 (dB): 最小特異値が小さいほど大きい
#             if min_sv_B > 1e-10:
#                 max_attenuation_db = -20 * np.log10(min_sv_B)
#             else:
#                 max_attenuation_db = 200.0  # 非常に大きい減衰
            
#             results['achievable_attenuation'].append(max_attenuation_db)
#         except:
#             results['achievable_attenuation'].append(0.0)
        
#         # === 3. ブライトゾーンとの干渉度 ===
#         # ダークゾーンのヌル空間とブライトゾーンの制御方向の内積
#         try:
#             # ダークゾーンの最小特異値方向（最も消音しやすい方向）
#             _, _, Vh_B = np.linalg.svd(H_B_k)
#             null_direction = Vh_B[-1, :].conj()  # 最小特異値の右特異ベクトル
            
#             # この方向でブライトゾーンの音圧がどうなるか
#             bright_response = H_A_k @ null_direction
#             bright_power = np.linalg.norm(bright_response)**2
            
#             # 理想的にはブライトゾーンでも音圧が大きい方が良い
#             # 小さい → 干渉が大きい（トレードオフが厳しい）
#             interference = 1.0 / (bright_power + 1e-10)
#             results['interference_ratio'].append(interference)
#         except:
#             results['interference_ratio'].append(np.inf)
        
#         # === 4. 空間相関 ===
#         # ブライトゾーンとダークゾーンの伝達関数の相関
#         try:
#             # 各スピーカーからの伝達関数ベクトル
#             # 相関が高い → 独立に制御できない
#             H_A_flat = H_A_k.T.flatten()  # 全ての伝達関数を1次元化
#             H_B_flat = H_B_k.T.flatten()
            
#             correlation = np.abs(np.vdot(H_A_flat, H_B_flat)) / (
#                 np.linalg.norm(H_A_flat) * np.linalg.norm(H_B_flat) + 1e-10
#             )
#             results['spatial_correlation'].append(correlation)
#         except:
#             results['spatial_correlation'].append(0.0)
        
#         # === 5. 制御可能性指標 ===
#         # Acoustic Contrast の理論上限を推定
#         # AC_max ≈ 10*log10(P_A_max / P_B_min)
#         try:
#             # ブライトゾーンの最大音圧（最大特異値方向）
#             U_A, S_A, _ = np.linalg.svd(H_A_k)
#             max_sv_A = S_A[0] if len(S_A) > 0 else 1.0
            
#             # ダークゾーンの最小音圧（最小特異値方向）
#             min_sv_B = S_B[-1] if len(S_B) > 0 else 1.0
            
#             # 理論的最大AC (dB)
#             # ただし、この方向が一致しない場合は達成不可能
#             theoretical_max_ac = 20 * np.log10((max_sv_A + 1e-10) / (min_sv_B + 1e-10))
#             results['controllability_index'].append(theoretical_max_ac)
#         except:
#             results['controllability_index'].append(0.0)
    
#     return results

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

# # === 制御難易度分析を実行（周波数帯域設定後） ===
# analysis_results = analyze_control_difficulty(H_A1_true, H_B1_true, pos_band_indices)

# # 結果の統計表示
# print("\n=== 制御難易度の統計（制御帯域: 100-1000 Hz）===")
# print(f"周波数ビン数: {len(analysis_results['frequencies'])}")

# if len(analysis_results['condition_number_A']) > 0:
#     cond_A_mean = np.nanmean(analysis_results['condition_number_A'])
#     cond_B_mean = np.nanmean(analysis_results['condition_number_B'])
#     print(f"\n1. 条件数 (Condition Number)")
#     print(f"   ブライトゾーン平均: {cond_A_mean:.2e}")
#     print(f"   ダークゾーン平均: {cond_B_mean:.2e}")
#     print(f"   比率 (Dark/Bright): {cond_B_mean/cond_A_mean:.2f}")
#     print(f"   → 条件数が大きいほど制御が難しい（数値的に不安定）")

# if len(analysis_results['singular_values_A']) > 0:
#     # 最小特異値の平均
#     min_sv_A = np.mean([np.min(sv) for sv in analysis_results['singular_values_A'] if sv is not None])
#     min_sv_B = np.mean([np.min(sv) for sv in analysis_results['singular_values_B'] if sv is not None])
#     max_sv_A = np.mean([np.max(sv) for sv in analysis_results['singular_values_A'] if sv is not None])
#     max_sv_B = np.mean([np.max(sv) for sv in analysis_results['singular_values_B'] if sv is not None])
    
#     print(f"\n2. 特異値 (Singular Values)")
#     print(f"   ブライトゾーン: 最大={max_sv_A:.2e}, 最小={min_sv_A:.2e}, 比={max_sv_A/min_sv_A:.2f}")
#     print(f"   ダークゾーン: 最大={max_sv_B:.2e}, 最小={min_sv_B:.2e}, 比={max_sv_B/min_sv_B:.2f}")
#     print(f"   最小特異値比 (Bright/Dark): {min_sv_A/min_sv_B:.2f}")
#     print(f"   → 最小特異値が小さいほど制御が難しい方向が存在")

# if len(analysis_results['gradient_norm_ratio']) > 0:
#     grad_ratio_mean = np.nanmean(analysis_results['gradient_norm_ratio'])
#     print(f"\n3. 勾配ノルム比 (Gradient Norm Ratio)")
#     print(f"   平均 (Bright/Dark): {grad_ratio_mean:.2f}")
#     print(f"   → 同じフィルタ更新量に対する音圧変化の比")
#     print(f"   → 比が大きい = ブライトゾーンの方が制御しやすい")

# if len(analysis_results['sensitivity_ratio']) > 0:
#     sens_ratio_mean = np.nanmean([s for s in analysis_results['sensitivity_ratio'] if not np.isinf(s)])
#     print(f"\n4. 誤差感度比 (Error Sensitivity Ratio)")
#     print(f"   平均 (Bright/Dark): {sens_ratio_mean:.2f}")
#     print(f"   → 同じフィルタ更新量に対する誤差減少率の比")
#     print(f"   → 比が大きい = ダークゾーンの方が誤差を減らしにくい")

# print("\n=== 結論 ===")
# if len(analysis_results['condition_number_A']) > 0:
#     if cond_B_mean > cond_A_mean:
#         print(f"✓ ダークゾーンの条件数が {cond_B_mean/cond_A_mean:.2f}倍大きい → 数値的に不安定")
#     else:
#         print(f"✓ ブライトゾーンの条件数が {cond_A_mean/cond_B_mean:.2f}倍大きい → ブライトゾーンの方が不安定")

# if len(analysis_results['gradient_norm_ratio']) > 0:
#     if grad_ratio_mean > 1.0:
#         print(f"✓ ブライトゾーンの勾配が {grad_ratio_mean:.2f}倍大きい → ブライトゾーンの方が感度が高い")
#     else:
#         print(f"✓ ダークゾーンの勾配が {1.0/grad_ratio_mean:.2f}倍大きい → ダークゾーンの方が感度が高い")

# print(f"\n推奨alpha値: {max(1.0, cond_B_mean/cond_A_mean):.1f} - {max(1.0, sens_ratio_mean):.1f}")
# print("="*80)

# # === ダークゾーン消音の難しさを数式的に分析 ===
# print("\n--- ダークゾーン消音の難しさの数式的分析 ---")
# dark_zone_analysis = analyze_dark_zone_nulling_difficulty(H_A1_true, H_B1_true, pos_band_indices)

# print("\n=== ダークゾーン消音が難しい理由（数式的解析）===")
# print(f"周波数ビン数: {len(dark_zone_analysis['frequencies'])}")

# if len(dark_zone_analysis['null_space_dim']) > 0:
#     avg_null_dim = np.mean(dark_zone_analysis['null_space_dim'])
#     print(f"\n1. ヌル空間の次元")
#     print(f"   平均次元: {avg_null_dim:.2f}")
#     print(f"   スピーカー数: {n_speakers}")
#     print(f"   ダークゾーンマイク数: {M_D}")
#     print(f"   → ヌル空間次元 = スピーカー数 - rank(H_B)")
#     print(f"   → 次元が0に近い = 完全消音がほぼ不可能")
    
#     null_exists = np.sum(np.array(dark_zone_analysis['null_space_dim']) > 0)
#     print(f"   ヌル空間が存在する周波数: {null_exists}/{len(dark_zone_analysis['null_space_dim'])}")

# if len(dark_zone_analysis['achievable_attenuation']) > 0:
#     avg_atten = np.mean([a for a in dark_zone_analysis['achievable_attenuation'] if a < 100])
#     print(f"\n2. 理論的達成可能減衰量")
#     print(f"   平均: {avg_atten:.2f} dB")
#     print(f"   → 最小特異値に基づく理論上限")
#     print(f"   → 実際のACはこれより小さくなる")

# if len(dark_zone_analysis['interference_ratio']) > 0:
#     avg_interference = np.nanmean([i for i in dark_zone_analysis['interference_ratio'] if not np.isinf(i)])
#     print(f"\n3. ブライトゾーンとの干渉度")
#     print(f"   平均干渉度: {avg_interference:.2e}")
#     print(f"   → 大きいほど、ダークゾーン消音とブライト音圧が干渉")
#     print(f"   → トレードオフが厳しい")

# if len(dark_zone_analysis['spatial_correlation']) > 0:
#     avg_corr = np.mean(dark_zone_analysis['spatial_correlation'])
#     print(f"\n4. ゾーン間空間相関")
#     print(f"   平均相関: {avg_corr:.4f}")
#     print(f"   → 1に近い = 両ゾーンの伝達関数が似ている")
#     print(f"   → 独立に制御することが困難")

# if len(dark_zone_analysis['controllability_index']) > 0:
#     avg_ac_limit = np.mean(dark_zone_analysis['controllability_index'])
#     print(f"\n5. 理論的最大音響コントラスト")
#     print(f"   平均: {avg_ac_limit:.2f} dB")
#     print(f"   → 最適な方向を選んだ場合の理論上限")
#     print(f"   → 実際は方向の不一致により更に低下")

# print("\n=== 数式的結論 ===")
# print("ダークゾーン消音の難しさの要因:")
# print("1. ヌル空間の不在: H_B @ w = 0 を満たす w がほぼ存在しない")
# print("2. 制約の矛盾: H_A @ w を大きく、H_B @ w を小さく、は同時に困難")
# print("3. 空間相関: 両ゾーンの伝達関数が相関 → 独立制御不可")
# print("4. 干渉: 消音に有効な方向がブライトゾーンの音圧も下げる")
# print("\n数式表現:")
# print("  目的: min ||H_B @ w||²  subject to  ||H_A @ w||² = C (定数)")
# print("  問題: この最適化問題の解が、H_A, H_B の特性により制限される")
# print("="*80)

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


def analyze_frequency_phase_alignment(reference_signal: np.ndarray,
                                       output_signal: np.ndarray,
                                       fs: int,
                                       change_time: float,
                                       window_length: int,
                                       hop_length: int,
                                       freq_low: float,
                                       freq_high: float):
    """ブライトゾーンの参照信号と出力信号の位相・振幅差を周波数別に解析する"""
    if window_length <= 0 or hop_length <= 0:
        return None
    if len(reference_signal) < window_length or len(output_signal) < window_length:
        return None

    window = np.hanning(window_length)
    n_fft = window_length
    freqs = np.fft.rfftfreq(n_fft, d=1 / fs)
    band_mask = (freqs >= freq_low) & (freqs <= freq_high)
    if not np.any(band_mask):
        return None

    eps = 1e-9
    pre_phase, post_phase = [], []
    pre_amp, post_amp = [], []

    for start_idx in range(0, len(reference_signal) - window_length + 1, hop_length):
        end_idx = start_idx + window_length
        ref_slice = reference_signal[start_idx:end_idx] * window
        out_slice = output_signal[start_idx:end_idx] * window

        ref_fft = np.fft.rfft(ref_slice, n=n_fft)
        out_fft = np.fft.rfft(out_slice, n=n_fft)

        phase_diff = np.angle(out_fft * np.conj(ref_fft))
        amp_ratio_db = 20 * np.log10((np.abs(out_fft) + eps) / (np.abs(ref_fft) + eps))

        center_time = (start_idx + end_idx) / 2 / fs
        if center_time < change_time:
            pre_phase.append(phase_diff)
            pre_amp.append(amp_ratio_db)
        else:
            post_phase.append(phase_diff)
            post_amp.append(amp_ratio_db)

    def _stack_or_none(seq):
        return np.stack(seq, axis=0) if len(seq) > 0 else None

    return {
        "freqs": freqs,
        "band_mask": band_mask,
        "pre_phase": _stack_or_none(pre_phase),
        "post_phase": _stack_or_none(post_phase),
        "pre_amp": _stack_or_none(pre_amp),
        "post_amp": _stack_or_none(post_amp),
    }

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
dark_output_signal_full = []

# 極座標分離学習の統計記録用
amplitude_update_history = []
phase_update_history = []

# ステップサイズの履歴記録用
mu_amplitude_history = []
mu_phase_history = []
adaptive_scale_factor_history = []
target_diff_bright_history = []
target_diff_dark_history = []
alignment_metric_history = []

# 振幅・位相ずれの記録用（ブライトゾーン・ダークゾーン）
amplitude_error_bright_history = []  # ブライトゾーンの振幅ずれ
phase_error_bright_history = []      # ブライトゾーンの位相ずれ
amplitude_error_dark_history = []    # ダークゾーンの振幅ずれ
phase_error_dark_history = []        # ダークゾーンの位相ずれ
phase_ratio_history = []  # 位相比率の履歴

# 実行時間測定用
block_execution_times = []  # 各ブロックの処理時間
second_execution_times = []  # 1秒ごとの累積処理時間
blocks_per_second = fs // hop_size

# ★★★ 音声データ保存用の変数を初期化 ★★★
audio_clip_B_29s, audio_clip_D_29s = [], []
audio_clip_B_99s, audio_clip_D_99s = [], []
# ★★★ ここまで追加 ★★★

for i in range(n_blocks):
    # ブロック処理開始時刻
    block_start_time = time.time()
    
    # --- 共通の信号準備 ---
    current_time = i * hop_size / fs
    current_zone_shift = get_zone_shift_y(current_time)
    S_A_true, S_B_true = compute_true_transfer_functions(current_zone_shift, max_len_L)
    H_A_true = fft(S_A_true, n=L_fft, axis=2)
    H_B_true = fft(S_B_true, n=L_fft, axis=2)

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
    # ブライトゾーンの目標信号を計算: 現在位置での固定スピーカーからの理想信号
    d_A_primary_control_freq = H_A_true[:, fixed_index, :] * X
    d_A_primary_control_time = ifft(d_A_primary_control_freq, axis=1).real
    d_A_primary_control_valid = d_A_primary_control_time[:, hop_size:]
    
    d_B_block_os = desired_signal_B[start : start + hop_size]
    
    p_A_valid_time = p_A_time_block[:, hop_size:]
    p_B_valid_time = p_B_time_block[:, hop_size:]

    dark_output_signal_full.append(p_B_valid_time[0, :].copy())

    # ★★★ ここから追加 ★★★
    # --- 特定時間の音声データを収集 ---
    # 29秒台のデータ (プラント変化直前) を収集
    if 29.0 <= current_time < 30.0:
        # 各ゾーンの1番目のマイクの音圧をリストに追加
        audio_clip_B_29s.extend(p_A_valid_time[0, :].tolist())
        audio_clip_D_29s.extend(p_B_valid_time[0, :].tolist())
    # 99秒台のデータ (シミュレーション終了直前) を収集
    elif 99.0 <= current_time < 100.0:
        audio_clip_B_99s.extend(p_A_valid_time[0, :].tolist())
        audio_clip_D_99s.extend(p_B_valid_time[0, :].tolist())
    # ★★★ ここまで追加 ★★★

    e_A_block = d_A_primary_control_valid - p_A_valid_time
    e_B_block = d_B_block_os - p_B_valid_time

    E_A_control = fft(np.hstack([np.zeros((M_B, hop_size)), e_A_block]), n=L_fft)
    E_B_control = fft(np.hstack([np.zeros((M_D, hop_size)), e_B_block]), n=L_fft)

    # 真値差分ベースの指標（振幅基準）
    bright_reference = np.maximum(np.mean(np.abs(d_A_primary_control_valid)), epsilon)
    bright_diff_ratio = np.mean(np.abs(e_A_block)) / bright_reference
    dark_diff_ratio = np.mean(np.abs(p_B_valid_time)) / bright_reference
    target_diff_bright_history.append(bright_diff_ratio)
    target_diff_dark_history.append(dark_diff_ratio)
    alignment_metric_history.append((bright_diff_ratio + alpha * dark_diff_ratio) / (1.0 + alpha))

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
    
    grad_A = np.sum(grad_A_per_mic, axis=0)
    grad_B = np.sum(grad_B_per_mic, axis=0)

    # 正規化のためのパワー計算
    inst_power_A = np.sum(np.abs(X_filtered_A_per_mic)**2, axis=(0,1))
    inst_power_B = np.sum(np.abs(X_filtered_B_per_mic)**2, axis=(0,1))
    current_power = inst_power_A + alpha * inst_power_B
    power_time_avg_control = forgetting_factor * power_time_avg_control + (1 - forgetting_factor) * current_power

    # === 極座標分離学習による更新 ===
    # 1. 現在のフィルタを極座標表現に変換
    W_amplitude = np.abs(W) + epsilon  # 振幅（ゼロ除算防止）
    W_phase = np.angle(W)              # 位相
    
    # 2. 複素勾配から振幅・位相方向の勾配を計算
    gradient_complex = -1 * grad_A + alpha * grad_B
    
    # 振幅方向の勾配: Re(gradient * conj(W/|W|))
    W_normalized = W / (W_amplitude + epsilon)
    gradient_amplitude = np.real(gradient_complex * np.conj(W_normalized))
    
    # 位相方向の勾配: Im(gradient * conj(W/|W|))
    gradient_phase = np.imag(gradient_complex * np.conj(W_normalized))
    
    # 3. 正規化されたステップサイズ
    mu_amplitude_normalized = mu_amplitude_vec / (delta_norm + power_time_avg_control)
    mu_phase_normalized = mu_phase_vec / (delta_norm + power_time_avg_control)
    
    # 4. 振幅と位相を別々に更新
    W_amplitude_new = W_amplitude + mu_amplitude_normalized * gradient_amplitude
    W_phase_new = W_phase + mu_phase_normalized * gradient_phase
    
    # 振幅は正の値に制限
    W_amplitude_new = np.maximum(W_amplitude_new, epsilon)
    
    # スピーカーゲインの上限を2倍に制限
    max_gain = 2.0
    W_amplitude_new = np.minimum(W_amplitude_new, max_gain)
    
    # 5. 極座標から複素数に再変換
    W = W_amplitude_new * np.exp(1j * W_phase_new)
    W[fixed_index, :] = fixed_gain
    
    # 統計記録(制御帯域内の平均)
    if len(pos_band_indices) > 0:
        amplitude_update_history.append(np.mean(np.abs(mu_amplitude_normalized[pos_band_indices] * gradient_amplitude[fixed_index-1, pos_band_indices])))
        phase_update_history.append(np.mean(np.abs(mu_phase_normalized[pos_band_indices] * gradient_phase[fixed_index-1, pos_band_indices])))

    # フィルタ係数の時間領域統計（各スピーカー）
    w_time_current = ifft(W, n=L_fft, axis=1).real[:, :L]
    filter_mean_history.append(np.mean(w_time_current, axis=1))
    filter_var_history.append(np.var(w_time_current, axis=1))
    
    # すべてのスピーカーのフィルタ係数を保存
    filter_history.append(w_time_current.copy())

    # === 振幅・位相ずれの計算 ===
    # ブライトゾーン: 目標信号 vs 実音圧（制御帯域の平均マイクで評価）
    D_A_freq = H_A_true[:, fixed_index, :] * X  # 目標信号の周波数成分（各マイク）
    P_A_freq = np.sum(H_A_true * U[np.newaxis, :, :], axis=1)  # 実音圧（各マイク）
    
    # 制御帯域での振幅・位相を計算（全マイクの平均）
    if len(pos_band_indices) > 0:
        # 目標信号の振幅・位相
        d_A_amp = np.mean(np.abs(D_A_freq[:, pos_band_indices]))
        d_A_phase = np.mean(np.angle(D_A_freq[:, pos_band_indices]))
        
        # 実音圧の振幅・位相
        p_A_amp = np.mean(np.abs(P_A_freq[:, pos_band_indices]))
        p_A_phase = np.mean(np.angle(P_A_freq[:, pos_band_indices]))
        
        # ずれを計算
        # 振幅: 絶対レベル（dBではなく線形値で記録、後でdB変換）
        amp_error_bright = np.abs(p_A_amp - d_A_amp)
        
        # 位相差: [-π, π]の範囲で計算
        phase_diff = p_A_phase - d_A_phase
        # [-π, π]に正規化
        phase_error_bright = np.angle(np.exp(1j * phase_diff))
        
        amplitude_error_bright_history.append(amp_error_bright)
        phase_error_bright_history.append(phase_error_bright)
    
    # ダークゾーン: 目標信号（ゼロ）vs 実音圧
    P_B_freq = np.sum(H_B_true * U[np.newaxis, :, :], axis=1)  # 実音圧（各マイク）
    
    if len(pos_band_indices) > 0:
        # ダークゾーンの目標はゼロなので、振幅そのものがずれ
        p_B_amp = np.mean(np.abs(P_B_freq[:, pos_band_indices]))
        p_B_phase = np.mean(np.angle(P_B_freq[:, pos_band_indices]))
        
        # 振幅ずれ: ゼロからの絶対値（線形値で記録）
        # 位相ずれ: [-π, π]の範囲で記録
        amplitude_error_dark_history.append(p_B_amp)
        phase_error_dark_history.append(p_B_phase)



    # --- パフォーマンス評価 ---
    power_A = np.mean(p_A_valid_time**2)
    power_B = np.mean(p_B_valid_time**2)
    ac_block = 10 * np.log10(power_A / (power_B + epsilon) + epsilon)
    ac_history.append(ac_block)
    error_history_A.append(np.mean(e_A_block**2))
    error_history_B.append(np.mean(e_B_block**2))
    
    # SDR/PESQ用の信号記録
    # アプローチ2: 現在のブライトゾーン位置での音質を評価
    # 参照信号: 現在位置での理想信号 (固定スピーカーからの直接音)
    # 出力信号: 現在位置での実際の音圧 (全スピーカーの合成音)
    # 意味: 制御系が現在制御している位置での音質を評価
    d_A_primary_freq = H_A_true[:, fixed_index, :] * X
    d_A_primary_time = ifft(d_A_primary_freq, axis=1).real
    d_A_primary_valid = d_A_primary_time[:, hop_size:]
    
    reference_signal_full.append(d_A_primary_valid[0, :].copy())
    output_signal_full.append(p_A_valid_time[0, :].copy())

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

# === AC履歴の保存 ===
# if len(ac_history) > 0:
    # print(f"\nAC履歴を保存中...")
    # np.savez(
    #     '提案法4-9_results.npz',
    #     ac_history=np.array(ac_history),
    #     time=np.arange(len(ac_history)) * (hop_size / fs),
    # )
    # print("AC履歴を保存しました: 提案法4-9_results.npz")

# === フィルタ係数の保存（別ファイル） ===
# if len(filter_history) > 0:
    # print(f"\nフィルタ係数を保存中...")
    # filter_history_array = np.array(filter_history)
    # print(f"  フィルタ係数の形状: {filter_history_array.shape} (ブロック数 × スピーカー数 × タップ数)")
    # print(f"  ファイルサイズ推定: {filter_history_array.nbytes / 1024 / 1024:.2f} MB")
    # np.savez(
    #     '提案法4-9_filter_coefficients.npz',
    #     filter_coefficients=filter_history_array,
    #     time=np.arange(filter_history_array.shape[0]) * (hop_size / fs),
    #     n_speakers=n_speakers,
    #     n_taps=L,
    # )
    # print("フィルタ係数を保存しました: 提案法4-9_filter_coefficients.npz")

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

comparison_dir = os.path.join("comparison_logs", "filter_variance_histories")
os.makedirs(comparison_dir, exist_ok=True)
current_method_tag = "proposed4_8"
current_method_label = "提案法4-7"
current_color = "tab:red"
current_variance_path = os.path.join(comparison_dir, f"{current_method_tag}.npz")

# if filter_var_history_array.size > 0:
#     # np.savez(
#     #     current_variance_path,
#     #     time=filter_variance_time_axis,
#     #     per_speaker=filter_var_history_array,
#     #     mean=filter_variance_mean,
#     #     min=filter_variance_min,
#     #     max=filter_variance_max,
#     #     method=current_method_label,
#     # )
#     # print(f"フィルタ係数分散履歴を保存: {current_variance_path}")
# else:
#     print("フィルタ係数分散履歴が空のため、保存をスキップしました。")

counterpart_method_tag = "proposed4_6"
counterpart_method_label = "提案法4-6"
counterpart_color = "tab:blue"
counterpart_variance_path = os.path.join(comparison_dir, f"{counterpart_method_tag}.npz")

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

# SDR/PESQデータの保存
# sdr_pesq_save_dir = 'comparison_logs'
# os.makedirs(sdr_pesq_save_dir, exist_ok=True)
# sdr_pesq_file = os.path.join(sdr_pesq_save_dir, 'proposed49_sdr_pesq.npz')
# np.savez(
#     sdr_pesq_file,
#     sdr_history=np.array(sdr_history),
#     pesq_history=np.array(pesq_history),
#     time_centers=np.array(time_centers)
# )
# print(f"SDR/PESQ履歴を保存: {sdr_pesq_file}")

# SDRとPESQのグラフ化
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

ax1.plot(time_centers, sdr_history, label='SDR', linewidth=1.5)
if is_non_stationary:
    ax1.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
ax1.set_ylabel('SDR [dB]')
ax1.set_title('Signal-to-Distortion Ratio (SDR) の時間推移（非線形スケール係数制御）')
ax1.grid(True)
ax1.legend()

ax2.plot(time_centers, pesq_history, label='PESQ', linewidth=1.5, color='orange')
if is_non_stationary:
    ax2.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
ax2.set_xlabel('時間 [s]')
ax2.set_ylabel('PESQ')
ax2.set_title('Perceptual Evaluation of Speech Quality (PESQ) の時間推移（非線形スケール係数制御）')
ax2.grid(True)
ax2.legend()

plt.tight_layout()

phase_change_time = change_time_s if is_non_stationary else np.inf
phase_alignment_results = analyze_frequency_phase_alignment(
    reference_full,
    output_full,
    fs,
    phase_change_time,
    window_length,
    hop_length,
    control_low_freq,
    control_high_freq,
)

if phase_alignment_results is not None:
    freqs_phase = phase_alignment_results["freqs"]
    band_mask_phase = phase_alignment_results["band_mask"]
    freq_band = freqs_phase[band_mask_phase]

    fig_phase, axes_phase = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    pre_phase_abs_mean = None
    post_phase_abs_mean = None
    pre_amp_mean = None
    post_amp_mean = None

    if phase_alignment_results["pre_phase"] is not None:
        pre_phase_abs_mean = np.mean(
            np.abs(np.rad2deg(phase_alignment_results["pre_phase"][:, band_mask_phase])),
            axis=0,
        )
        axes_phase[0].plot(freq_band, pre_phase_abs_mean, linestyle="--", color="tab:blue", label="環境変化前")

    if phase_alignment_results["post_phase"] is not None:
        post_phase_abs_mean = np.mean(
            np.abs(np.rad2deg(phase_alignment_results["post_phase"][:, band_mask_phase])),
            axis=0,
        )
        axes_phase[0].plot(freq_band, post_phase_abs_mean, color="tab:red", label="環境変化後")

    axes_phase[0].set_ylabel('平均絶対位相差 [deg]')
    axes_phase[0].set_title('周波数別の位相一致度（ブライトゾーン）')
    axes_phase[0].grid(True, alpha=0.3)
    axes_phase[0].legend(loc='best')

    if phase_alignment_results["pre_amp"] is not None:
        pre_amp_mean = np.mean(
            phase_alignment_results["pre_amp"][:, band_mask_phase],
            axis=0,
        )
        axes_phase[1].plot(freq_band, pre_amp_mean, linestyle="--", color="tab:blue", label="環境変化前")

    if phase_alignment_results["post_amp"] is not None:
        post_amp_mean = np.mean(
            phase_alignment_results["post_amp"][:, band_mask_phase],
            axis=0,
        )
        axes_phase[1].plot(freq_band, post_amp_mean, color="tab:red", label="環境変化後")

    axes_phase[1].set_ylabel('平均振幅差 [dB]')
    axes_phase[1].set_xlabel('周波数 [Hz]')
    axes_phase[1].set_title('周波数別の振幅差（ブライトゾーン）')
    axes_phase[1].grid(True, alpha=0.3)
    axes_phase[1].legend(loc='best')

    plt.tight_layout()

    if post_phase_abs_mean is not None and len(freq_band) > 0:
        print("\n=== 周波数別位相分析（環境変化後） ===")
        print(f"制御帯域の平均絶対位相差: {np.mean(post_phase_abs_mean):.1f} 度")
        if post_amp_mean is not None:
            print(f"制御帯域の平均振幅差: {np.mean(post_amp_mean):.1f} dB")

        worst_count = min(5, len(freq_band))
        worst_indices = np.argsort(post_phase_abs_mean)[-worst_count:][::-1]
        for idx in worst_indices:
            freq = freq_band[idx]
            phase_deg = post_phase_abs_mean[idx]
            amp_db = post_amp_mean[idx] if post_amp_mean is not None else np.nan
            print(f" {freq:7.1f} Hz: 平均位相差 {phase_deg:6.1f} 度, 平均振幅差 {amp_db:6.1f} dB")

        if pre_phase_abs_mean is not None:
            delta_phase = post_phase_abs_mean - pre_phase_abs_mean
            if np.any(delta_phase > 0):
                print("位相差が悪化した周波数帯 (上位):")
                delta_indices = np.argsort(delta_phase)[-worst_count:][::-1]
                for idx in delta_indices:
                    freq = freq_band[idx]
                    if delta_phase[idx] <= 0:
                        continue
                    pre_val = pre_phase_abs_mean[idx]
                    post_val = post_phase_abs_mean[idx]
                    print(f" {freq:7.1f} Hz: {pre_val:5.1f} 度 → {post_val:5.1f} 度 (+{delta_phase[idx]:4.1f} 度)")
    elif pre_phase_abs_mean is not None and len(freq_band) > 0:
        print("\n=== 周波数別位相分析 ===")
        print(f"制御帯域の平均絶対位相差: {np.mean(pre_phase_abs_mean):.1f} 度")

# === フィルタ係数分散の推移を可視化 ===
if filter_var_history_array.size > 0:
    print("\n--- フィルタ係数分散の推移を可視化 ---")
    fig_var, ax_var = plt.subplots(figsize=(10, 5))
    ax_var.plot(
        filter_variance_time_axis,
        filter_variance_mean,
        label=f"{current_method_label} 平均分散",
        color=current_color,
        linewidth=2,
        zorder=3,
    )
    ax_var.fill_between(
        filter_variance_time_axis,
        filter_variance_min,
        filter_variance_max,
        color=current_color,
        alpha=0.2,
        label=f"{current_method_label} min-max",
        zorder=2,
    )

    if os.path.exists(counterpart_variance_path):
        with np.load(counterpart_variance_path) as counterpart_data:
            counterpart_time = counterpart_data["time"]
            per_speaker = counterpart_data["per_speaker"] if "per_speaker" in counterpart_data.files else None
            if "mean" in counterpart_data.files:
                counterpart_mean = counterpart_data["mean"]
            elif per_speaker is not None:
                counterpart_mean = np.mean(per_speaker, axis=1)
            else:
                counterpart_mean = np.array([])
            if "min" in counterpart_data.files and "max" in counterpart_data.files:
                counterpart_min = counterpart_data["min"]
                counterpart_max = counterpart_data["max"]
            elif per_speaker is not None:
                counterpart_min = np.min(per_speaker, axis=1)
                counterpart_max = np.max(per_speaker, axis=1)
            else:
                counterpart_min = np.array([])
                counterpart_max = np.array([])

        if counterpart_mean.size > 0:
            ax_var.plot(
                counterpart_time,
                counterpart_mean,
                label=f"{counterpart_method_label} 平均分散",
                color=counterpart_color,
                linewidth=2,
                linestyle="--",
                zorder=3,
            )
            ax_var.fill_between(
                counterpart_time,
                counterpart_min,
                counterpart_max,
                color=counterpart_color,
                alpha=0.15,
                label=f"{counterpart_method_label} min-max",
                zorder=1,
            )
        else:
            print(f"{counterpart_method_label} の分散データが不完全のため、グラフへの反映をスキップしました。")
    else:
        print(f"{counterpart_method_label} の分散履歴ファイルが見つかりませんでした: {counterpart_variance_path}")
        print(f"{counterpart_method_label} のスクリプトを先に実行すると比較グラフが更新されます。")

    if is_non_stationary:
        ax_var.axvline(x=change_time_s, color="r", linestyle="--", alpha=0.5, label="プラント変化")

    ax_var.set_xlabel("時間 [s]")
    ax_var.set_ylabel("フィルタ係数分散 (平均)")
    ax_var.set_title("フィルタ係数分散の推移比較 (提案法4-6 vs 4-7)")
    ax_var.grid(True, alpha=0.3)
    ax_var.legend(loc='best')
    plt.tight_layout()

    overlay_plot_path = os.path.join(comparison_dir, "filter_variance_history_overlay.png")
    # plt.savefig(overlay_plot_path, dpi=300, bbox_inches='tight')
    # print(f"フィルタ係数分散比較グラフを保存: {overlay_plot_path}")
else:
    print("フィルタ係数分散履歴が空のため、比較グラフを作成できません。")

# # === 極座標分離学習の可視化 ===
# print("\n--- 極座標分離学習の統計を可視化 ---")
# fig_polar, (ax_p1, ax_p2) = plt.subplots(2, 1, figsize=(12, 8))

# time_axis_updates = np.arange(len(amplitude_update_history)) * hop_size / fs

# # 上段: 振幅更新量の推移
# ax_p1.plot(time_axis_updates, amplitude_update_history, 'b-', linewidth=1.5, alpha=0.7, label='振幅更新量')
# if is_non_stationary:
#     ax_p1.axvline(x=change_time_s, color='r', linestyle='--', alpha=0.5, label='環境変化')
# ax_p1.set_ylabel('振幅更新量', fontsize=12)
# ax_p1.set_title('振幅成分の更新量推移（真値差分ベース）', fontsize=14, fontweight='bold')
# ax_p1.grid(True, alpha=0.3)
# ax_p1.legend(loc='best')
# ax_p1.set_xlim([0, T])

# # 下段: 位相更新量の推移
# ax_p2.plot(time_axis_updates, phase_update_history, 'r-', linewidth=1.5, alpha=0.7, label='位相更新量')
# if is_non_stationary:
#     ax_p2.axvline(x=change_time_s, color='r', linestyle='--', alpha=0.5, label='環境変化')
# ax_p2.set_xlabel('時間 [s]', fontsize=12)
# ax_p2.set_ylabel('位相更新量', fontsize=12)
# ax_p2.set_title('位相成分の更新量推移（真値差分ベース）', fontsize=14, fontweight='bold')
# ax_p2.grid(True, alpha=0.3)
# ax_p2.legend(loc='best')
# ax_p2.set_xlim([0, T])
# plt.tight_layout()
# plt.savefig('polar_learning_updates.png', dpi=300, bbox_inches='tight')
# print("極座標学習の更新量グラフ保存: polar_learning_updates.png")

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
        time_axis_scale = np.arange(len(adaptive_scale_factor_history)) * adaptive_update_seconds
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

# 真値差分指標の可視化
if len(target_diff_bright_history) > 0:
    time_axis_diff = np.arange(len(target_diff_bright_history)) * hop_size / fs
    plt.figure(figsize=(10, 5))
    plt.plot(time_axis_diff, np.array(target_diff_bright_history) * 100.0, label='Bright diff ratio [%]', color='navy')
    plt.plot(time_axis_diff, np.array(target_diff_dark_history) * 100.0, label='Dark diff ratio [%]', color='crimson')
    plt.plot(time_axis_diff, np.array(alignment_metric_history) * 100.0, label='Alignment metric [%]', color='darkgreen', linewidth=2, alpha=0.8)
    plt.axhline(target_alignment_ratio * 100.0, color='k', linestyle='--', linewidth=1.0, label='Target ratio')
    if is_non_stationary:
        plt.axvline(x=change_time_s, color='r', linestyle='--', linewidth=1.2, alpha=0.6, label='環境変化')
    plt.xlabel('時間 [s]')
    plt.ylabel('差分比 [%]')
    plt.title('真値差分指標の推移 (振幅基準)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    # plt.savefig('target_difference_metrics.png', dpi=300, bbox_inches='tight')
    # print('真値差分指標グラフ保存: target_difference_metrics.png')

# === 4. シミュレーション結果の評価 ===
print("\n--- 4. シミュレーション結果の評価 ---")
freq_axis = np.fft.rfftfreq(L_fft, 1/fs)
n_freq_bins = len(freq_axis)
W_final_freq = W[:, :n_freq_bins]

if is_non_stationary:
    final_zone_shift = get_zone_shift_y(T)
    S_A_final_eval, S_B_final_eval = compute_true_transfer_functions(final_zone_shift, max_len_L)
    H_A_final_eval = fft(S_A_final_eval, n=L_fft, axis=2)
    H_B_final_eval = fft(S_B_final_eval, n=L_fft, axis=2)
    H_A_final_eval = np.mean(H_A_final_eval, axis=0)[:, :n_freq_bins]
    H_B_final_eval = np.mean(H_B_final_eval, axis=0)[:, :n_freq_bins]
else:
    H_A_final_eval = np.mean(H_A1_true, axis=0)[:, :n_freq_bins]
    H_B_final_eval = np.mean(H_B1_true, axis=0)[:, :n_freq_bins]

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
plt.plot(time_axis_ac, ac_history, label='音響コントラスト (AC)', color='purple', linewidth=2)
if is_non_stationary:
    plt.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
plt.title('学習中の音響コントラスト(AC)の推移（非線形スケール係数制御）')
plt.xlabel('時間 [s]')
plt.ylabel('音響コントラスト [dB]')
plt.grid(True)
plt.legend()
plt.tight_layout()

# === 7. 振幅・位相ずれの時間推移 ===
print("\n--- 7. 振幅・位相ずれの時間推移 ---")
time_axis_error = np.arange(len(amplitude_error_bright_history)) * hop_size / fs

# 振幅ずれのプロット
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (1) ブライトゾーン: 振幅ずれ（dBで表示）
ax1 = axes[0, 0]
amplitude_error_bright_array = np.array(amplitude_error_bright_history)
amplitude_bright_db = 20 * np.log10(amplitude_error_bright_array + epsilon)
ax1.plot(time_axis_error, amplitude_bright_db, color='blue', linewidth=2, label='振幅誤差レベル')
if is_non_stationary:
    ax1.axvline(x=change_time_s, color='r', linestyle='--', linewidth=2, alpha=0.7, label='プラント変化')
ax1.set_xlabel('時間 [s]', fontsize=12)
ax1.set_ylabel('振幅誤差レベル [dB]', fontsize=12)
ax1.set_title('ブライトゾーン: 振幅ずれ（目標信号からのずれ）', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()

# (2) ブライトゾーン: 位相ずれ（[-π, π]の範囲）
ax2 = axes[0, 1]
phase_error_bright_array = np.array(phase_error_bright_history)
ax2.plot(time_axis_error, np.rad2deg(phase_error_bright_array), color='green', linewidth=2, label='位相誤差')
if is_non_stationary:
    ax2.axvline(x=change_time_s, color='r', linestyle='--', linewidth=2, alpha=0.7, label='プラント変化')
ax2.set_xlabel('時間 [s]', fontsize=12)
ax2.set_ylabel('位相誤差 [度]', fontsize=12)
ax2.set_title('ブライトゾーン: 位相ずれ（目標信号からのずれ、[-180°, 180°]）', fontsize=13, fontweight='bold')
ax2.set_ylim([-180, 180])
ax2.grid(True, alpha=0.3)
ax2.legend()

# (3) ダークゾーン: 振幅（絶対値）
ax3 = axes[1, 0]
amplitude_error_dark_array = np.array(amplitude_error_dark_history)
amplitude_dark_db = 20 * np.log10(amplitude_error_dark_array + epsilon)
ax3.plot(time_axis_error, amplitude_dark_db, color='red', linewidth=2, label='振幅レベル')
if is_non_stationary:
    ax3.axvline(x=change_time_s, color='r', linestyle='--', linewidth=2, alpha=0.7, label='プラント変化')
ax3.set_xlabel('時間 [s]', fontsize=12)
ax3.set_ylabel('振幅レベル [dB]', fontsize=12)
ax3.set_title('ダークゾーン: 振幅レベル（目標はゼロ）', fontsize=13, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend()

# (4) ダークゾーン: 位相（[-π, π]の範囲）
ax4 = axes[1, 1]
phase_error_dark_array = np.array(phase_error_dark_history)
ax4.plot(time_axis_error, np.rad2deg(phase_error_dark_array), color='orange', linewidth=2, label='位相')
if is_non_stationary:
    ax4.axvline(x=change_time_s, color='r', linestyle='--', linewidth=2, alpha=0.7, label='プラント変化')
ax4.set_xlabel('時間 [s]', fontsize=12)
ax4.set_ylabel('位相 [度]', fontsize=12)
ax4.set_title('ダークゾーン: 位相（[-180°, 180°]）', fontsize=13, fontweight='bold')
ax4.set_ylim([-180, 180])
ax4.grid(True, alpha=0.3)
ax4.legend()

plt.tight_layout()

# 統計情報を出力
print(f"\nブライトゾーン振幅ずれ:")
print(f"  平均: {np.mean(amplitude_bright_db):.2f} dB")
print(f"  最終値: {amplitude_bright_db[-1]:.2f} dB")
print(f"\nブライトゾーン位相ずれ:")
print(f"  平均: {np.rad2deg(np.mean(phase_error_bright_array)):.2f}度")
print(f"  最終値: {np.rad2deg(phase_error_bright_array[-1]):.2f}度")
print(f"\nダークゾーン振幅レベル:")
print(f"  平均: {np.mean(amplitude_dark_db):.2f} dB")
print(f"  最終値: {amplitude_dark_db[-1]:.2f} dB")
print(f"\nダークゾーン位相:")
print(f"  平均: {np.rad2deg(np.mean(phase_error_dark_array)):.2f}度")
print(f"  最終値: {np.rad2deg(phase_error_dark_array[-1]):.2f}度")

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


# === 8. ブライト/ダークゾーン波形の重ね合わせ表示 ===
print("\n--- ブライト/ダークゾーン波形表示を生成 ---")
if output_signal_full and dark_output_signal_full:
    bright_waveform = np.concatenate(output_signal_full)
    dark_waveform = np.concatenate(dark_output_signal_full)
    max_len_wave = min(len(bright_waveform), len(dark_waveform), n_samples)
    time_axis_wave = np.arange(max_len_wave) / fs

    fig_wave, ax_wave = plt.subplots(figsize=(9, 4.5))
    ax_wave.plot(time_axis_wave, bright_waveform[:max_len_wave], color='tab:red', linewidth=0.8)
    ax_wave.plot(time_axis_wave, dark_waveform[:max_len_wave], color='tab:blue', linewidth=0.8)
    if is_non_stationary:
        ax_wave.axvline(x=change_time_s, color='red', linestyle='--', linewidth=1.2)

    ax_wave.set_xlabel('時間 [s]')
    ax_wave.set_ylabel('音圧 [Pa]')
    ax_wave.set_title('ブライト/ダークゾーン波形 (100秒)')
    ax_wave.set_xlim(0, T)
    ax_wave.set_ylim(-6.0, 6.0)

    fig_wave.tight_layout()
    waveform_plot_dir = os.path.join(SCRIPT_DIR, 'waveform_plots')
    os.makedirs(waveform_plot_dir, exist_ok=True)
    overlay_waveform_path = os.path.join(waveform_plot_dir, 'bright_dark_waveforms.png')
    # fig_wave.savefig(overlay_waveform_path, dpi=300, bbox_inches='tight')
    plt.close(fig_wave)
    # print(f"ブライト/ダーク波形グラフを保存: {overlay_waveform_path}")
else:
    print("波形を表示するためのデータが不足しています。")


if show_main_graphs_only:
    plt.close('all')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.plot(time_centers, sdr_history, label='SDR', linewidth=1.5)
    if is_non_stationary:
        ax1.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
    ax1.set_ylabel('SDR [dB]')
    ax1.set_title('Signal-to-Distortion Ratio (SDR) の時間推移')
    ax1.grid(True)
    ax1.legend()

    ax2.plot(time_centers, pesq_history, label='PESQ', linewidth=1.5, color='orange')
    if is_non_stationary:
        ax2.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
    ax2.set_xlabel('時間 [s]')
    ax2.set_ylabel('PESQ')
    ax2.set_title('Perceptual Evaluation of Speech Quality (PESQ) の時間推移')
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()

    fig_ac, ax_ac = plt.subplots(figsize=(8, 4))
    time_axis_ac = np.arange(len(ac_history)) * hop_size / fs
    ax_ac.plot(time_axis_ac, ac_history, label='音響コントラスト (AC)', color='purple', linewidth=2)
    if is_non_stationary:
        ax_ac.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
    ax_ac.set_title('学習中の音響コントラスト(AC)の推移')
    ax_ac.set_xlabel('時間 [s]')
    ax_ac.set_ylabel('音響コントラスト [dB]')
    ax_ac.grid(True)
    ax_ac.legend()
    plt.tight_layout()

plt.show()

# # === ステップサイズ範囲変更前後の比較グラフ ===
# print("\n--- ステップサイズ範囲変更前後の比較 ---")

# # 変更前のデータファイル名
# previous_results_file = '提案法4-7_results_before_stepsize_change.npz'
# current_results_file = '提案法4-9_results.npz'

# # 変更前のデータが存在する場合のみ比較グラフを作成
# if os.path.exists(previous_results_file):
#     print(f"変更前のデータを読み込み中: {previous_results_file}")
#     previous_data = np.load(previous_results_file)
#     previous_ac = previous_data['ac_history']
#     previous_time = previous_data['time']
    
#     # 現在のデータ
#     current_ac = np.array(ac_history)
#     current_time = np.arange(len(ac_history)) * (hop_size / fs)
    
#     # AC比較グラフ
#     fig_compare, axes_compare = plt.subplots(2, 1, figsize=(12, 10))
    
#     # (1) AC推移の比較
#     ax_ac = axes_compare[0]
#     ax_ac.plot(previous_time, previous_ac, label='変更前 (scale: 0.5-3.0)', 
#                linewidth=2, color='blue', alpha=0.7, linestyle='-')
#     ax_ac.plot(current_time, current_ac, label='変更後 (scale: 0.2-5.0)', 
#                linewidth=2, color='red', alpha=0.7, linestyle='-')
    
#     # 14 dB, 16 dBの到達時間（統計用に計算のみ）
#     threshold_14db = 14.0
#     threshold_16db = 16.0
    
#     prev_reach_14 = np.where(previous_ac >= threshold_14db)[0]
#     prev_time_14 = previous_time[prev_reach_14[0]] if len(prev_reach_14) > 0 else None
    
#     prev_reach_16 = np.where(previous_ac >= threshold_16db)[0]
#     prev_time_16 = previous_time[prev_reach_16[0]] if len(prev_reach_16) > 0 else None
    
#     curr_reach_14 = np.where(current_ac >= threshold_14db)[0]
#     curr_time_14 = current_time[curr_reach_14[0]] if len(curr_reach_14) > 0 else None
    
#     curr_reach_16 = np.where(current_ac >= threshold_16db)[0]
#     curr_time_16 = current_time[curr_reach_16[0]] if len(curr_reach_16) > 0 else None
    
#     if is_non_stationary:
#         ax_ac.axvline(x=change_time_s, color='gray', linestyle='--', 
#                       alpha=0.5, linewidth=1.5, label='プラント変化')
    
#     ax_ac.set_xlabel('時間 [s]', fontsize=12)
#     ax_ac.set_ylabel('音響コントラスト [dB]', fontsize=12)
#     ax_ac.set_title('AC推移の比較: ステップサイズ範囲変更前後', fontsize=14, fontweight='bold')
#     ax_ac.grid(True, alpha=0.3)
#     ax_ac.legend(loc='lower right', fontsize=10)
#     ax_ac.set_xlim([0, 100])  # 100秒まで表示
    
#     # (2) 収束速度の数値比較
#     ax_stats = axes_compare[1]
#     ax_stats.axis('off')
    
#     # 統計情報を計算
#     stats_text = "=== 収束速度の比較 ===\n\n"
    
#     if prev_time_14 is not None and curr_time_14 is not None:
#         improvement_14 = prev_time_14 - curr_time_14
#         stats_text += f"14 dB到達時間:\n"
#         stats_text += f"  変更前: {prev_time_14:.2f} 秒\n"
#         stats_text += f"  変更後: {curr_time_14:.2f} 秒\n"
#         stats_text += f"  差分: {improvement_14:+.2f} 秒\n\n"
    
#     if prev_time_16 is not None and curr_time_16 is not None:
#         improvement_16 = prev_time_16 - curr_time_16
#         stats_text += f"16 dB到達時間:\n"
#         stats_text += f"  変更前: {prev_time_16:.2f} 秒\n"
#         stats_text += f"  変更後: {curr_time_16:.2f} 秒\n"
#         stats_text += f"  差分: {improvement_16:+.2f} 秒\n\n"
    
#     # 最終ACの比較
#     prev_final_ac = np.mean(previous_ac[-int(fs/hop_size):])
#     curr_final_ac = np.mean(current_ac[-int(fs/hop_size):])
#     stats_text += f"最終AC (最後の1秒平均):\n"
#     stats_text += f"  変更前: {prev_final_ac:.2f} dB\n"
#     stats_text += f"  変更後: {curr_final_ac:.2f} dB\n"
#     stats_text += f"  差分: {curr_final_ac - prev_final_ac:+.2f} dB\n\n"
    
#     stats_text += "パラメータ変更:\n"
#     stats_text += "  scale_factor_min: 0.5 → 0.2\n"
#     stats_text += "  scale_factor_max: 3.0 → 5.0"
    
#     ax_stats.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center',
#                   family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
#     plt.tight_layout()
#     comparison_plot_file = 'ac_comparison_stepsize_range.png'
#     plt.savefig(comparison_plot_file, dpi=300, bbox_inches='tight')
#     print(f"AC比較グラフを保存: {comparison_plot_file}")
    
#     # SDR/PESQ比較（データが存在する場合）
#     previous_sdr_pesq_file = 'comparison_logs/proposed48_sdr_pesq_before.npz'
#     current_sdr_pesq_file = 'comparison_logs/proposed48_sdr_pesq.npz'
    
#     if os.path.exists(current_sdr_pesq_file):
#         current_sdr_pesq = np.load(current_sdr_pesq_file)
#         curr_sdr = current_sdr_pesq['sdr_history']
#         curr_pesq = current_sdr_pesq['pesq_history']
#         curr_time_centers = current_sdr_pesq['time_centers']
        
#         # 変更前のデータが存在する場合
#         if os.path.exists(previous_sdr_pesq_file):
#             prev_sdr_pesq = np.load(previous_sdr_pesq_file)
#             prev_sdr = prev_sdr_pesq['sdr_history']
#             prev_pesq = prev_sdr_pesq['pesq_history']
#             prev_time_centers = prev_sdr_pesq['time_centers']
            
#             fig_sdr_pesq, (ax_sdr, ax_pesq) = plt.subplots(2, 1, figsize=(12, 10))
            
#             # SDR比較
#             ax_sdr.plot(prev_time_centers, prev_sdr, label='変更前 (scale: 0.5-3.0)', 
#                        linewidth=2, color='blue', alpha=0.7)
#             ax_sdr.plot(curr_time_centers, curr_sdr, label='変更後 (scale: 0.2-5.0)', 
#                        linewidth=2, color='red', alpha=0.7)
#             if is_non_stationary:
#                 ax_sdr.axvline(x=change_time_s, color='gray', linestyle='--', alpha=0.5)
#             ax_sdr.set_xlabel('時間 [s]', fontsize=12)
#             ax_sdr.set_ylabel('SDR [dB]', fontsize=12)
#             ax_sdr.set_title('SDR推移の比較: ステップサイズ範囲変更前後', fontsize=14, fontweight='bold')
#             ax_sdr.grid(True, alpha=0.3)
#             ax_sdr.legend()
#             ax_sdr.set_xlim([0, 100])  # 100秒まで表示
            
#             # PESQ比較
#             ax_pesq.plot(prev_time_centers, prev_pesq, label='変更前 (scale: 0.5-3.0)', 
#                         linewidth=2, color='blue', alpha=0.7)
#             ax_pesq.plot(curr_time_centers, curr_pesq, label='変更後 (scale: 0.2-5.0)', 
#                         linewidth=2, color='red', alpha=0.7)
#             if is_non_stationary:
#                 ax_pesq.axvline(x=change_time_s, color='gray', linestyle='--', alpha=0.5)
#             ax_pesq.set_xlabel('時間 [s]', fontsize=12)
#             ax_pesq.set_ylabel('PESQ', fontsize=12)
#             ax_pesq.set_title('PESQ推移の比較: ステップサイズ範囲変更前後', fontsize=14, fontweight='bold')
#             ax_pesq.grid(True, alpha=0.3)
#             ax_pesq.legend()
#             ax_pesq.set_xlim([0, 100])  # 100秒まで表示
            
#             plt.tight_layout()
#             sdr_pesq_comparison_file = 'sdr_pesq_comparison_stepsize_range.png'
#             plt.savefig(sdr_pesq_comparison_file, dpi=300, bbox_inches='tight')
#             print(f"SDR/PESQ比較グラフを保存: {sdr_pesq_comparison_file}")
#         else:
#             print(f"変更前のSDR/PESQデータが見つかりません: {previous_sdr_pesq_file}")
#             print("変更前のデータとして現在のデータを保存する場合は、")
#             print(f"  {current_sdr_pesq_file} を {previous_sdr_pesq_file} にコピーしてください。")
    
# else:
#     print(f"変更前のデータが見つかりません: {previous_results_file}")
#     print("現在の結果を変更前データとして保存しますか?")
#     print("次回実行時に比較グラフが作成されます。")
#     print(f"\n保存するには以下のコマンドを実行してください:")
#     print(f"  Copy-Item '{current_results_file}' '{previous_results_file}'")
    
#     # SDR/PESQデータも保存を提案
#     current_sdr_pesq_file = 'comparison_logs/proposed48_sdr_pesq.npz'
#     if os.path.exists(current_sdr_pesq_file):
#         print(f"  Copy-Item '{current_sdr_pesq_file}' 'comparison_logs/proposed48_sdr_pesq_before.npz'")

# # ★★★ ここから追加 ★★★
# print("\n--- 特定時点の音声データを保存 (提案法4-9) ---")
# output_audio_dir = "提案法4-9_simulation_audio_clips"
# os.makedirs(output_audio_dir, exist_ok=True)

# def save_wav_clip(filename, data_samples, fs):
#     """音声サンプルリストをWAVファイルとして保存する関数（正規化なし）"""
#     if not data_samples:
#         print(f"{filename} のデータが収集されませんでした。スキップします。")
#         return
    
#     # PythonリストをNumpy配列に変換
#     audio_data = np.array(data_samples, dtype=np.float32)
    
#     # --- 音量の正規化処理を削除 ---
#     # 浮動小数点数の信号を16-bit整数形式に直接変換します。
#     # これにより、各ファイル間の「相対的な音量差」がそのまま保たれます。
#     audio_int16 = np.int16(audio_data * 32767)
    
#     # ファイルに書き出し
#     filepath = os.path.join(output_audio_dir, filename)
#     wavfile.write(filepath, fs, audio_int16)
#     print(f"音声クリップを {filepath} に保存しました（正規化なし）。")

# # 収集したデータをWAVファイルとして保存
# save_wav_clip("bright_zone_29s-30s.wav", audio_clip_B_29s, fs)
# save_wav_clip("dark_zone_29s-30s.wav", audio_clip_D_29s, fs)
# save_wav_clip("bright_zone_99s-100s.wav", audio_clip_B_99s, fs)
# save_wav_clip("dark_zone_99s-100s.wav", audio_clip_D_99s, fs)
# # ★★★ ここまで追加 ★★★

print("\n" + "="*80)
print("非線形スケール係数制御によるシミュレーション完了")
print("="*80)
