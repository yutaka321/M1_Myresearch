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
from scipy.io import wavfile  # ★★★ 音声ファイル保存用に追加 ★★★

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
ref_idx = n_speakers // 2  # 基準スピーカー

# --- スピーカー位置 ---
# 部屋の幾何学的中心を中心とし、半径3 mの円周上に等角度で配置する。
room_center = np.array([
    room_dim[0] / 2,
    room_dim[1] / 2,
    room_dim[2] / 2
])
speaker_radius = 2.0
speaker_angles = np.linspace(
    0.0, 2.0 * np.pi, n_speakers, endpoint=False
)
speaker_positions = np.array([
    room_center[0] + speaker_radius * np.cos(speaker_angles),
    room_center[1] + speaker_radius * np.sin(speaker_angles),
    np.full(n_speakers, room_center[2])
]).T

# マイク位置の基準点としても使用していた従来の円中心座標は維持する。
arc_center = np.array([room_dim[0]/2, 2.5, room_dim[2]/2])

# --- 制御点（エラーマイク位置） ---
M_B = 8     # Bright zoneのマイク数
M_D = 8     # Dark zoneのマイク数
mic_separation = 0.8
mic_radius = 0.2  # 各ゾーン中心からのマイク配置半径 [m]

# --- Position 1 のマイク位置（各ゾーン中心を囲む円形配置） ---
mic_angles_B = np.linspace(0.0, 2.0 * np.pi, M_B, endpoint=False)
mic_angles_D = np.linspace(0.0, 2.0 * np.pi, M_D, endpoint=False)
zone_center_y = arc_center[1] + 2.0
bright_zone_center_1 = np.array([arc_center[0] - mic_separation/2, zone_center_y, arc_center[2]])
dark_zone_center_1 = np.array([arc_center[0] + mic_separation/2, zone_center_y, arc_center[2]])
points_A1 = np.array([
    bright_zone_center_1[0] + mic_radius * np.cos(mic_angles_B),
    bright_zone_center_1[1] + mic_radius * np.sin(mic_angles_B),
    np.full(M_B, bright_zone_center_1[2])
]).T
points_B1 = np.array([
    dark_zone_center_1[0] + mic_radius * np.cos(mic_angles_D),
    dark_zone_center_1[1] + mic_radius * np.sin(mic_angles_D),
    np.full(M_D, dark_zone_center_1[2])
]).T

# --- Position 2 のマイク位置（30秒後の非定常環境用） ---
pos2_shift = 0.28
bright_zone_center_2 = bright_zone_center_1 + np.array([0, pos2_shift, 0])
dark_zone_center_2 = dark_zone_center_1 + np.array([0, pos2_shift, 0])
points_A2 = np.array([
    bright_zone_center_2[0] + mic_radius * np.cos(mic_angles_B),
    bright_zone_center_2[1] + mic_radius * np.sin(mic_angles_B),
    np.full(M_B, bright_zone_center_2[2])
]).T
points_B2 = np.array([
    dark_zone_center_2[0] + mic_radius * np.cos(mic_angles_D),
    dark_zone_center_2[1] + mic_radius * np.sin(mic_angles_D),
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

# --- 音圧マップ用の空間グリッド（z=2 m の xy 平面） ---
# 音圧マップの空間分解能 [m]。0.10 mでは約8000グリッド点になる。
map_grid_spacing = 0.10
map_plane_z = room_dim[2] / 2
map_x = np.arange(map_grid_spacing / 2, room_dim[0], map_grid_spacing)
map_y = np.arange(map_grid_spacing / 2, room_dim[1], map_grid_spacing)
map_x_mesh, map_y_mesh = np.meshgrid(map_x, map_y)
map_grid_points = np.column_stack((
    map_x_mesh.ravel(),
    map_y_mesh.ravel(),
    np.full(map_x_mesh.size, map_plane_z)
))

print(f"音圧マップ用RIR計算中... ({len(map_grid_points)}グリッド点)")
map_room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
for pos in speaker_positions:
    map_room.add_source(pos)
map_room.add_microphone_array(map_grid_points.T)
map_room.compute_rir()
S_map = get_per_mic_rir(
    map_room.rir, n_speakers, len(map_grid_points), max_len_L
)
H_map_true = fft(S_map, n=L_fft, axis=2)
print("音圧マップ用RIR計算完了。")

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
alpha = 2.0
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
# ブライトゾーンは音圧パワー最大化、ダークゾーンは音圧パワー最小化する。
desired_signal_B = np.zeros(n_samples)

start_time_fdaf = time.time()
x_buffer = np.zeros(L_fft)
n_blocks = (n_samples - hop_size) // hop_size + 1
error_history_A, error_history_B, ac_history = [], [], []
power_time_avg_control = np.zeros(L_fft)

# プラントモデルをマイクごとの伝達関数として初期化
H_A_model = np.copy(H_A1_true)
H_B_model = np.copy(H_B1_true)

# プラントモデルをマイクごとの伝達関数として初期化（従来法に合わせて0で初期化）
# H_A_model = np.zeros_like(H_A1_true)
# H_B_model = np.zeros_like(H_B1_true)

# フィルタ係数の完全な履歴（全スピーカー × 全タップ）
filter_history = []

# === 周波数帯域設定 ===
freqs_full = np.fft.fftfreq(L_fft, 1/fs)
control_low_freq = 100
control_high_freq = 1000

pos_band_indices = np.where((freqs_full >= control_low_freq) & (freqs_full <= control_high_freq))[0]
neg_band_indices = np.where((freqs_full <= -control_low_freq) & (freqs_full >= -control_high_freq))[0]
map_band_mask = (
    (np.abs(freqs_full) >= control_low_freq) &
    (np.abs(freqs_full) <= control_high_freq)
)
map_window_seconds = 1.0
map_snapshot_windows = {
    "30s_before": (change_time_s - map_window_seconds, change_time_s),
    "100s_before": (T - map_window_seconds, T),
}
map_power_sums = {
    name: np.zeros(len(map_grid_points), dtype=np.float64)
    for name in map_snapshot_windows
}
map_block_counts = {name: 0 for name in map_snapshot_windows}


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
reference_mic_signal_full = []
output_mic_signal_full = []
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

    # 音圧マップ用の空間音圧を計算（スナップショット窓内のみ）
    map_window_names = [
        name for name, (window_start, window_end) in map_snapshot_windows.items()
        if window_start <= current_time < window_end
    ]
    if map_window_names:
        P_map_freq = np.sum(H_map_true * U[np.newaxis, :, :], axis=1)
        P_map_band_freq = np.where(map_band_mask[np.newaxis, :], P_map_freq, 0)
        p_map_band_time = ifft(P_map_band_freq, axis=1).real
        p_map_band_valid = p_map_band_time[:, hop_size:]
        map_power_block = np.mean(p_map_band_valid ** 2, axis=1)
        for map_window_name in map_window_names:
            map_power_sums[map_window_name] += map_power_block
            map_block_counts[map_window_name] += 1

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

    # --- ステージ2: 全マイクの目標波形誤差に基づくFxNLMS ---
    p_A_valid_time = p_A_time_block[:, hop_size:]
    p_B_valid_time = p_B_time_block[:, hop_size:]

    bright_output = np.mean(p_A_valid_time, axis=0)
    dark_output = np.mean(p_B_valid_time, axis=0)
    dark_output_signal_full.append(dark_output.copy())

    # 基準スピーカーのみを駆動したときのBZ各マイクの目標応答
    d_A_primary_freq = H_A_true[:, ref_idx, :] * X[np.newaxis, :]
    d_A_primary_time_block = ifft(d_A_primary_freq, axis=1).real
    d_A_primary_control_valid = d_A_primary_time_block[:, hop_size:]

    # ★★★ ここから追加 ★★★
    # --- 特定時間の音声データを収集 ---
    # 29秒台のデータ (プラント変化直前) を収集
    if 29.0 <= current_time < 30.0:
        audio_clip_B_29s.extend(bright_output.tolist())
        audio_clip_D_29s.extend(dark_output.tolist())
    # 99秒台のデータ (シミュレーション終了直前) を収集
    elif 99.0 <= current_time < 100.0:
        audio_clip_B_99s.extend(bright_output.tolist())
        audio_clip_D_99s.extend(dark_output.tolist())
    # ★★★ ここまで追加 ★★★

    # BZは基準スピーカーの目標応答との差、DZは無音との差を最小化する。
    e_A_block = d_A_primary_control_valid - p_A_valid_time
    e_B_block = -p_B_valid_time

    E_A_control = fft(np.hstack([np.zeros((M_B, hop_size)), e_A_block]), n=L_fft)
    E_B_control = fft(np.hstack([np.zeros((M_D, hop_size)), e_B_block]), n=L_fft)

    # 目標応答に対するBZのパワー比を適応制御の指標として記録
    bright_power = np.sum(p_A_valid_time ** 2)
    dark_power = np.sum(p_B_valid_time ** 2)
    bright_reference = np.maximum(
        np.sum(d_A_primary_control_valid ** 2), epsilon
    )
    bright_diff_ratio = bright_power / bright_reference
    dark_diff_ratio = dark_power / np.maximum(bright_power, epsilon)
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

    # === 極座標分離学習による更新 ===
    # 1. 現在のフィルタを極座標表現に変換
    W_amplitude = np.abs(W) + epsilon  # 振幅（ゼロ除算防止）
    W_phase = np.angle(W)              # 位相
    
    # 2. 複素勾配から振幅・位相方向の勾配を計算
    gradient_complex = grad_A + alpha * grad_B
    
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
    # 統計記録(制御帯域内の平均)
    if len(pos_band_indices) > 0:
        amplitude_update_history.append(np.mean(np.abs(mu_amplitude_normalized[pos_band_indices] * gradient_amplitude[:, pos_band_indices])))
        phase_update_history.append(np.mean(np.abs(mu_phase_normalized[pos_band_indices] * gradient_phase[:, pos_band_indices])))

    # フィルタ係数を時間領域へ変換
    w_time_current = ifft(W, n=L_fft, axis=1).real[:, :L]
    
    # すべてのスピーカーのフィルタ係数を保存
    filter_history.append(w_time_current.copy())

    # === 振幅・位相の履歴（全マイク平均） ===
    P_A_freq = np.sum(H_A_true * U[np.newaxis, :, :], axis=1)  # 実音圧（各マイク）
    
    # 制御帯域での振幅・位相を計算（全マイクの平均）
    if len(pos_band_indices) > 0:
        # 実音圧の振幅・位相
        p_A_amp = np.mean(np.abs(P_A_freq[:, pos_band_indices]))
        p_A_phase = np.mean(np.angle(P_A_freq[:, pos_band_indices]))
        
        amplitude_error_bright_history.append(p_A_amp)
        phase_error_bright_history.append(p_A_phase)
    
    # ダークゾーン: 総音圧パワーを抑制するための実音圧履歴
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
    power_A = np.sum(p_A_valid_time**2)
    power_B = np.sum(p_B_valid_time**2)
    ac_block = 10 * np.log10(power_A / (power_B + epsilon) + epsilon)
    ac_history.append(ac_block)
    error_history_A.append(np.sum(e_A_block**2))
    error_history_B.append(np.sum(e_B_block**2))
    
    # SDR/PESQ用の信号記録（平均波形は既存の表示用、マイク別波形は評価用）
    reference_signal_full.append(
        np.mean(d_A_primary_control_valid, axis=0).copy()
    )
    output_signal_full.append(bright_output.copy())
    reference_mic_signal_full.append(d_A_primary_control_valid.copy())
    output_mic_signal_full.append(p_A_valid_time.copy())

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

# === 音圧マップの生成（30秒・100秒の直前1秒） ===
print("\n--- 音圧マップ生成 ---")
map_results = {}
for map_window_name, block_count in map_block_counts.items():
    if block_count == 0:
        print(f"{map_window_name}: 対象ブロックがないためスキップします。")
        continue

    mean_power = map_power_sums[map_window_name] / block_count
    rms_pressure = np.sqrt(np.maximum(mean_power, 0.0))
    spl_values = 20.0 * np.log10(np.maximum(rms_pressure / 20e-6, epsilon))
    map_results[map_window_name] = spl_values

if map_results:
    finite_map_values = np.concatenate([
        values[np.isfinite(values)] for values in map_results.values()
    ])
    map_vmin = float(np.min(finite_map_values))
    map_vmax = float(np.max(finite_map_values))
    if map_vmin == map_vmax:
        map_vmin -= 1.0
        map_vmax += 1.0

    map_output_dir = os.path.join(SCRIPT_DIR, "sound_pressure_maps")
    os.makedirs(map_output_dir, exist_ok=True)
    map_common = {
        "x": map_x,
        "y": map_y,
        "z": np.array(map_plane_z),
        "grid_spacing": np.array(map_grid_spacing),
        "frequency_low": np.array(control_low_freq),
        "frequency_high": np.array(control_high_freq),
        "reference_pressure": np.array(20e-6),
        "vmin": np.array(map_vmin),
        "vmax": np.array(map_vmax),
    }

    for map_window_name, spl_values in map_results.items():
        bright_map_points = points_A2 if map_window_name == "100s_before" else points_A1
        dark_map_points = points_B2 if map_window_name == "100s_before" else points_B1
        map_overlays = [
            (speaker_positions[:, 0], speaker_positions[:, 1], "^", "black", "スピーカー"),
            (bright_map_points[:, 0], bright_map_points[:, 1], "o", "white", "ブライトゾーン"),
            (dark_map_points[:, 0], dark_map_points[:, 1], "s", "white", "ダークゾーン"),
        ]
        spl_grid = spl_values.reshape(len(map_y), len(map_x))
        fig_map, ax_map = plt.subplots(figsize=(9, 6))
        image = ax_map.pcolormesh(
            map_x_mesh, map_y_mesh, spl_grid,
            shading="auto", cmap="turbo", vmin=map_vmin, vmax=map_vmax
        )
        colorbar = fig_map.colorbar(image, ax=ax_map)
        colorbar.set_label("音圧レベル [dB SPL]")
        for overlay_x, overlay_y, marker, color, label in map_overlays:
            ax_map.scatter(
                overlay_x, overlay_y, marker=marker, color=color, label=label,
                edgecolors="black" if color == "white" else None,
                s=45
            )
        ax_map.set_xlim(0, room_dim[0])
        ax_map.set_ylim(0, room_dim[1])
        ax_map.set_aspect("equal")
        ax_map.set_xlabel("x [m]")
        ax_map.set_ylabel("y [m]")
        window_start, window_end = map_snapshot_windows[map_window_name]
        ax_map.set_title(
            f"音圧マップ（{window_start:.0f}–{window_end:.0f}秒、"
            f"{control_low_freq:.0f}–{control_high_freq:.0f} Hz RMS, "
            f"z={map_plane_z:.1f} m）"
        )
        ax_map.legend(loc="upper right")
        fig_map.tight_layout()
        map_png_path = os.path.join(
            map_output_dir, f"sound_pressure_map_{map_window_name}.png"
        )
        fig_map.savefig(map_png_path, dpi=300, bbox_inches="tight")
        np.savez(
            os.path.join(map_output_dir, f"sound_pressure_map_{map_window_name}.npz"),
            **map_common,
            spl_db=spl_grid,
            block_count=np.array(map_block_counts[map_window_name]),
        )
        print(f"{map_window_name}: {map_png_path}")
else:
    print("音圧マップを生成できるスナップショットデータがありません。")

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
#if len(filter_history) > 0:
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

# === 3.5. SDRとPESQの時間推移を計算 ===
print("\n--- 3.5. SDRとPESQの時間推移を計算 ---")
reference_mic_full = np.concatenate(reference_mic_signal_full, axis=1)
output_mic_full = np.concatenate(output_mic_signal_full, axis=1)

window_length = int(1.0 * fs)
hop_length = int(0.5 * fs)

sdr_history = []
pesq_history = []
time_centers = []

n_windows = (reference_mic_full.shape[1] - window_length) // hop_length + 1

print(f"SDR/PESQ計算中... (ウィンドウ数: {n_windows})")
for w_idx in range(n_windows):
    start_idx = w_idx * hop_length
    end_idx = start_idx + window_length
    
    if end_idx > reference_mic_full.shape[1]:
        break

    time_center = (start_idx + end_idx) / 2 / fs
    time_centers.append(time_center)

    sdr_values = []
    pesq_values = []
    for mic_idx in range(M_B):
        ref_window = reference_mic_full[mic_idx, start_idx:end_idx]
        out_window = output_mic_full[mic_idx, start_idx:end_idx]

        # 各マイクのペアを個別に100-1000 Hzへ帯域制限
        ref_window_filtered = butter_bandpass_filter(
            ref_window, 100.0, 1000.0, fs
        )
        out_window_filtered = butter_bandpass_filter(
            out_window, 100.0, 1000.0, fs
        )

        # 各マイクのSDRを個別に計算
        try:
            sdr_val, _, _, _ = mir_eval.separation.bss_eval_sources(
                ref_window_filtered.reshape(1, -1),
                out_window_filtered.reshape(1, -1),
                compute_permutation=False
            )
            sdr_values.append(sdr_val[0])
        except Exception as e:
            if w_idx == 0:
                print(f"SDR計算エラー (マイク{mic_idx + 1}): {e}")

        # 各マイクのPESQを個別に計算
        try:
            from scipy.signal import resample
            ref_8k = resample(
                ref_window_filtered, len(ref_window_filtered) * 2
            )
            out_8k = resample(
                out_window_filtered, len(out_window_filtered) * 2
            )
            pesq_values.append(pesq(8000, ref_8k, out_8k, 'nb'))
        except Exception as e:
            if w_idx == 0:
                print(f"PESQ計算エラー (マイク{mic_idx + 1}): {e}")

    valid_sdr_values = [
        value for value in sdr_values if np.isfinite(value)
    ]
    valid_pesq_values = [
        value for value in pesq_values if np.isfinite(value)
    ]
    sdr_history.append(
        np.mean(valid_sdr_values) if valid_sdr_values else np.nan
    )
    pesq_history.append(
        np.mean(valid_pesq_values) if valid_pesq_values else np.nan
    )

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

# === 4. シミュレーション結果の評価 ===
print("\n--- 4. シミュレーション結果の評価 ---")
freq_axis = np.fft.rfftfreq(L_fft, 1/fs)
n_freq_bins = len(freq_axis)
W_final_freq = W[:, :n_freq_bins]

if is_non_stationary:
    H_A_final_eval = H_A2_true[:, :, :n_freq_bins]
    H_B_final_eval = H_B2_true[:, :, :n_freq_bins]
else:
    H_A_final_eval = H_A1_true[:, :, :n_freq_bins]
    H_B_final_eval = H_B1_true[:, :, :n_freq_bins]

P_A_per_mic = np.sum(H_A_final_eval * W_final_freq[np.newaxis, :, :], axis=1)
P_B_per_mic = np.sum(H_B_final_eval * W_final_freq[np.newaxis, :, :], axis=1)
P_A = np.sqrt(np.sum(np.abs(P_A_per_mic) ** 2, axis=0))
P_B = np.sqrt(np.sum(np.abs(P_B_per_mic) ** 2, axis=0))
acoustic_contrast = 20 * np.log10(P_A + epsilon) - 20 * np.log10(P_B + epsilon)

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
ax1.set_title('ブライトゾーン: 全マイク平均の振幅レベル', fontsize=13, fontweight='bold')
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
ax2.set_title('ブライトゾーン: 全マイク平均の位相（[-180°, 180°]）', fontsize=13, fontweight='bold')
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
ax3.set_title('ダークゾーン: 全マイク平均の振幅レベル', fontsize=13, fontweight='bold')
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

def finite_mean(values):
    """NaNを除外して平均を計算する。"""
    values = np.asarray(values, dtype=float)
    finite_values = values[np.isfinite(values)]
    return np.mean(finite_values) if finite_values.size > 0 else np.nan

def mean_metrics_in_time_range(
    time_values,
    sdr_values,
    pesq_values,
    start_time,
    end_time,
):
    """グラフと同じ窓中心時刻の範囲でSDR/PESQを平均する。"""
    time_values = np.asarray(time_values, dtype=float)
    sdr_values = np.asarray(sdr_values, dtype=float)
    pesq_values = np.asarray(pesq_values, dtype=float)
    mask = (time_values >= start_time) & (time_values <= end_time)
    return (
        finite_mean(sdr_values[mask]),
        finite_mean(pesq_values[mask]),
        np.count_nonzero(mask),
        time_values[mask],
    )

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

# SDR/PESQの25~30秒間（グラフのtime_centersで範囲選択）
sdr_25_30s, pesq_25_30s, sdr_25_30s_count, sdr_25_30s_centers = \
    mean_metrics_in_time_range(time_centers, sdr_history, pesq_history, 25.0, 30.0)
if sdr_25_30s_count > 0:
    print(
        f"SDR (25~30秒): {sdr_25_30s:.2f} dB "
        f"(グラフ窓中心: {sdr_25_30s_centers[0]:.2f}~{sdr_25_30s_centers[-1]:.2f}秒, "
        f"{sdr_25_30s_count}点)"
    )
    print(f"PESQ (25~30秒): {pesq_25_30s:.3f}")
else:
    print("SDR/PESQ (25~30秒): データ不足")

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

# SDR/PESQの最後の5秒間（グラフのtime_centersで範囲選択）
if len(time_centers) > 0:
    final_time = float(n_samples / fs)
    sdr_final_5s, pesq_final_5s, sdr_final_5s_count, sdr_final_5s_centers = \
        mean_metrics_in_time_range(
            time_centers,
            sdr_history,
            pesq_history,
            max(0.0, final_time - 5.0),
            final_time,
        )
    if sdr_final_5s_count > 0:
        print(
            f"SDR (最後の5秒): {sdr_final_5s:.2f} dB "
            f"(グラフ窓中心: {sdr_final_5s_centers[0]:.2f}~{sdr_final_5s_centers[-1]:.2f}秒, "
            f"{sdr_final_5s_count}点)"
        )
        print(f"PESQ (最後の5秒): {pesq_final_5s:.3f}")
    else:
        sdr_final_all = finite_mean(sdr_history)
        pesq_final_all = finite_mean(pesq_history)
        print(f"SDR (全期間): {sdr_final_all:.2f} dB")
        print(f"PESQ (全期間): {pesq_final_all:.3f}")
else:
    print("SDR/PESQ (最後の5秒): データ不足")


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

# === 従来法・提案法のAC推移を重ね合わせて保存 ===
conventional_csv_path = os.path.join(
    SCRIPT_DIR,
    "simulation_results_FxLMS + RLS (環境変化あり)_κ=0.5.csv",
)
if not os.path.isfile(conventional_csv_path):
    raise FileNotFoundError(
        f"従来法の結果CSVが見つかりません: {conventional_csv_path}"
    )

conventional_results = np.genfromtxt(
    conventional_csv_path, delimiter=",", names=True, encoding="utf-8-sig"
)
if "Time_s" not in conventional_results.dtype.names or "AC_dB" not in conventional_results.dtype.names:
    raise ValueError("従来法のCSVに必要な列（Time (s), AC (dB)）がありません。")

def average_ac_history(time_values, ac_values, window_seconds):
    """指定した時間幅の移動平均をAC履歴に適用する。"""
    time_values = np.asarray(time_values)
    ac_values = np.asarray(ac_values)
    if len(ac_values) == 0:
        return time_values, ac_values

    sample_interval = np.median(np.diff(time_values)) if len(time_values) > 1 else window_seconds
    window_samples = max(1, int(round(window_seconds / sample_interval)))
    if window_samples > len(ac_values):
        window_samples = len(ac_values)
    averaged_values = np.convolve(
        ac_values, np.ones(window_samples) / window_samples, mode="valid"
    )
    return time_values[window_samples - 1:], averaged_values

average_window_seconds = 0.1
conventional_time, conventional_ac = average_ac_history(
    conventional_results["Time_s"],
    conventional_results["AC_dB"],
    average_window_seconds,
)
proposed_time = np.arange(len(ac_history)) * hop_size / fs
proposed_time, proposed_ac = average_ac_history(
    proposed_time, ac_history, average_window_seconds
)
fig_ac_comparison, ax_ac_comparison = plt.subplots(figsize=(8, 4))
ax_ac_comparison.plot(
    conventional_time,
    conventional_ac,
    color="blue",
)
ax_ac_comparison.plot(
    proposed_time,
    proposed_ac,
    color="red",
)
ax_ac_comparison.axvline(
    30,
    color="#b22222",
    linestyle="--",
    linewidth=1.2,
    alpha=0.75,
)
ax_ac_comparison.set_xlim(0, 100)
ax_ac_comparison.set_ylim(-5, 20)
ax_ac_comparison.set_xticks(np.arange(0, 101, 20))
ax_ac_comparison.set_yticks(np.arange(-5, 21, 5))
ax_ac_comparison.set_axisbelow(True)
ax_ac_comparison.grid(
    True,
    color="0.85",
    linewidth=0.7,
)
fig_ac_comparison.subplots_adjust(left=0.08, right=0.98, bottom=0.08, top=0.98)
ac_comparison_path = os.path.join(
    SCRIPT_DIR, "ac_comparison_conventional_vs_proposed.png"
)
fig_ac_comparison.savefig(ac_comparison_path, dpi=300)
plt.close(fig_ac_comparison)
print(f"従来法・提案法のAC比較グラフを保存しました: {ac_comparison_path}")

plt.show()
