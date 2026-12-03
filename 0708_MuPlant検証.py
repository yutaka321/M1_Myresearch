import os
import numpy as np
import matplotlib.pyplot as plt
import pyroomacoustics as pra
import time
from scipy.fft import fft, ifft
import japanize_matplotlib # 日本語表示を有効化
from scipy.signal import butter, lfilter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ▼▼▼【モード選択】▼▼▼
is_non_stationary = True
change_time_s = 30
plot_change_times = [20, 40, 60, 80]  
# ▲▲▲▲▲▲▲▲▲▲▲▲▲

# === 0. シミュレーション設定 ===
room_dim = [10, 8, 4]
fs = 4000
n_speakers = 10
arc_center = np.array([room_dim[0]/2, 2.5, room_dim[2]/2])
radius = 1.5
angles = np.linspace(-0.45, 0.45, n_speakers)
speaker_positions = np.array([
    arc_center[0] + radius * np.cos(angles),
    arc_center[1] + radius * np.sin(angles),
    np.full(n_speakers, arc_center[2])
]).T

fixed_index = n_speakers - 1
fixed_gain = 1 + 0j

M_B = 8     
M_D = 8     
mic_separation = 0.8
mic_interval = 0.04

mic_line_B = np.linspace(- (M_B - 1) * mic_interval / 2, (M_B - 1) * mic_interval / 2, M_B)
mic_line_D = np.linspace(- (M_D - 1) * mic_interval / 2, (M_D - 1) * mic_interval / 2, M_D)
zone_center_y = arc_center[1] + 2.0
bright_zone_center_1 = np.array([arc_center[0] - mic_separation/2, zone_center_y, arc_center[2]])
dark_zone_center_1 = np.array([arc_center[0] + mic_separation/2, zone_center_y, arc_center[2]])

# 座標の計算 (Position 1~5)
pos_shift = 0.28
zones_B = [bright_zone_center_1]
zones_D = [dark_zone_center_1]
shifts = [np.array([0, pos_shift, 0]), np.array([0, 0, 0]), np.array([0, pos_shift, 0]), np.array([-pos_shift, 0, 0])]
shifts_D = [np.array([0, pos_shift, 0]), np.array([0, pos_shift, 0]), np.array([0, 0, 0]), np.array([pos_shift, 0, 0])]

for i in range(4):
    zones_B.append(zones_B[-1] + shifts[i])
    zones_D.append(zones_D[-1] + shifts_D[i])

mic_locations_list = []
for zb, zd in zip(zones_B, zones_D):
    pA = np.array([zb[0] + mic_line_B, np.full(M_B, zb[1]), np.full(M_B, zb[2])]).T
    pB = np.array([zd[0] + mic_line_D, np.full(M_D, zd[1]), np.full(M_D, zd[2])]).T
    mic_locations_list.extend([pA, pB])

mic_locations = np.vstack(mic_locations_list).T

# === 1. RIR(部屋インパルス応答)の計算 ===
print("--- 1. RIR計算 (Position 1〜5) ---")
room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
for pos in speaker_positions:
    room.add_source(pos)
room.add_microphone_array(mic_locations)
room.compute_rir()
print("RIR計算完了。")

L = 128
L_fft = 2 * L
hop_size = L

zone_mic_count = M_B + M_D
rir_groups = [room.rir[i * zone_mic_count:(i + 1) * zone_mic_count] for i in range(5)]

def get_per_mic_rir(s_all_mics, n_speakers, M_zone, max_len):
    s_per_mic = np.zeros((M_zone, n_speakers, max_len))
    for m_idx in range(M_zone):
        for s_idx in range(n_speakers):
            rir = s_all_mics[m_idx][s_idx]
            len_to_copy = min(len(rir), max_len)
            s_per_mic[m_idx, s_idx, :len_to_copy] = rir[:len_to_copy]
    return s_per_mic

max_rir_len = max(len(rir) for rir_list_pos in room.rir for rir in rir_list_pos)
max_len_L = min(max_rir_len, L)

H_true_list = []
for i in range(5):
    S_A = get_per_mic_rir(rir_groups[i][:M_B], n_speakers, M_B, max_len_L)
    S_B = get_per_mic_rir(rir_groups[i][M_B:], n_speakers, M_D, max_len_L)
    H_true_list.append((fft(S_A, n=L_fft, axis=2), fft(S_B, n=L_fft, axis=2)))

# === 2. 初期フィルタ設定 ===
w_initial = np.zeros((n_speakers, L))
w_initial[:, 0] = 1.0

# === 3. 信号生成 ===
T = 100
n_samples = int(T * fs)
def butter_bandpass_filter(data, lowcut, highcut, fs, order=6):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return lfilter(b, a, data)

np.random.seed(42)
white_noise = np.random.randn(n_samples)
source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)
desired_signal_B = np.zeros(n_samples)
n_blocks = (n_samples - hop_size) // hop_size + 1

# === 4. シミュレーション実行関数 ===
def run_simulation(mu_plant_val):
    print(f"--- 実行開始: mu_plant = {mu_plant_val} ---")
    W = fft(w_initial, n=L_fft, axis=1)
    H_A_model = np.copy(H_true_list[0][0])
    H_B_model = np.copy(H_true_list[0][1])
    
    x_buffer = np.zeros(L_fft)
    ident_error_history_A = []
    
    fixed_step_size = 0.1
    alpha = 10.0
    delta_norm = 1e-5
    forgetting_factor = 0.85
    epsilon = 1e-12
    power_time_avg_control = np.zeros(L_fft)

    for i in range(n_blocks):
        current_time = i * hop_size / fs
        
        # プラント変更
        if is_non_stationary:
            if current_time >= 80.0: idx = 4
            elif current_time >= 60.0: idx = 3
            elif current_time >= 40.0: idx = 2
            elif current_time >= 20.0: idx = 1
            else: idx = 0
            H_A_true, H_B_true = H_true_list[idx]
        else:
            H_A_true, H_B_true = H_true_list[0]

        start = i * hop_size
        x_buffer[:hop_size] = x_buffer[hop_size:]
        x_buffer[hop_size:] = source_signal[start : start + hop_size]
        X = fft(x_buffer, n=L_fft)
        U = W * X

        p_A_time_block = ifft(np.sum(H_A_true * U[np.newaxis, :, :], axis=1), axis=1).real
        p_B_time_block = ifft(np.sum(H_B_true * U[np.newaxis, :, :], axis=1), axis=1).real
        P_A_observed = fft(p_A_time_block, axis=1)
        P_B_observed = fft(p_B_time_block, axis=1)

        # ステージ1: プラント同定 NLMS
        p_model_A_freq = np.sum(H_A_model * U[np.newaxis, :, :], axis=1)
        p_model_B_freq = np.sum(H_B_model * U[np.newaxis, :, :], axis=1)
        
        E_ident_A = P_A_observed - p_model_A_freq
        E_ident_B = P_B_observed - p_model_B_freq

        ident_power_A = np.mean(np.abs(E_ident_A)**2)
        ident_error_history_A.append(ident_power_A)

        norm_power_plant = np.sum(np.abs(U)**2, axis=0)
        grad_H_A = np.conj(U)[np.newaxis, :, :] * E_ident_A[:, np.newaxis, :]
        grad_H_B = np.conj(U)[np.newaxis, :, :] * E_ident_B[:, np.newaxis, :]
        
        H_A_model += (mu_plant_val / (delta_norm + norm_power_plant)) * grad_H_A
        H_B_model += (mu_plant_val / (delta_norm + norm_power_plant)) * grad_H_B

        # ステージ2: 音場制御 FxNLMS (制御系も動かさないと同定に影響が出るため簡略化して実行)
        d_A_primary_control_freq = H_A_true[:, fixed_index, :] * X
        d_A_primary_control_valid = ifft(d_A_primary_control_freq, axis=1).real[:, hop_size:]
        p_A_valid_time = p_A_time_block[:, hop_size:]
        p_B_valid_time = p_B_time_block[:, hop_size:]
        e_A_block = d_A_primary_control_valid - p_A_valid_time
        e_B_block = desired_signal_B[start : start + hop_size] - p_B_valid_time

        E_A_control = fft(np.hstack([np.zeros((M_B, hop_size)), e_A_block]), n=L_fft)
        E_B_control = fft(np.hstack([np.zeros((M_D, hop_size)), e_B_block]), n=L_fft)

        X_filtered_A_per_mic = H_A_model * X
        X_filtered_B_per_mic = H_B_model * X
        
        grad_A = np.sum(np.conj(X_filtered_A_per_mic) * E_A_control[:, np.newaxis, :], axis=0)
        grad_B = np.sum(np.conj(X_filtered_B_per_mic) * E_B_control[:, np.newaxis, :], axis=0)

        current_power = np.sum(np.abs(X_filtered_A_per_mic)**2, axis=(0,1)) + alpha * np.sum(np.abs(X_filtered_B_per_mic)**2, axis=(0,1))
        power_time_avg_control = forgetting_factor * power_time_avg_control + (1 - forgetting_factor) * current_power

        W_amplitude = np.abs(W) + epsilon
        W_phase = np.angle(W)
        gradient_complex = -1 * grad_A + alpha * grad_B
        W_normalized = W / (W_amplitude + epsilon)
        gradient_amplitude = np.real(gradient_complex * np.conj(W_normalized))
        gradient_phase = np.imag(gradient_complex * np.conj(W_normalized))
        
        mu_norm = fixed_step_size / (delta_norm + power_time_avg_control)
        W_amplitude_new = np.minimum(np.maximum(W_amplitude + mu_norm * gradient_amplitude, epsilon), 2.0)
        W_phase_new = W_phase + mu_norm * gradient_phase
        
        W = W_amplitude_new * np.exp(1j * W_phase_new)
        W[fixed_index, :] = fixed_gain

    return ident_error_history_A

# === 5. 実験とグラフ描画 ===
mu_plant_patterns = [0.1, 0.3, 0.5, 1.0, 1.5, 2.0]
results = {}

# 実験の実行
start_time_all = time.time()
for mu_p in mu_plant_patterns:
    results[mu_p] = run_simulation(mu_p)
print(f"全シミュレーション完了。 (所要時間: {time.time() - start_time_all:.2f}秒)")

# グラフ化
time_axis = np.arange(n_blocks) * hop_size / fs
epsilon = 1e-12

plt.figure(figsize=(12, 7))
colors = plt.cm.viridis(np.linspace(0, 0.9, len(mu_plant_patterns)))

for idx, mu_p in enumerate(mu_plant_patterns):
    ident_error_db = 10 * np.log10(np.array(results[mu_p]) + epsilon)
    plt.plot(time_axis, ident_error_db, label=f'mu_plant = {mu_p}', color=colors[idx], alpha=0.85, linewidth=1.5)

if is_non_stationary:
    for i, t in enumerate(plot_change_times):
        plt.axvline(x=t, color='black', linestyle='--', linewidth=1.5, alpha=0.7, label='プラント変化' if i == 0 else None)

plt.xlabel('時間 [s]', fontsize=12)
plt.ylabel('同定誤差パワー (ブライトゾーン) [dB]', fontsize=12)
plt.title('ステップサイズ (mu_plant) の違いによるプラント同定誤差の推移比較', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.4)
plt.legend(loc='upper right', fontsize=11, bbox_to_anchor=(1.2, 1.0))
plt.tight_layout()
plt.show()