import os
import numpy as np
import matplotlib.pyplot as plt
import pyroomacoustics as pra
import time
from scipy.fft import fft, ifft
import japanize_matplotlib
from scipy.signal import butter, lfilter
from pesq import pesq
import mir_eval
import warnings

# 警告を非表示にする（SDR計算時の不要な警告等）
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ▼▼▼【モード選択】▼▼▼
is_non_stationary = True
change_time_s = 30
plot_change_times = [20, 40, 60, 80]
# ▲▲▲▲▲▲▲▲▲▲▲▲▲

# === 0. シミュレーション設定 ===
room_dim = [10, 8, 4]
fs = 4000
c = 343.0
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

def get_mic_positions(center_B, center_D):
    mic_line_B = np.linspace(- (M_B - 1) * mic_interval / 2, (M_B - 1) * mic_interval / 2, M_B)
    mic_line_D = np.linspace(- (M_D - 1) * mic_interval / 2, (M_D - 1) * mic_interval / 2, M_D)
    pts_A = np.array([center_B[0] + mic_line_B, np.full(M_B, center_B[1]), np.full(M_B, center_B[2])]).T
    pts_B = np.array([center_D[0] + mic_line_D, np.full(M_D, center_D[1]), np.full(M_D, center_D[2])]).T
    return pts_A, pts_B

zone_center_y = arc_center[1] + 2.0
bz_c1 = np.array([arc_center[0] - mic_separation/2, zone_center_y, arc_center[2]])
dz_c1 = np.array([arc_center[0] + mic_separation/2, zone_center_y, arc_center[2]])

pos_shift = 0.28
bz_c2 = bz_c1 + np.array([0, pos_shift, 0]); dz_c2 = dz_c1 + np.array([0, pos_shift, 0])
bz_c3 = bz_c2.copy(); dz_c3 = dz_c2 + np.array([0, pos_shift, 0])
bz_c4 = bz_c3 + np.array([0, pos_shift, 0]); dz_c4 = dz_c3.copy()
bz_c5 = bz_c4 + np.array([-pos_shift, 0, 0]); dz_c5 = dz_c4 + np.array([pos_shift, 0, 0])

pts_A1, pts_B1 = get_mic_positions(bz_c1, dz_c1)
pts_A2, pts_B2 = get_mic_positions(bz_c2, dz_c2)
pts_A3, pts_B3 = get_mic_positions(bz_c3, dz_c3)
pts_A4, pts_B4 = get_mic_positions(bz_c4, dz_c4)
pts_A5, pts_B5 = get_mic_positions(bz_c5, dz_c5)

mic_locations = np.vstack((pts_A1, pts_B1, pts_A2, pts_B2, pts_A3, pts_B3, pts_A4, pts_B4, pts_A5, pts_B5)).T

# === 1. RIR(部屋インパルス応答)の計算 ===
print("--- 1. RIR計算 (共通) ---")
start_time_rir = time.time()
room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
for pos in speaker_positions:
    room.add_source(pos)
room.add_microphone_array(mic_locations)
room.compute_rir()
print(f"RIR計算完了。 (所要時間: {time.time() - start_time_rir:.4f}秒)")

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

max_rir_len = max([len(r) for r_pos in room.rir for r in r_pos])
max_len_L = min(max_rir_len, L)

S_A_list, S_B_list = [], []
for i in range(5):
    S_A_list.append(get_per_mic_rir(rir_groups[i][:M_B], n_speakers, M_B, max_len_L))
    S_B_list.append(get_per_mic_rir(rir_groups[i][M_B:], n_speakers, M_D, max_len_L))

H_A_true_list = [fft(S, n=L_fft, axis=2) for S in S_A_list]
H_B_true_list = [fft(S, n=L_fft, axis=2) for S in S_B_list]

# 共通パラメータ設定
fixed_step_size = 0.1
mu_plant = 0.1
delta_norm = 1e-5
forgetting_factor = 0.85
epsilon = 1e-12

T = 100
n_samples = int(T * fs)

def butter_bandpass_filter(data, lowcut, highcut, fs, order=6):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, data)

np.random.seed(42)
white_noise = np.random.randn(n_samples)
source_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs)

desired_signal_B = np.zeros(n_samples)
n_blocks = (n_samples - hop_size) // hop_size + 1

# ▼▼▼ 実験するアルファのパターン ▼▼▼
alphas_to_test = [1.0, 2.0, 5.0, 10.0]
results = {}

print("\n=== 実験開始 ===")
for alpha in alphas_to_test:
    print(f"\n=========================================")
    print(f"=== 実験開始: alpha = {alpha} ===")
    print(f"=========================================")
    
    # 初期化
    w_initial = np.zeros((n_speakers, L))
    w_initial[:, 0] = 1.0
    W = fft(w_initial, n=L_fft, axis=1)
    
    H_A_model = np.copy(H_A_true_list[0])
    H_B_model = np.copy(H_B_true_list[0])
    
    x_buffer = np.zeros(L_fft)
    power_time_avg_control = np.zeros(L_fft)
    
    # 記録用リスト
    ac_history = []
    ident_error_A = []
    ident_error_B = []
    reference_signal_full = []
    output_signal_full = []
    
    start_time_fdaf = time.time()
    
    for i in range(n_blocks):
        current_time = i * hop_size / fs
        
        # プラント切り替え
        if is_non_stationary:
            if current_time >= 80.0: idx = 4
            elif current_time >= 60.0: idx = 3
            elif current_time >= 40.0: idx = 2
            elif current_time >= 20.0: idx = 1
            else: idx = 0
            H_A_true, H_B_true = H_A_true_list[idx], H_B_true_list[idx]
        else:
            H_A_true, H_B_true = H_A_true_list[0], H_B_true_list[0]
            
        start = i * hop_size
        x_buffer[:hop_size] = x_buffer[hop_size:]
        x_buffer[hop_size:] = source_signal[start : start + hop_size]
        X = fft(x_buffer, n=L_fft)
        U = W * X
        
        # 音圧計算
        p_A_time_block = ifft(np.sum(H_A_true * U[np.newaxis, :, :], axis=1), axis=1).real
        p_B_time_block = ifft(np.sum(H_B_true * U[np.newaxis, :, :], axis=1), axis=1).real
        P_A_observed = fft(p_A_time_block, axis=1)
        P_B_observed = fft(p_B_time_block, axis=1)
        
        # ステージ1: プラント同定
        p_model_A_freq = np.sum(H_A_model * U[np.newaxis, :, :], axis=1)
        p_model_B_freq = np.sum(H_B_model * U[np.newaxis, :, :], axis=1)
        E_ident_A = P_A_observed - p_model_A_freq
        E_ident_B = P_B_observed - p_model_B_freq
        
        ident_error_A.append(np.mean(np.abs(E_ident_A)**2))
        ident_error_B.append(np.mean(np.abs(E_ident_B)**2))
        
        norm_power_plant = np.sum(np.abs(U)**2, axis=0)
        grad_H_A = np.conj(U)[np.newaxis, :, :] * E_ident_A[:, np.newaxis, :]
        grad_H_B = np.conj(U)[np.newaxis, :, :] * E_ident_B[:, np.newaxis, :]
        H_A_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_A
        H_B_model += (mu_plant / (delta_norm + norm_power_plant)) * grad_H_B
        
        # ステージ2: 音場制御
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
        
        X_filtered_A_per_mic = H_A_model * X
        X_filtered_B_per_mic = H_B_model * X
        grad_A = np.sum(np.conj(X_filtered_A_per_mic) * E_A_control[:, np.newaxis, :], axis=0)
        grad_B = np.sum(np.conj(X_filtered_B_per_mic) * E_B_control[:, np.newaxis, :], axis=0)
        
        inst_power_A = np.sum(np.abs(X_filtered_A_per_mic)**2, axis=(0,1))
        inst_power_B = np.sum(np.abs(X_filtered_B_per_mic)**2, axis=(0,1))
        current_power = inst_power_A + alpha * inst_power_B
        power_time_avg_control = forgetting_factor * power_time_avg_control + (1 - forgetting_factor) * current_power
        
        # 極座標分離学習更新
        W_amplitude = np.abs(W) + epsilon
        W_phase = np.angle(W)
        gradient_complex = -1 * grad_A + alpha * grad_B
        W_normalized = W / (W_amplitude + epsilon)
        gradient_amplitude = np.real(gradient_complex * np.conj(W_normalized))
        gradient_phase = np.imag(gradient_complex * np.conj(W_normalized))
        
        mu_norm = fixed_step_size / (delta_norm + power_time_avg_control)
        W_amplitude_new = np.clip(W_amplitude + mu_norm * gradient_amplitude, epsilon, 2.0)
        W_phase_new = W_phase + mu_norm * gradient_phase
        
        W = W_amplitude_new * np.exp(1j * W_phase_new)
        W[fixed_index, :] = fixed_gain
        
        # パフォーマンス記録
        power_A = np.mean(p_A_valid_time**2)
        power_B = np.mean(p_B_valid_time**2)
        ac_history.append(10 * np.log10(power_A / (power_B + epsilon) + epsilon))
        
        reference_signal_full.append(d_A_primary_control_valid[0, :].copy())
        output_signal_full.append(p_A_valid_time[0, :].copy())
        
        if (i + 1) % (fs // hop_size * 10) == 0:
            print(f"[{alpha}] 経過時間 {current_time+1:.0f}秒完了")

    print(f"FDAF完了。 (所要時間: {time.time() - start_time_fdaf:.2f}秒)")
    
    # SDRとPESQの時間推移を計算
    print(f"SDR/PESQ計算中...")
    reference_full = np.concatenate(reference_signal_full)
    output_full = np.concatenate(output_signal_full)
    window_length = int(1.0 * fs)
    hop_length = int(0.5 * fs)
    n_windows = (len(reference_full) - window_length) // hop_length + 1
    
    sdr_hist, pesq_hist, time_centers = [], [], []
    for w_idx in range(n_windows):
        start_idx = w_idx * hop_length
        end_idx = start_idx + window_length
        ref_window = butter_bandpass_filter(reference_full[start_idx:end_idx], 100.0, 1000.0, fs)
        out_window = butter_bandpass_filter(output_full[start_idx:end_idx], 100.0, 1000.0, fs)
        time_centers.append((start_idx + end_idx) / 2 / fs)
        
        try:
            sdr_val, _, _, _ = mir_eval.separation.bss_eval_sources(
                ref_window.reshape(1, -1), out_window.reshape(1, -1), compute_permutation=False)
            sdr_hist.append(sdr_val[0])
        except:
            sdr_hist.append(np.nan)
            
        try:
            from scipy.signal import resample
            ref_8k = resample(ref_window, len(ref_window) * 2)
            out_8k = resample(out_window, len(out_window) * 2)
            pesq_hist.append(pesq(8000, ref_8k, out_8k, 'nb'))
        except:
            pesq_hist.append(np.nan)

    # 結果を辞書に保存
    results[alpha] = {
        'ac': np.array(ac_history),
        'ident_A': np.array(ident_error_A),
        'ident_B': np.array(ident_error_B),
        'sdr': np.array(sdr_hist),
        'pesq': np.array(pesq_hist),
        'time_centers': np.array(time_centers)
    }


# ==========================================
# グラフの重ね合わせ表示
# ==========================================
print("\n--- グラフ生成中 ---")
time_axis = np.arange(n_blocks) * hop_size / fs

def add_change_lines(ax):
    if is_non_stationary:
        for t in plot_change_times:
            ax.axvline(x=t, color='black', linestyle='--', alpha=0.3)

# 1. プラント同定誤差
fig_ident, axes_ident = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for alpha in alphas_to_test:
    ident_A_db = 10 * np.log10(results[alpha]['ident_A'] + epsilon)
    axes_ident[0].plot(time_axis, ident_A_db, label=f'$\\alpha$={alpha}', alpha=0.8)
axes_ident[0].set_title('プラント同定誤差 (ブライトゾーン)')
axes_ident[0].set_ylabel('誤差パワー [dB]')
axes_ident[0].grid(True)
axes_ident[0].legend()
add_change_lines(axes_ident[0])

for alpha in alphas_to_test:
    ident_B_db = 10 * np.log10(results[alpha]['ident_B'] + epsilon)
    axes_ident[1].plot(time_axis, ident_B_db, label=f'$\\alpha$={alpha}', alpha=0.8)
axes_ident[1].set_title('プラント同定誤差 (ダークゾーン)')
axes_ident[1].set_ylabel('誤差パワー [dB]')
axes_ident[1].set_xlabel('時間 [s]')
axes_ident[1].grid(True)
axes_ident[1].legend()
add_change_lines(axes_ident[1])
plt.tight_layout()

# 2. 音響コントラスト
fig_ac, ax_ac = plt.subplots(figsize=(12, 5))
for alpha in alphas_to_test:
    ax_ac.plot(time_axis, results[alpha]['ac'], label=f'$\\alpha$={alpha}', linewidth=1.5, alpha=0.8)
ax_ac.set_title('音響コントラスト (AC) の推移比較')
ax_ac.set_xlabel('時間 [s]')
ax_ac.set_ylabel('音響コントラスト [dB]')
ax_ac.grid(True)
ax_ac.legend()
add_change_lines(ax_ac)
plt.tight_layout()

# 3. SDR / PESQ
fig_eval, axes_eval = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for alpha in alphas_to_test:
    axes_eval[0].plot(results[alpha]['time_centers'], results[alpha]['sdr'], label=f'$\\alpha$={alpha}', alpha=0.8)
axes_eval[0].set_title('Signal-to-Distortion Ratio (SDR) の推移比較')
axes_eval[0].set_ylabel('SDR [dB]')
axes_eval[0].grid(True)
axes_eval[0].legend()
add_change_lines(axes_eval[0])

for alpha in alphas_to_test:
    axes_eval[1].plot(results[alpha]['time_centers'], results[alpha]['pesq'], label=f'$\\alpha$={alpha}', alpha=0.8)
axes_eval[1].set_title('PESQ の推移比較')
axes_eval[1].set_ylabel('PESQ')
axes_eval[1].set_xlabel('時間 [s]')
axes_eval[1].grid(True)
axes_eval[1].legend()
add_change_lines(axes_eval[1])
plt.tight_layout()

plt.show()
print("処理が完了しました。")