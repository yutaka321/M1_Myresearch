import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter
import pyroomacoustics as pra
import japanize_matplotlib # 
import pandas as pd # ★★★ ファイル出力のためにpandasをインポート ★★★
import time
import os # ★★★ この行を追加 ★★★
from scipy.io import wavfile # ★★★ この行を追加 ★★★

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ▼▼▼【モード選択】▼▼▼
# 1. アルゴリズム選択
# True: FxLMS単体 (プラントモデルは固定)
# False: FxLMS + RLS (プラントモデルをオンライン推定)
use_ideal_plant = False

# 2. 環境選択
# True: 非定常環境 (30秒でプラントが変化) --- Figure 6 のシナリオ
# False: 定常環境 (プラントは変化しない) --- Figure 5 のシナリオ
is_non_stationary = True
# ▲▲▲▲▲▲▲▲▲▲▲▲▲

def generate_rir_plant(room_dims, fs, speaker_locs, mic_locs, filter_len):
    """pyroomacousticsを用いて音響プラント(RIR)を生成する"""
    room = pra.ShoeBox(room_dims, fs=fs, max_order=0, sigma2_awgn=0)
    for loc in speaker_locs:
        room.add_source(loc)
    room.add_microphone_array(mic_locs.T)
    room.compute_rir()
    num_mics = mic_locs.shape[0]
    num_speakers = speaker_locs.shape[0]
    H = np.zeros((num_mics, num_speakers, filter_len))
    for m in range(num_mics):
        for s in range(num_speakers):
            rir_len = len(room.rir[m][s])
            len_to_copy = min(rir_len, filter_len)
            H[m, s, :len_to_copy] = room.rir[m][s][:len_to_copy]
    return H

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    """帯域フィルタを適用する関数"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = lfilter(b, a, data)
    return y

# --- 1. システムパラメータの設定 ---
L = 10      # スピーカー数
M_B = 8     # Bright zoneのマイク数
M_D = 8     # Dark zoneのマイク数
K = 128     # 制御フィルタの長さ
J = 128     # プラントモデルの長さ

# アルゴリズムのパラメータ
mu = 0.1            # ステップサイズ (μ)
lam = 0.99995       # RLS 忘却係数 (λ)
delta = 1e-5        # RLS 正則化パラメータ (δ)
kappa = 0.5         # 重み係数 (κ)
beta = 1e-6         # 正規化のための小さな正の定数 (β)

# シミュレーション設定
fs = 4000           # サンプリング周波数 (Hz)
sim_time_s = 100     # シミュレーション時間 (秒)
N = int(sim_time_s * fs) # 全サンプル数
change_time_s = 30  # プラントが変化する時間 (秒)
change_sample = int(change_time_s * fs)

# --- 2. RIR計算による「真の」音響プラントの準備 ---
print("RIRを用いて音響プラントを生成しています...")
room_dims = [10, 8, 4]; radius = 1.5
arc_center = np.array([room_dims[0]/2, 2.5, room_dims[2]/2])
angles = np.linspace(-0.45, 0.45, L)
speaker_locs = np.array([arc_center[0] + radius * np.cos(angles), arc_center[1] + radius * np.sin(angles), np.full(L, arc_center[2])]).T
mic_separation = 0.8; mic_interval = 0.04
mic_line = np.linspace(- (M_B - 1) * mic_interval / 2, (M_B - 1) * mic_interval / 2, M_B)
zone_center_y = arc_center[1] + 2.0
bright_zone_center_1 = np.array([arc_center[0] - mic_separation/2, zone_center_y, arc_center[2]])
dark_zone_center_1 = np.array([arc_center[0] + mic_separation/2, zone_center_y, arc_center[2]])
bright_mics_locs1 = np.array([bright_zone_center_1[0] + mic_line, np.full(M_B, bright_zone_center_1[1]), np.full(M_B, bright_zone_center_1[2])]).T
dark_mics_locs1 = np.array([dark_zone_center_1[0] + mic_line, np.full(M_D, dark_zone_center_1[1]), np.full(M_D, dark_zone_center_1[2])]).T
pos2_shift = 0.28
bright_zone_center_2 = bright_zone_center_1 + np.array([0, pos2_shift, 0])
dark_zone_center_2 = dark_zone_center_1 + np.array([0, pos2_shift, 0])
bright_mics_locs2 = np.array([bright_zone_center_2[0] + mic_line, np.full(M_B, bright_zone_center_2[1]), np.full(M_B, bright_zone_center_2[2])]).T
dark_mics_locs2 = np.array([dark_zone_center_2[0] + mic_line, np.full(M_D, dark_zone_center_2[1]), np.full(M_D, dark_zone_center_2[2])]).T
H_B_true1 = generate_rir_plant(room_dims, fs, speaker_locs, bright_mics_locs1, J)
H_D_true1 = generate_rir_plant(room_dims, fs, speaker_locs, dark_mics_locs1, J)
H_B_true2 = generate_rir_plant(room_dims, fs, speaker_locs, bright_mics_locs2, J)
H_D_true2 = generate_rir_plant(room_dims, fs, speaker_locs, dark_mics_locs2, J)
print("プラント生成完了。")

# --- 3. 音源信号と目標信号の準備 ---
white_noise = np.random.randn(N)
x_signal = butter_bandpass_filter(white_noise, 100.0, 1000.0, fs, order=6)
center_speaker_idx = L // 2 
p_T_ir = H_B_true1[:, center_speaker_idx, :]

# --- 4. 変数の初期化 ---
w = np.zeros((L * K, 1))
for l in range(L): w[l * K, 0] = 1.0
H_B_tilde = np.zeros((M_B, L, J))
H_D_tilde = np.zeros((M_D, L, J))

algo_mode_str = "FxLMS単体" if use_ideal_plant else "FxLMS + RLS"
env_mode_str = "環境変化あり" if is_non_stationary else "環境変化なし"
mode_string = f"{algo_mode_str} ({env_mode_str})"
mode_tag = mode_string.replace(' ', '_').replace('(', '').replace(')', '')
print(f"\nモード: {mode_string}\n")

if use_ideal_plant:
    H_B_tilde = np.copy(H_B_true1)
    H_D_tilde = np.copy(H_D_true1)
else:
    Q = (1 / delta) * np.identity(L * J)

x_control_hist = np.zeros(K); x_conv_hist = np.zeros(J)
u_hist = np.zeros((L, J)); fx_hist_B = np.zeros((M_B, L, K))
fx_hist_D = np.zeros((M_D, L, K)); mse_history = np.zeros(N)
ac_history = np.zeros(N)

# --- 5. メインシミュレーションループ ---
print("シミュレーションを開始します...")

start_time = time.time()  # シミュレーション開始時間を記録
ten_second_sample = int(10 * fs) # 10秒時点のサンプル数を計算

H_B_true = H_B_true1; H_D_true = H_D_true1

# # ★★★ ここから追加 ★★★
# # --- 音声データ保存用の変数を初期化 ---
# audio_clip_B_29s, audio_clip_D_29s = [], []
# audio_clip_B_99s, audio_clip_D_99s = [], []
# # ゾーン別全区間波形の記録用
# bright_waveform_full = []
# dark_waveform_full = []
# # ★★★ ここまで追加 ★★★

for n in range(N):

    # --- 10秒経過時点で平均実行時間を計算して表示 ---
    if n == ten_second_sample:
        # 10秒時点の実際の経過時間を取得
        elapsed_time = time.time() - start_time
        # シミュレーション1秒あたりの平均時間を計算
        avg_time_per_sim_second = elapsed_time / 10.0
        print("-" * 50)
        print(f"【10秒経過時点】 シミュレーション1秒あたりの平均計算時間: {avg_time_per_sim_second:.4f} 秒")
        print("-" * 50)
        
    # ▼▼▼【修正】環境変化の有無を is_non_stationary フラグで制御 ▼▼▼
    if is_non_stationary and n > 0 and n == change_sample:
        print(f"\n{change_time_s}秒経過。プラントを変化させます。\n")
        H_B_true = H_B_true2
        H_D_true = H_D_true2
        
        if use_ideal_plant:
            print("物理プラントのみ変化。FxLMSは古い(Position 1の)プラントモデルを使い続けます。")
            # H_tilde は更新しないことで「Without OPM」を模擬
    # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    # --- A. 信号の生成 ---
    x_n = x_signal[n]
    x_control_hist = np.roll(x_control_hist, 1); x_control_hist[0] = x_n
    u_n = np.zeros(L); w_reshaped = w.reshape((L, K))
    for l in range(L): u_n[l] = np.dot(w_reshaped[l, :], x_control_hist)
    u_hist = np.roll(u_hist, 1, axis=1); u_hist[:, 0] = u_n
    p_B_n = np.zeros(M_B); p_D_n = np.zeros(M_D)
    for m in range(M_B):
        for l in range(L): p_B_n[m] += np.dot(H_B_true[m, l, :], u_hist[l, :])
    for m in range(M_D):
        for l in range(L): p_D_n[m] += np.dot(H_D_true[m, l, :], u_hist[l, :])
    p_T_n = np.zeros(M_B); len_to_conv = min(len(x_control_hist), p_T_ir.shape[1]) 
    for m in range(M_B): p_T_n[m] = np.dot(p_T_ir[m, :], x_control_hist[:len_to_conv])

    # # ゾーンごとの代表マイク波形を記録
    # bright_waveform_full.append(p_B_n[0])
    # dark_waveform_full.append(p_D_n[0])

    # # ★★★ ここから追加 ★★★
    # # --- 特定時間の音声データを収集 ---
    # current_time = n / fs
    # # 29秒台のデータ (プラント変化直前) を収集
    # if 29.0 <= current_time < 30.0:
    #     # 各ゾーンの1番目のマイクの音圧をリストに追加
    #     audio_clip_B_29s.append(p_B_n[0])
    #     audio_clip_D_29s.append(p_D_n[0])
    # # 99秒台のデータ (シミュレーション終了直前) を収集
    # elif 99.0 <= current_time < 100.0:
    #     audio_clip_B_99s.append(p_B_n[0])
    #     audio_clip_D_99s.append(p_D_n[0])
    # # ★★★ ここまで追加 ★★★

    # --- B. 制御フィルタの更新 (正規化FxLMS) ---
    x_conv_hist = np.roll(x_conv_hist, 1); x_conv_hist[0] = x_n
    for m in range(M_B):
        for l in range(L):
            fx_n_ml = np.dot(H_B_tilde[m, l, :], x_conv_hist)
            fx_hist_B[m, l, :] = np.roll(fx_hist_B[m, l, :], 1); fx_hist_B[m, l, 0] = fx_n_ml
    for m in range(M_D):
        for l in range(L):
            fx_n_ml = np.dot(H_D_tilde[m, l, :], x_conv_hist)
            fx_hist_D[m, l, :] = np.roll(fx_hist_D[m, l, :], 1); fx_hist_D[m, l, 0] = fx_n_ml
    R_B_tilde_T = fx_hist_B.reshape(M_B, L * K)
    R_D_tilde_T = fx_hist_D.reshape(M_D, L * K)
    e_B = p_B_n - p_T_n; e_D = p_D_n
    grad_J = kappa * np.dot(R_B_tilde_T.T, e_B) + (1 - kappa) * np.dot(R_D_tilde_T.T, e_D)
    power = np.sum(R_B_tilde_T**2) + np.sum(R_D_tilde_T**2)
    w -= (mu / (beta + power)) * grad_J.reshape(-1, 1)

    # --- C. プラントモデルの更新 (RLS/OPM) ---
    if not use_ideal_plant:
        u_vec = u_hist.flatten().reshape(-1, 1)
        k_num = (1/lam) * np.dot(Q, u_vec); k_den = 1 + (1/lam) * np.dot(u_vec.T, np.dot(Q, u_vec))
        k = k_num / k_den
        p_B_tilde_n = np.zeros(M_B); H_B_tilde_reshaped = H_B_tilde.reshape(M_B, L*J)
        for m in range(M_B): p_B_tilde_n[m] = np.dot(H_B_tilde_reshaped[m, :], u_vec).item()
        xi_B = p_B_n - p_B_tilde_n
        H_B_tilde_reshaped += np.dot(xi_B.reshape(-1, 1), k.T)
        H_B_tilde = H_B_tilde_reshaped.reshape(M_B, L, J)
        p_D_tilde_n = np.zeros(M_D); H_D_tilde_reshaped = H_D_tilde.reshape(M_D, L*J)
        for m in range(M_D): p_D_tilde_n[m] = np.dot(H_D_tilde_reshaped[m, :], u_vec).item()
        xi_D = p_D_n - p_D_tilde_n
        H_D_tilde_reshaped += np.dot(xi_D.reshape(-1, 1), k.T)
        H_D_tilde = H_D_tilde_reshaped.reshape(M_D, L, J)
        Q = (1/lam) * Q - (1/lam) * np.dot(k, np.dot(u_vec.T, Q))

    # --- D. パフォーマンス評価 ---
    mse_history[n] = 10 * np.log10(np.mean(e_B**2) / (np.mean(p_T_n**2) + 1e-10) + 1e-10)
    ac_history[n] = 10 * np.log10(np.mean(p_B_n**2) / (np.mean(p_D_n**2) + 1e-10) + 1e-10)
    if n > 0 and n % fs == 0:
        print(f"経過時間: {n/fs:.0f}秒, MSE: {np.mean(mse_history[n-fs:n]):.2f} dB, AC: {np.mean(ac_history[n-fs:n]):.2f} dB")
print("シミュレーションが完了しました。")

time_axis = np.arange(N) / fs

# ★★★ 結果をCSVファイルに保存 (ファイル名を動的に変更) ★★★
# f-string を使ってファイル名に変数を埋め込む
filename = f"simulation_results_{mode_string}_κ={kappa}.csv"
print(f"\nシミュレーション結果を '{filename}' に保存しています...")

df = pd.DataFrame({
    'Time (s)': time_axis,
    'MSE (dB)': mse_history,
    'AC (dB)': ac_history
})
df.to_csv(filename, index=False)
print("保存が完了しました。")
# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★

# --- 6. 結果のプロット ---
def moving_average(a, n=fs//10):
    ret = np.cumsum(a, dtype=float); ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n

plt.figure(figsize=(8, 6))
plt.suptitle(f'{mode_string}, κ={kappa}', fontsize=14)

time_axis = np.arange(N) / fs
ma_points = len(moving_average(mse_history))
time_axis_ma = time_axis[:ma_points]

ax1 = plt.subplot(2, 1, 1)
plt.plot(time_axis_ma, moving_average(mse_history), label=mode_string)
if is_non_stationary:
    plt.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
plt.title('Mean Square Error (MSE) in Bright Zone')
plt.xlabel('Time (s)')
plt.ylabel('MSE (dB)')
plt.grid(True)
plt.legend()
plt.ylim(-30, 20)

ax2 = plt.subplot(2, 1, 2)
plt.plot(time_axis_ma, moving_average(ac_history), label=mode_string)
if is_non_stationary:
    plt.axvline(x=change_time_s, color='r', linestyle='--', label='プラント変化')
plt.title('Acoustic Contrast (AC) between Zones')
plt.xlabel('Time (s)')
plt.ylabel('AC (dB)')
plt.grid(True)
plt.legend()
plt.ylim(-5, 20)

plt.tight_layout(rect=[0, 0, 1, 0.96])
# ▼▼▼【修正箇所】この行を追加 ▼▼▼
# figsizeで設定した(5, 7)インチのサイズを、解像度100 dpiで保存します。
# これにより、横(5*100)x縦(7*100) = 500x700ピクセルの画像が作成されます。
plt.savefig('result_graph.png', dpi=100)
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲


# # ★★★ ここから追加 ★★★
# print("\n--- 8. 特定時点の音声データを保存 (従来法) ---")
# output_audio_dir = "simulation_audio_clips_conventional"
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
# ★★★ ここまで追加 ★★★


# # === 9. ブライト/ダークゾーン波形のCSV保存と可視化 ===
# print("\n--- 9. ゾーン別波形の保存とプロット ---")
# if bright_waveform_full and dark_waveform_full:
#     bright_waveform = np.array(bright_waveform_full, dtype=np.float32)
#     dark_waveform = np.array(dark_waveform_full, dtype=np.float32)
#     max_len = min(len(bright_waveform), len(dark_waveform))
#     bright_waveform = bright_waveform[:max_len]
#     dark_waveform = dark_waveform[:max_len]
#     time_axis_wave = np.arange(max_len) / fs

#     # CSV保存
#     waveform_csv_dir = os.path.join(SCRIPT_DIR, "従来法_results")
#     os.makedirs(waveform_csv_dir, exist_ok=True)
#     waveform_csv_path = os.path.join(
#         waveform_csv_dir,
#         f"zone_waveforms_{mode_tag}_kappa{kappa}.csv"
#     )
#     waveform_df = pd.DataFrame({
#         'Time (s)': time_axis_wave,
#         'Bright Zone Pressure': bright_waveform,
#         'Dark Zone Pressure': dark_waveform,
#     })
#     waveform_df.to_csv(waveform_csv_path, index=False)
#     print(f"ゾーン波形CSVを保存: {waveform_csv_path}")

#     # 波形グラフ
#     waveform_plot_dir = os.path.join(SCRIPT_DIR, "conventional_waveform_plots")
#     os.makedirs(waveform_plot_dir, exist_ok=True)
#     fig_wave, ax_wave = plt.subplots(figsize=(9, 4.5))
#     ax_wave.plot(time_axis_wave, bright_waveform, color='tab:red', linewidth=0.8, label='Bright Zone')
#     ax_wave.plot(time_axis_wave, dark_waveform, color='tab:blue', linewidth=0.8, label='Dark Zone')
#     if is_non_stationary:
#         ax_wave.axvline(x=change_time_s, color='red', linestyle='--', linewidth=1.2, label='プラント変化')

#     ax_wave.set_xlabel('時間 [s]')
#     ax_wave.set_ylabel('音圧 [Pa]')
#     ax_wave.set_title('従来法: ブライト/ダークゾーン波形 (100秒)')
#     ax_wave.set_xlim(0, sim_time_s)
#     ax_wave.set_ylim(-6.0, 6.0)
#     ax_wave.legend(loc='upper right', fontsize=9)
#     fig_wave.tight_layout()

#     waveform_plot_path = os.path.join(
#         waveform_plot_dir,
#         f"bright_dark_waveforms_{mode_tag}_kappa{kappa}.png"
#     )
#     fig_wave.savefig(waveform_plot_path, dpi=300, bbox_inches='tight')
#     plt.close(fig_wave)
#     print(f"ゾーン波形グラフを保存: {waveform_plot_path}")
# else:
#     print("ゾーン波形を保存するためのデータが不足しています。")

plt.show()