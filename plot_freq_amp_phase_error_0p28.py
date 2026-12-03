import os
import numpy as np
import matplotlib.pyplot as plt
import pyroomacoustics as pra
from scipy.fft import fft
from scipy.signal import butter, lfilter
import japanize_matplotlib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def butter_bandpass_filter(data, lowcut, highcut, fs, order=6):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, data)


def get_per_mic_rir(s_all_mics, n_speakers, M_zone, max_len):
    s_per_mic = np.zeros((M_zone, n_speakers, max_len))
    for m_idx in range(M_zone):
        for s_idx in range(n_speakers):
            rir = s_all_mics[m_idx][s_idx]
            len_to_copy = min(len(rir), max_len)
            s_per_mic[m_idx, s_idx, :len_to_copy] = rir[:len_to_copy]
    return s_per_mic


def main():
    # --- 基本設定 (B4提案法 と同等) ---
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

    # マイク配列設定 (B4提案法 と同一)
    M_B = 8
    M_D = 8
    mic_interval = 0.04
    mic_separation = 0.8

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

    # プラント変化量: 0.28 m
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

    # RIR計算 (Position1 と Position2 を同じルームで取得)
    L = 128
    L_fft = 2 * L

    print('RIR計算を開始します...')
    room = pra.ShoeBox(room_dim, fs=fs, max_order=0, sigma2_awgn=0)
    for pos in speaker_positions:
        room.add_source(pos)
    room.add_microphone_array(mic_locations)
    room.compute_rir()
    print('RIR計算完了')

    rir_A1 = room.rir[:M_B]
    rir_B1 = room.rir[M_B : M_B + M_D]
    rir_A2 = room.rir[M_B + M_D : M_B + M_D + M_B]
    rir_B2 = room.rir[M_B + M_D + M_B:]

    # per-mic RIR を整形
    max_rir_len = 0
    for rir_list_pos in room.rir:
        for rir_list in rir_list_pos:
            if len(rir_list) > max_rir_len:
                max_rir_len = len(rir_list)
    max_len_L = min(max_rir_len, L)

    S_A1 = get_per_mic_rir(rir_A1, n_speakers, M_B, max_len_L)
    S_A2 = get_per_mic_rir(rir_A2, n_speakers, M_B, max_len_L)

    # 周波数伝達関数 (FFT)
    H_A1 = fft(S_A1, n=L_fft, axis=2)
    H_A2 = fft(S_A2, n=L_fft, axis=2)

    freqs_full = np.fft.fftfreq(L_fft, 1/fs)
    pos_band_indices = np.where((freqs_full >= 100) & (freqs_full <= 1000))[0]

    eps = 1e-12
    amp_err_db = []
    phase_err_deg = []
    freqs_plot = []

    for k in pos_band_indices:
        # H shape: (M_B, n_speakers, L_fft)
        H1_k = H_A1[:, :, k]
        H2_k = H_A2[:, :, k]

        # 振幅比 (dB)
        ratio = (np.abs(H2_k) + eps) / (np.abs(H1_k) + eps)
        ratio_db = 20.0 * np.log10(ratio)
        # 誤差大きさとして絶対値の平均をとる
        amp_err_db.append(np.mean(np.abs(ratio_db)))

        # 位相差 (degrees)
        phase_diff = np.angle(H2_k * np.conj(H1_k))  # -pi..pi
        phase_diff_deg = np.degrees(phase_diff)
        phase_err_deg.append(np.mean(np.abs(phase_diff_deg)))

        freqs_plot.append(freqs_full[k])

    freqs_plot = np.array(freqs_plot)
    amp_err_db = np.array(amp_err_db)
    phase_err_deg = np.array(phase_err_deg)

    # プロット (振幅誤差[dB] と 位相誤差[deg] を重ねて表示)
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    for spine in ax1.spines.values():
        spine.set_color('black')
        spine.set_linewidth(1.2)

    ax1.plot(freqs_plot, amp_err_db, color='blue', linewidth=2)
    ax1.set_xlabel('周波数 (Hz)')
    ax1.set_ylabel('振幅誤差 (dB)', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.set_xlim(100, 1000)

    ax2 = ax1.twinx()
    for spine in ax2.spines.values():
        spine.set_color('black')
        spine.set_linewidth(1.2)

    ax2.plot(freqs_plot, phase_err_deg, color='red', linewidth=2)
    ax2.set_ylabel('位相誤差 [deg]', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.set_xlim(100, 1000)

    # 凡例は表示しない
    if ax1.get_legend() is not None:
        ax1.get_legend().remove()
    if ax2.get_legend() is not None:
        ax2.get_legend().remove()

    plt.title('プラント変化 (0.28 m) による周波数ごとの振幅・位相誤差')
    plt.tight_layout()

    out_png = os.path.join(SCRIPT_DIR, 'freq_amp_phase_error_0p28.png')
    plt.savefig(out_png, dpi=200)
    print(f'プロットを保存しました: {out_png}')
    plt.show()


if __name__ == '__main__':
    main()
