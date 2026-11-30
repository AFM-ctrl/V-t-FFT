import numpy as np
from scipy import fft
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# ファイルパス
# =========================
in_file = (

)

out_shift_file =
out_fft_file =

# =========================
# CSV読み込み
# =========================
df_raw = pd.read_csv(in_file, encoding='utf-8')

print("=== CSV先頭確認 ===")
print(df_raw.head(10))


# =========================
# 前処理
# =========================
# 1行目と2行目を削除
df = df_raw.drop([0, 1]).reset_index(drop=True)

# 1列目〜5列目を使用（1列目: 時間, 2〜5列目: 信号）
df = df.iloc[:, 0:5]

# 数値化
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 数値でない行を削除
df = df.dropna().reset_index(drop=True)

time_col = df.columns[0]

# 先に時間が昇順になるように並べ替え
df = df.sort_values(by=time_col).reset_index(drop=True)

# その後で時間を0始まりにする
df[time_col] = df[time_col] - df[time_col].iloc[0]

# マイナス時間を除外（念のため）
df = df[df[time_col] >= 0].reset_index(drop=True)

# 補正後CSV保存
df.to_csv(out_shift_file, index=False)


# =========================
# データ確認・等間隔チェック
# =========================
print("=== 前処理後データ ===")
print(df.head())
print(df.dtypes)

time = df.iloc[:, 0].to_numpy(dtype=float)

if len(time) < 2:
    raise ValueError("データ点が少なすぎます。CSVの読み込み範囲を確認してください。")

diffs = np.diff(time)
dt = float(np.mean(diffs))

print("dt =", dt)
print("time min =", np.min(time))
print("time max =", np.max(time))

if dt <= 0:
    raise ValueError("時間刻み dt が0以下です。時間列が正しく読み込めていません。")

if not np.allclose(diffs, dt, rtol=1e-3):
    print("警告: 時間間隔が等間隔ではありません。欠損行の削除などによりFFT結果が不正確になる可能性があります。")


# =========================
# FFT関数（片側振幅スペクトル）
# =========================
def calc_fft(signal, dt):
    signal = np.asarray(signal, dtype=float)
    n = len(signal)

    spectrum = fft.fft(signal)
    freq = fft.fftfreq(n, d=dt)

    # 振幅スペクトル（片側表示用に2倍、0Hz成分のみそのまま）
    amp = (np.abs(spectrum) / n) * 2
    amp[0] = amp[0] / 2

    # ※パワースペクトルが必要な場合は上の2行の代わりに以下を使用してください
    # amp = (np.abs(spectrum) / n) ** 2

    phase = np.angle(spectrum, deg=True)

    return freq, amp, phase


# =========================
# FFT実行
# =========================
df_fft = pd.DataFrame()
freq_saved = False
signal_columns = df.columns[1:5]

for col in signal_columns:
    signal = df[col].to_numpy(dtype=float)
    freq, amp, phase = calc_fft(signal, dt)

    if not freq_saved:
        df_fft['freq[Hz]'] = freq
        freq_saved = True

    df_fft[f'{col}_amp'] = amp
    df_fft[f'{col}_phase[deg]'] = phase

# 正の周波数のみ抽出
df_fft = df_fft[df_fft['freq[Hz]'] >= 0].reset_index(drop=True)

# FFT結果保存
df_fft.to_csv(out_fft_file, index=False)

print("=== FFT確認 ===")
print(df_fft.head())
print("freq min =", df_fft['freq[Hz]'].min())
print("freq max =", df_fft['freq[Hz]'].max())

for col in signal_columns:
    print(f"{col} amp max =", df_fft[f'{col}_amp'].max())


# =========================
# グラフ設定
# =========================
plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

fig = plt.figure(figsize=(10, 5))

ax1 = fig.add_subplot(121)
ax2 = fig.add_subplot(222)
ax3 = fig.add_subplot(224)

for ax in [ax1, ax2, ax3]:
    ax.yaxis.set_ticks_position('both')
    ax.xaxis.set_ticks_position('both')

ax1.set_xlabel('Time [s]')
ax1.set_ylabel('Amplitude')

ax2.set_xlabel('Frequency [Hz]')
ax2.set_ylabel('Phase [deg]')

ax3.set_xlabel('Frequency [Hz]')
ax3.set_ylabel('Amplitude')

ax2.set_yticks(np.arange(-180, 181, 90))
ax2.set_ylim(-180, 180)


# =========================
# プロット
# =========================
freq_plot = df_fft['freq[Hz]']

for col in signal_columns:
    signal = df[col].to_numpy(dtype=float)

    amp_plot = df_fft[f'{col}_amp']
    phase_plot = df_fft[f'{col}_phase[deg]']

    # 時間波形
    ax1.plot(time, signal, label=str(col), lw=1)

    # log軸用マスク
    mask_freq = freq_plot > 0
    mask_amp = (freq_plot > 0) & (amp_plot > 0)

    # 位相
    if mask_freq.sum() > 0:
        ax2.plot(freq_plot[mask_freq], phase_plot[mask_freq],
                 label=f'{col} phase', lw=1)

    # 振幅
    if mask_amp.sum() > 0:
        ax3.plot(freq_plot[mask_amp], amp_plot[mask_amp],
                 label=f'{col} amp', lw=1)

# log軸設定
ax2.set_xscale('log')
ax3.set_xscale('log')
ax3.set_yscale('log')

ax1.legend()
ax3.legend()

fig.tight_layout()
plt.show()
plt.close()
