import numpy as np
import pandas as pd
from scipy.signal import welch

from step1_load import load_subject, TASKS, FS

OUT_FILE = "data/features.csv"

BANDS = [(0.5, 3), (3, 7), (7, 12)]
TREMOR_BAND = (3.5, 7.5)
PEAK_RANGE = (3, 12)
MAX_LAG = 30

def spectrum(x):
    x = x - x.mean(axis=0)
    freqs, power = welch(x, fs=FS, nperseg=256, axis=0)
    return freqs, power.sum(axis=1)

def band_power(freqs, power, lo, hi):
    mask = (freqs >= lo) & (freqs < hi)
    return power[mask].sum()

def wrist_features(sig):
    f = {}
    for name, cols in [("acc", slice(0, 3)), ("gyr", slice(3, 6))]:
        x = sig[:, cols]

        centred = x - x.mean(axis=0)
        rms = np.sqrt((centred ** 2).mean())
        f[f"{name}_rms"] = np.log10(rms + 1e-6)

        freqs, power = spectrum(x)
        total = band_power(freqs, power, 0.5, 20) + 1e-12

        for lo, hi in BANDS:
            f[f"{name}_b{lo}_{hi}"] = band_power(freqs, power, lo, hi) / total

        m = (freqs >= PEAK_RANGE[0]) & (freqs <= PEAK_RANGE[1])
        f[f"{name}_pk"] = freqs[m][power[m].argmax()]
        f[f"{name}_pkfrac"] = power[m].max() / total

        f[f"{name}_trempow"] = np.log10(band_power(freqs, power, *TREMOR_BAND) + 1e-12)

    speed = np.linalg.norm(sig[:, 3:6], axis=1)
    half = len(speed) // 2
    f["gyr_max"] = np.log10(speed.max() + 1e-6)

    f["decr"] = np.log10((speed[half:].mean() + 1e-6) / (speed[:half].mean() + 1e-6))

    return f, speed

def sync_features(speed_left, speed_right):
    a = speed_left - speed_left.mean()
    b = speed_right - speed_right.mean()
    corr = []
    for lag in range(-MAX_LAG, MAX_LAG + 1):
        if lag >= 0:
            c = np.corrcoef(a[:len(a) - lag], b[lag:])[0, 1]
        else:
            c = np.corrcoef(a[-lag:], b[:len(b) + lag])[0, 1]
        corr.append(c)
    corr = np.array(corr)
    return {
        "sync_c0": corr[MAX_LAG],
        "sync_max": corr.max(),
        "sync_lag": abs(corr.argmax() - MAX_LAG) / FS,
    }

def subject_features(subject):
    data = load_subject(subject)
    row = {"id": subject}
    for task in TASKS:
        fL, speedL = wrist_features(data[task]["Left"])
        fR, speedR = wrist_features(data[task]["Right"])

        for key in fL:
            row[f"{task}_{key}_hi"] = max(fL[key], fR[key])
            row[f"{task}_{key}_lo"] = min(fL[key], fR[key])
            row[f"{task}_{key}_asym"] = abs(fL[key] - fR[key])

        for key, val in sync_features(speedL, speedR).items():
            row[f"{task}_{key}"] = val
    return row

if __name__ == "__main__":
    rows = []
    for s in range(1, 470):
        if s % 25 == 0:
            print(f"  ...subject {s}")
        rows.append(subject_features(s))

    df = pd.DataFrame(rows).set_index("id")
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    df.to_csv(OUT_FILE)
    print(f"\nSaved {OUT_FILE}: {df.shape[0]} subjects x {df.shape[1]} features")
    print("\nExample, subject 001 (healthy) vs 060 (tremor), Relaxed task:")
    cols = ["Relaxed_gyr_trempow_hi", "Relaxed_gyr_pkfrac_hi", "Relaxed_gyr_trempow_asym", "CrossArms_sync_c0"]
    print(df.loc[[1, 60], cols].round(3))
