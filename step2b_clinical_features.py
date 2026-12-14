import numpy as np
import pandas as pd
from scipy.signal import welch, coherence, butter, filtfilt
from step1_load import load_subject

FS = 100
OUT_FILE = "data/clinical_features.csv"
B_HP, A_HP = butter(4, 4, btype="high", fs=FS)

def spec(x):
    x = x - x.mean(axis=0)
    f, P = welch(x, fs=FS, nperseg=256, axis=0)
    return f, P.sum(axis=1)

def band(f, P, lo, hi):
    return P[(f >= lo) & (f < hi)].sum()

def peak(f, P, lo=3, hi=12):
    m = (f >= lo) & (f <= hi)
    return f[m][P[m].argmax()]

def entropy(f, P):
    m = (f >= 0.5) & (f <= 20)
    p = P[m] / P[m].sum()
    return -(p * np.log(p + 1e-12)).sum() / np.log(m.sum())

def log_jerk(sig):
    v = np.linalg.norm(sig[:, 3:6], axis=1)
    j = np.diff(v, 2) * FS * FS
    T = len(v) / FS
    return np.log((j ** 2).sum() / FS * T ** 3 / (v.max() ** 2 + 1e-9) + 1e-9)

def wrist(d, w):
    g = lambda t: d[t][w][:, 3:6]
    q = {}
    fR, PR = spec(g("Relaxed")); fT, PT = spec(g("RelaxedTask"))
    q["rest_trem"] = np.log10(band(fR, PR, 3.5, 7.5) + 1e-12)
    q["stress_trem"] = np.log10(band(fT, PT, 3.5, 7.5) + 1e-12)
    q["stress_resp"] = q["stress_trem"] - q["rest_trem"]
    fS, PS = spec(g("StretchHold")); fW, PW = spec(g("HoldWeight"))
    q["post_trem"] = np.log10(band(fS, PS, 3.5, 9) + 1e-12)
    q["weight_trem"] = np.log10(band(fW, PW, 3.5, 9) + 1e-12)
    q["weight_trem_change"] = q["weight_trem"] - q["post_trem"]
    q["weight_shift_hz"] = peak(fW, PW) - peak(fS, PS)
    q["rest_vs_post"] = q["rest_trem"] - q["post_trem"]
    x = g("Relaxed"); h = len(x) // 2
    f1, P1 = spec(x[:h]); f2, P2 = spec(x[h:])
    q["rest_freq_stability"] = abs(peak(f1, P1) - peak(f2, P2))
    q["rest_entropy"] = entropy(fR, PR); q["post_entropy"] = entropy(fS, PS)
    hold = np.vstack([g("StretchHold"), g("LiftHold")[300:]])
    h = len(hold) // 2
    fa, Pa = spec(hold[:h]); fb, Pb = spec(hold[h:])
    q["reemergence"] = np.log10((band(fb, Pb, 3.5, 7.5) + 1e-12) / (band(fa, Pa, 3.5, 7.5) + 1e-12))
    kin, smooth = [], []
    for t in ("PointFinger", "TouchNose", "DrinkGlas", "TouchIndex"):
        z = d[t][w]
        hp = filtfilt(B_HP, A_HP, z[:, 3:6], axis=0)
        total = np.sqrt(((z[:, 3:6] - z[:, 3:6].mean(0)) ** 2).mean())
        kin.append(np.log10(np.sqrt((hp ** 2).mean()) / (total + 1e-9) + 1e-9))
        smooth.append(log_jerk(z))
    q["kinetic_trem"] = np.mean(kin); q["smoothness"] = np.mean(smooth)
    return q

def subject_row(s):
    d = load_subject(s)
    L, R = wrist(d, "Left"), wrist(d, "Right")
    score = lambda q: q["rest_trem"] + q["stress_trem"] + q["post_trem"]
    aff, una = (L, R) if score(L) >= score(R) else (R, L)
    row = {"id": s, "affected_is_left": int(score(L) >= score(R))}
    for k in L:
        row[f"{k}_aff"] = aff[k]; row[f"{k}_unaff"] = una[k]; row[f"{k}_diff"] = aff[k] - una[k]
    for t in ("Relaxed", "RelaxedTask", "StretchHold", "HoldWeight"):
        a = np.linalg.norm(d[t]["Left"][:, 3:6], axis=1); b = np.linalg.norm(d[t]["Right"][:, 3:6], axis=1)
        f, C = coherence(a - a.mean(), b - b.mean(), fs=FS, nperseg=256)
        row[f"{t}_coh_trem"] = C[(f >= 3.5) & (f < 7.5)].mean()
    return row

if __name__ == "__main__":
    rows = []
    for s in range(1, 470):
        if s % 50 == 0:
            print(f"  ...subject {s}", flush=True)
        rows.append(subject_row(s))
    df = pd.DataFrame(rows).set_index("id").replace([np.inf, -np.inf], np.nan).fillna(0)
    df.to_csv(OUT_FILE)
    print(f"Saved {OUT_FILE}: {df.shape[0]} subjects x {df.shape[1]} columns")
