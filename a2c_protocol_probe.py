import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from step1_load import DATA_DIR, load_recording

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
lab = pd.read_csv(os.path.join(HERE, "data", "labels.csv"), index_col="id")
raw = lambda s, task, w: np.loadtxt(os.path.join(DATA_DIR, f"{s:03d}_{task}_{w}Wrist.txt"), delimiter=",")

def quant_step(x):
    d = np.abs(np.diff(np.unique(np.round(x, 9))))
    d = d[d > 0]
    return np.percentile(d, 5) if len(d) else np.nan

rows = []
for s in lab.index:
    for w in ("Left", "Right"):
        a = raw(s, "Relaxed", w); acc, gyr = a[:, 1:4], a[:, 4:7]
        rows.append(dict(id=s, wrist=w, watch=lab.loc[s, "watch"], group=lab.loc[s, "group"],
                         acc_q=np.median([quant_step(acc[:, i]) for i in range(3)]),
                         gyr_q=np.median([quant_step(gyr[:, i]) for i in range(3)]),
                         acc_noise=np.median(np.abs(np.diff(acc, axis=0))),
                         gyr_noise=np.median(np.abs(np.diff(gyr, axis=0))),
                         gravity=np.linalg.norm(acc, axis=1).mean()))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/device_probe.csv", index=False)
hc = df[df.group == "HC"]; y = (hc.watch == "Series 3").astype(int)
print("Sensor properties (healthy controls, Relaxed): single-measure AUC Series 3 vs 4")
for c in ["acc_q", "gyr_q", "acc_noise", "gyr_noise", "gravity"]:
    a = roc_auc_score(y, hc[c]); print(f"  {c:10s} {max(a, 1 - a):.3f}  medians: " +
                                       ", ".join(f"{k} {v:.3g}" for k, v in hc.groupby('watch')[c].median().items()))

rows = []
for s in lab.index:
    for task in ("LiftHold", "CrossArms", "StretchHold"):
        for w in ("Left", "Right"):
            a = raw(s, task, w); t = a[:, 0]; sp = np.linalg.norm(a[:, 4:7], axis=1)
            sm = np.convolve(sp, np.ones(25) / 25, mode="same"); act = sm > 0.5
            rows.append(dict(id=s, task=task, wrist=w, watch=lab.loc[s, "watch"], group=lab.loc[s, "group"],
                             t_peak=t[sm.argmax()], peak=sm.max(), active_s=act.mean() * t[-1]))
mv = pd.DataFrame(rows); mv.to_csv(f"{OUT}/probe_lifthold.csv", index=False)
print("\nMovement per recording (median), PD + controls:")
print(mv[mv.group.isin(["HC", "PD"])].groupby(["task", "group", "watch"])[["t_peak", "peak", "active_s"]].median().round(2).to_string())

out = {}
for task in ("LiftHold", "CrossArms"):
    for watch in ("Series 3", "Series 4"):
        ids = lab.index[(lab["watch"] == watch) & lab["group"].isin(["HC", "PD"])]
        c = np.array([np.linalg.norm(load_recording(s, task, w)[:, 3:6], axis=1) for s in ids for w in ("Left", "Right")])
        out[f"{task}|{watch}"] = np.percentile(c, [25, 50, 75], axis=0)
        out[f"{task}|{watch}|n"] = np.array([len(ids)])
np.savez(f"{OUT}/timecourse.npz", **out)
print("\nSaved device_probe.csv, probe_lifthold.csv, timecourse.npz")
