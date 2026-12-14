import os
import re
import io
import sys
import zipfile
import numpy as np
import pandas as pd
from scipy.signal import welch, detrend

FS_NOMINAL = 31.25
TASKS = {"REST": "Smartphone - Rest Tremor Test", "POSTURAL": "Smartphone - Postural Tremor Test",
         "POST_HAND": "UPDRS 3.15 - Postural Tremor of Hands", "KINETIC": "UPDRS 3.16 - Kinetic Tremor of Hands",
         "REST_UPDRS": "UPDRS 3.17 - Rest Tremor Amplitude"}
AREA = {"RUE": "RIGHT", "LUE": "LEFT"}
ARM = re.compile(r"(lh|rh)_ID(\d+)Accel\.csv$", re.IGNORECASE)
ANN = re.compile(r"AnnotID(\d+)\.csv$", re.IGNORECASE)

class Source:
    def __init__(self, path):
        if os.path.isdir(path):
            self.files = {os.path.basename(p): p for p in
                          (os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs)}
            self.zf = None
        else:
            self.zf = zipfile.ZipFile(path)
            self.files = {os.path.basename(m.filename): m for m in self.zf.infolist() if not m.is_dir()}

    def open(self, name):
        x = self.files[name]
        return self.zf.open(x) if self.zf else open(x, "rb")

def parse_annotations(fh):
    a = pd.read_csv(fh)
    a.columns = ["event", "start", "stop", "value"][:len(a.columns)]
    a["event"] = a["event"].astype(str).str.strip()
    a["value"] = a["value"].fillna("").astype(str).str.strip().str.upper()
    attrs = a[a["start"] == a["stop"]]
    out = []
    for _, r in a[a["start"] < a["stop"]].iterrows():
        key = next((k for k, v in TASKS.items() if r["event"].startswith(v)), None)
        if key is None:
            continue
        at = attrs[attrs["start"] == r["stop"]]
        hand = med = None
        for _, x in at.iterrows():
            ev = x["event"].lower(); val = x["value"]
            if ev.startswith(("hand", "side", "arm")) and val in ("RIGHT", "LEFT"):
                hand = val
            if ev.startswith("area") and val in AREA:
                hand = AREA[val]
            if ev.startswith("medication") and val in ("ON", "OFF"):
                med = val
        if key == "REST_UPDRS" and hand is None:
            continue
        out.append(dict(task=key, start=r["start"], stop=r["stop"], hand=hand, med=med))
    s = pd.DataFrame(out)
    if s.empty:
        return s

    s["off_first"] = (s["med"].fillna("") != "OFF").astype(int)
    return s.sort_values(["off_first", "start"]).groupby(["task", s["hand"].fillna("BOTH")]).head(1)

def features(x, fs):
    if len(x) < int(2 * fs):
        return None
    f, p = welch(detrend(x, axis=0), fs=fs, nperseg=min(len(x), int(4 * fs)), axis=0)
    p = p.sum(axis=1); df = f[1] - f[0]
    band = (f >= 0.5) & (f <= min(12.0, fs / 2 - 0.5)); trem = (f >= 3.5) & (f <= 7.5); kin = (f >= 4.0) & band
    tot = p[band].sum()
    if tot <= 0:
        return None
    return dict(trem_share=p[trem].sum() / tot, kin_share=p[kin].sum() / tot,
                log_trempow=np.log(p[trem].sum() * df + 1e-12), peak_freq=f[band][np.argmax(p[band])],
                n_samples=len(x))

def arm_segments(fh, segs):
    keep = {i: [] for i in segs.index}
    lo, hi = segs["start"].min(), segs["stop"].max()
    for ch in pd.read_csv(fh, chunksize=1_000_000):
        t = ch.iloc[:, 0].values
        if t[-1] < lo:
            continue
        for i, r in segs.iterrows():
            m = (t >= r["start"]) & (t <= r["stop"])
            if m.any():
                keep[i].append(ch.iloc[np.flatnonzero(m), 1:4].values)
        if t[0] > hi:
            break
    return {i: (np.vstack(v) if v else np.empty((0, 3))) for i, v in keep.items()}

def main():
    src = Source(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else "biostamp_tasks.csv"
    ids = sorted({ANN.search(n).group(1) for n in src.files if ANN.search(n)})
    print(f"Found annotations for {len(ids)} people.")
    rows = []
    for k, sid in enumerate(ids):
        segs = parse_annotations(src.open(f"AnnotID{sid}.csv"))
        row = {"ID": sid, "tasks_found": ",".join(sorted(segs["task"].unique())) if len(segs) else ""}
        for side in ("lh", "rh"):
            name = f"{side}_ID{sid}Accel.csv"
            if name not in src.files or segs.empty:
                continue
            arm = "LEFT" if side == "lh" else "RIGHT"
            use = segs[segs["hand"].isna() | (segs["hand"] == arm)]
            data = arm_segments(src.open(name), use)
            for i, r in use.iterrows():
                f = features(data[i], FS_NOMINAL)
                if f is None:
                    continue
                for key, v in f.items():
                    row[f"{r['task']}_{side}_{key}"] = v
                row[f"{r['task']}_med"] = r["med"]
        rows.append(row)
        print(f"[{k + 1}/{len(ids)}] ID{sid}: {row['tasks_found']}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows)
    for t in TASKS:
        for f in ("trem_share", "kin_share", "log_trempow"):
            l, r = f"{t}_lh_{f}", f"{t}_rh_{f}"
            if l in df and r in df:
                df[f"{t}_{f}_hi"] = df[[l, r]].max(axis=1)
                df[f"{t}_{f}_lo"] = df[[l, r]].min(axis=1)
                df[f"{t}_{f}_asym"] = (df[l] - df[r]).abs()
            elif l in df or r in df:
                df[f"{t}_{f}_hi"] = df[[c for c in (l, r) if c in df]].max(axis=1)
    df.to_csv(out, index=False)
    print(f"\nDone. Send {out} ({len(df)} people).")

if __name__ == "__main__":
    main()
