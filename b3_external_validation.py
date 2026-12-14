import os
import warnings
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
FS = 31.25
PAIRS = {"REST": "Relaxed", "POSTURAL": "StretchHold", "KINETIC": "PointFinger"}
MARKERS = {"M1 rest tremor share": ("REST", "trem_share"), "M2 rest log tremor power": ("REST", "log_trempow"),
           "M3 postural tremor share": ("POSTURAL", "trem_share"), "M4 kinetic 4-12 Hz share": ("KINETIC", "kin_share")}
N_BOOT, N_PERM = 2000, 5000
warnings.filterwarnings("ignore")

def pads_markers():
    path = f"{OUT}/b3_pads_markers.csv"
    if os.path.exists(path):
        return pd.read_csv(path, index_col="id")
    from step1_load import load_recording
    from b2_biostamp_tasks import features
    lab = pd.read_csv(os.path.join(HERE, "data", "labels.csv"), index_col="id")
    rows = []
    for s in lab.index[lab["group"].isin(["PD", "HC"])]:
        r = {"id": s}
        for task, ptask in PAIRS.items():
            for side, wrist in (("lh", "Left"), ("rh", "Right")):
                acc = load_recording(s, ptask, wrist)[:, 0:3]
                f = features(resample_poly(acc, 5, 16, axis=0), FS)
                for k in ("trem_share", "kin_share", "log_trempow"):
                    r[f"{task}_{side}_{k}"] = f[k] if f else np.nan
        rows.append(r)
    df = pd.DataFrame(rows).set_index("id")
    df.to_csv(path)
    return df

def add_hi(df):
    for name, (task, feat) in MARKERS.items():
        cols = [c for c in (f"{task}_lh_{feat}", f"{task}_rh_{feat}") if c in df]
        df[name] = df[cols].max(axis=1) if cols else np.nan
    return df

def auc_ci(y, s, rng):
    b = []
    while len(b) < N_BOOT:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            b.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), np.percentile(b, 2.5), np.percentile(b, 97.5)

def perm_p_within_sex(y, s, male, rng):
    obs = roc_auc_score(y, s); null = []
    for _ in range(N_PERM):
        yp = y.copy()
        for g in (0, 1):
            k = np.flatnonzero(male == g); yp[k] = rng.permutation(yp[k])
        null.append(roc_auc_score(yp, s))
    return (1 + np.sum(np.array(null) >= obs)) / (1 + N_PERM)

def main():
    rng = np.random.default_rng(0)
    lab = pd.read_csv(os.path.join(HERE, "data", "labels.csv"), index_col="id")
    P = add_hi(pads_markers().join(lab[["group", "male"]]))
    P["y"] = (P["group"] == "PD").astype(int)

    clin = pd.read_csv(os.path.join(HERE, "data", "Clinic_DataPDBioStampRCStudy.csv"), dtype={"ID": str})
    clin["ID"] = clin["ID"].str.zfill(3)
    B = pd.read_csv(f"{OUT}/biostamp_tasks.csv", dtype={"ID": str})
    B["ID"] = B["ID"].astype(str).str.replace("ID", "").str.zfill(3)
    B = add_hi(B.merge(clin, on="ID", how="inner")).copy()
    B["y"] = (B["Status"] == "PD").astype(int); B["male"] = (B["Sex"] == "Male").astype(int)
    print(f"PADS: {P.y.sum()} PD / {(1 - P.y).sum()} HC     BioStamp: {B.y.sum()} PD / {(1 - B.y).sum()} controls")

    names = list(MARKERS)
    def z(df):
        x = df[names].copy()
        return ((x - x.mean()) / x.std()).fillna(0).values
    lr = LogisticRegression(max_iter=1000).fit(z(P), P["y"])
    P["combined score (trained in PADS)"] = lr.decision_function(z(P))
    B["combined score (trained in PADS)"] = lr.decision_function(z(B))
    names_all = names + ["combined score (trained in PADS)"]

    rows = []
    for name in names_all:
        okP = P[name].notna(); okB = B[name].notna()
        aP = roc_auc_score(P.y[okP], P[name][okP])
        sign = 1 if aP >= 0.5 else -1
        sP = sign * P[name][okP].values; sB = sign * B[name][okB].values
        yP = P.y[okP].values; yB = B.y[okB].values
        fpr, tpr, thr = roc_curve(yP, sP); cut = thr[np.argmax(tpr - fpr)]
        auP = auc_ci(yP, sP, rng); auB = auc_ci(yB, sB, rng)
        sens = (sB[yB == 1] >= cut).mean(); spec = (sB[yB == 0] < cut).mean()
        p = perm_p_within_sex(yB, sB, B.male[okB].values, rng)
        w = (B.male[okB].values == 0)
        aW = roc_auc_score(yB[w], sB[w]) if 0 < yB[w].sum() < w.sum() else np.nan
        row = dict(marker=name, direction="higher in PD" if sign > 0 else "lower in PD",
                   pads_auc=auP[0], pads_ci_low=auP[1], pads_ci_high=auP[2],
                   ext_n_pd=int(yB.sum()), ext_n_ctrl=int((1 - yB).sum()),
                   ext_auc=auB[0], ext_ci_low=auB[1], ext_ci_high=auB[2],
                   ext_sens_at_pads_cutoff=sens, ext_spec_at_pads_cutoff=spec,
                   ext_perm_p_within_sex=p, ext_auc_women_only=aW)
        rows.append(row)
        print(f"{name:34s} PADS {auP[0]:.2f} [{auP[1]:.2f}-{auP[2]:.2f}]  ->  BioStamp {auB[0]:.2f} "
              f"[{auB[1]:.2f}-{auB[2]:.2f}] (n={len(yB)}), sens/spec at PADS cut-off {sens:.2f}/{spec:.2f}, "
              f"perm p (within sex) {p:.4f}, women only {aW:.2f}", flush=True)
    res = pd.DataFrame(rows)

    pdB = B[B.y == 1].copy()
    def score(r):
        off = [r.get("updrs_3_17a_off"), r.get("updrs_3_17b_off")]
        base = [r.get("updrs_3_17a"), r.get("updrs_3_17b")]
        v = [x for x in off if pd.notna(x)] or [x for x in base if pd.notna(x)]
        return max(v) if v else np.nan
    pdB["updrs_rest_ul"] = pdB.apply(score, axis=1)
    ok = pdB[["M1 rest tremor share", "updrs_rest_ul"]].dropna()
    rho, prho = spearmanr(ok.iloc[:, 0], ok.iloc[:, 1]) if len(ok) > 4 else (np.nan, np.nan)
    print(f"\nPD only: Spearman rho between rest tremor share and UPDRS 3.17 upper-limb score = {rho:.2f} "
          f"(p = {prho:.3f}, n = {len(ok)})")
    res = pd.concat([res, pd.DataFrame([dict(marker="M1 vs UPDRS 3.17 (PD, Spearman rho)", ext_auc=rho,
                                             ext_perm_p_within_sex=prho, ext_n_pd=len(ok))])])
    res.to_csv(f"{OUT}/b3_external.csv", index=False)
    print(f"\nSaved results/b3_external.csv")

if __name__ == "__main__":
    main()
