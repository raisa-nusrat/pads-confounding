import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import features, labels, make_model, oof, Design, d_full, ci, OUT, TASKS

N_REP, N_BOOT = 5, 2000
rng0 = np.random.default_rng(0)

def auc_ci(y, p, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed); b = []
    while len(b) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            b.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), *ci(b)

def cv_scores(ids, y, X=None, reps=N_REP):
    X = features.loc[ids].values if X is None else X
    out = []
    for s in range(reps):
        folds = list(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y))
        out.append(oof(X, y, folds, s)[0])
    return np.mean(out, axis=0)

rows = []

print("=== A. What else does the signal encode? (within one diagnosis group) ===")
for g in ["HC", "PD", "DD"]:
    sub = labels[labels["group"] == g]
    targets = {"watch model (Series 3)": (sub["watch"] == "Series 3").astype(int),
               "sex (male)": sub["male"],
               "age above group median": (sub["age"] > sub["age"].median()).astype(int)}
    for t, y in targets.items():
        y = y.values
        if min(y.sum(), len(y) - y.sum()) < 10:
            continue
        auc, lo, hi = auc_ci(y, cv_scores(sub.index.values, y))
        print(f"  {g}: {t:24s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]  (n={len(y)}, minority={min(y.sum(), len(y)-y.sum())})", flush=True)
        rows.append(dict(analysis="A. decodability", group=g, target=t, auc=auc, ci_low=lo, ci_high=hi, n=len(y)))
pd.DataFrame(rows).to_csv(f"{OUT}/a2_decodability.csv", index=False)

print("\n=== B. Device shortcut in PD vs DD ===")
rowsB = []
lab = labels[labels["group"].isin(["PD", "DD"])]
p_pd = lab.groupby("group")["series3"].mean()
watch_only = 0.5 + (p_pd["PD"] - p_pd["DD"]) / 2
print(f"  Series 3 share: PD {p_pd['PD']:.2f}, DD {p_pd['DD']:.2f} -> AUC of the watch model alone = {watch_only:.3f}")
rowsB.append(dict(test="watch model alone (analytic)", auc=watch_only, ci_low=np.nan, ci_high=np.nan, n=len(lab)))
d = d_full("PD", "DD")
score = pd.Series(cv_scores(d.ids, d.y), index=d.ids)
y = pd.Series(d.y, index=d.ids)
s4 = labels.loc[d.ids, "watch"].eq("Series 4").values
for name, m in [("all subjects", np.ones(len(d.ids), bool)), ("evaluated on Series 4 only", s4),
                ("evaluated on Series 3 only", ~s4)]:
    auc, lo, hi = auc_ci(y.values[m], score.values[m])
    print(f"  model trained on all: {name:28s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}] n={m.sum()}")
    rowsB.append(dict(test=f"trained on all, {name}", auc=auc, ci_low=lo, ci_high=hi, n=int(m.sum())))
for g in ["PD", "DD"]:
    k = labels.loc[d.ids, "group"].eq(g).values
    yy = (~s4[k]).astype(int)
    auc, lo, hi = auc_ci(yy, score.values[k])
    print(f"  within {g}: does the PD score separate Series 3 from Series 4? AUC {auc:.3f} [{lo:.3f}-{hi:.3f}] "
          f"(mean score S3 {score.values[k][~s4[k]].mean():.3f} vs S4 {score.values[k][s4[k]].mean():.3f})")
    rowsB.append(dict(test=f"within {g}: PD-score, Series 3 vs Series 4", auc=auc, ci_low=lo, ci_high=hi, n=int(k.sum())))
pd.DataFrame(rowsB).to_csv(f"{OUT}/a2_shortcut.csv", index=False)

print("\n=== C. External device validation: PD vs HC, train Series 4 -> test Series 3 ===")
rowsC = []
dd = labels[labels["group"].isin(["PD", "HC"])]
tr = dd.index[dd["watch"] == "Series 4"].values; te = dd.index[dd["watch"] == "Series 3"].values
y_tr = (labels.loc[tr, "group"] == "PD").astype(int).values
y_te = (labels.loc[te, "group"] == "PD").astype(int).values
F = features.loc[np.r_[tr, te]]
dev = pd.Series(np.r_[np.zeros(len(tr)), np.ones(len(te))], index=F.index)

def zscore(F):
    return F.groupby(dev).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9))

def ranknorm(F):
    return F.groupby(dev).rank(pct=True)

dom_auc = pd.Series({c: abs(roc_auc_score(dev, F[c]) - 0.5) for c in F.columns})
acc_cols = [c for c in F.columns if "_acc_" in c]
gyr_cols = [c for c in F.columns if "_gyr_" in c or "_decr_" in c or "_sync_" in c]
variants = {
    "no harmonization": F,
    "per-device z-scoring": zscore(F),
    "per-device rank normalization": ranknorm(F),
    "drop 25% most device-specific features": F[dom_auc.sort_values().index[:int(0.75 * len(dom_auc))]],
    "drop 50% most device-specific features": F[dom_auc.sort_values().index[:int(0.5 * len(dom_auc))]],
    "gyroscope features only": F[gyr_cols],
    "accelerometer features only": F[acc_cols],
}

ref = cv_scores(tr, y_tr)
auc, lo, hi = auc_ci(y_tr, ref)
print(f"  reference: 5-fold CV within Series 4             AUC {auc:.3f} [{lo:.3f}-{hi:.3f}] (n={len(tr)})")
rowsC.append(dict(variant="reference: CV within Series 4", auc=auc, ci_low=lo, ci_high=hi, n=len(tr)))
for name, G in variants.items():
    p = np.mean([make_model(G.shape[1], s).fit(G.loc[tr].values, y_tr).predict_proba(G.loc[te].values)[:, 1]
                 for s in range(N_REP)], axis=0)
    auc, lo, hi = auc_ci(y_te, p)
    print(f"  {name:45s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}] (n={len(te)}, {G.shape[1]} features)", flush=True)
    rowsC.append(dict(variant=name, auc=auc, ci_low=lo, ci_high=hi, n=len(te), n_features=G.shape[1]))
pd.DataFrame(rowsC).to_csv(f"{OUT}/a2_cross_device.csv", index=False)

print("\n=== D. Where is the device signature? (univariate |AUC-0.5|, within HC and within PD) ===")
rowsD = []
for g in ["HC", "PD"]:
    sub = labels.index[labels["group"] == g]
    yd = labels.loc[sub, "series3"].values
    single = pd.Series({c: abs(roc_auc_score(yd, features.loc[sub, c]) - 0.5) for c in features.columns})
    for kind, cols in [("accelerometer", [c for c in features if "_acc_" in c]),
                       ("gyroscope", [c for c in features if "_gyr_" in c]),
                       ("speed/decrement", [c for c in features if "_decr_" in c]),
                       ("left-right sync", [c for c in features if "_sync_" in c])]:
        rowsD.append(dict(group=g, by="sensor", level=kind, mean_abs_auc_dev=single[cols].mean(), n_features=len(cols)))
    for t in TASKS:
        cols = [c for c in features if c.split("_")[0] == t]
        rowsD.append(dict(group=g, by="task", level=t, mean_abs_auc_dev=single[cols].mean(), n_features=len(cols)))
    top = single.sort_values(ascending=False).head(8)
    print(f"  {g}: top features: " + ", ".join(f"{k} ({v + 0.5:.2f})" for k, v in top.items()))
D = pd.DataFrame(rowsD)
print(D.pivot_table(index=["by", "level"], columns="group", values="mean_abs_auc_dev").round(3).to_string())
D.to_csv(f"{OUT}/a2_localisation.csv", index=False)
