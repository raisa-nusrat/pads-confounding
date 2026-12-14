import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import features, labels, make_model, oof, ci, OUT

N_REP = 5

def auc_ci(y, p, seed=0, n=2000):
    rng = np.random.default_rng(seed); b = []
    while len(b) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            b.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), *ci(b)

def cv(ids, y, cols):
    X = features.loc[ids, cols].values
    return np.mean([oof(X, y, list(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)), s)[0]
                    for s in range(N_REP)], axis=0)

def transfer(tr, y_tr, te, cols):
    return np.mean([make_model(len(cols), s).fit(features.loc[tr, cols].values, y_tr)
                    .predict_proba(features.loc[te, cols].values)[:, 1] for s in range(N_REP)], axis=0)

rows = []
dd = labels[labels["group"].isin(["PD", "HC"])]
s4 = dd.index[dd["watch"] == "Series 4"].values; s3 = dd.index[dd["watch"] == "Series 3"].values
y4 = (labels.loc[s4, "group"] == "PD").astype(int).values; y3 = (labels.loc[s3, "group"] == "PD").astype(int).values
ALL = list(features.columns)
NO_DRIFT = [c for c in ALL if c.split("_")[0] not in ("LiftHold", "CrossArms")]
print(f"Series 4: PD {y4.sum()} HC {(1 - y4).sum()} | Series 3: PD {y3.sum()} HC {(1 - y3).sum()}")
for name, cols in [("all tasks", ALL), ("without LiftHold + CrossArms", NO_DRIFT)]:
    for test, fn, y in [("CV within Series 4", lambda c: cv(s4, y4, c), y4),
                        ("CV within Series 3", lambda c: cv(s3, y3, c), y3),
                        ("train Series 4 -> test Series 3", lambda c: transfer(s4, y4, s3, c), y3),
                        ("train Series 3 -> test Series 4", lambda c: transfer(s3, y3, s4, c), y4)]:
        auc, lo, hi = auc_ci(y, fn(cols))
        print(f"  PD vs HC | {name:30s} | {test:34s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
        rows.append(dict(analysis="PD vs HC", features=name, test=test, auc=auc, ci_low=lo, ci_high=hi))
for g in ["HC", "PD"]:
    ids = labels.index[labels["group"] == g].values; y = labels.loc[ids, "series3"].values
    for name, cols in [("all tasks", ALL), ("without LiftHold + CrossArms", NO_DRIFT)]:
        auc, lo, hi = auc_ci(y, cv(ids, y, cols))
        print(f"  fingerprint within {g} | {name:30s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
        rows.append(dict(analysis=f"fingerprint within {g}", features=name, test="CV", auc=auc, ci_low=lo, ci_high=hi))
pd.DataFrame(rows).to_csv(f"{OUT}/a2b_device_controls.csv", index=False)
