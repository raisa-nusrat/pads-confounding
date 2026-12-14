import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from common import (features, clinical, labels, Q, make_model, oof, Design, d_matched, pool,
                    bootstrap_plan, boot_auc, ci, OUT)

N_REP, N_BOOT = 5, 2000
GROUPS = {
    "confounds (sex + age + watch + DBS)": labels[["male", "age", "series3", "dbs"]],
    "questionnaire": labels[Q],
    "family history + alcohol response": labels[["family_history", "alcohol_improves"]],
    "clinical markers": clinical,
    "signal": features,
    "signal + clinical markers": features.join(clinical),
}

def auc_ci(y, p, seed=0):
    rng = np.random.default_rng(seed); b = []
    while len(b) < N_BOOT:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            b.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), *ci(b)

def rep_scores(X, design, reps=N_REP):
    return np.mean([oof(X, design.y, design.folds(s), s)[0] for s in range(reps)], axis=0)

rows = []

et_or_pd = labels[(labels["group"] == "PD") | (labels["condition"] == "Essential Tremor")]
label_pd = lambda ids: (labels.loc[ids, "group"] == "PD").astype(int).values

def et_matched(seed):
    rng = np.random.default_rng(seed)
    p = et_or_pd[et_or_pd["watch"] == "Series 4"]
    ids, grp = [], []
    for sex in (0, 1):
        A = p[(p["group"] == "PD") & (p["male"] == sex)]; B = p[(p["group"] != "PD") & (p["male"] == sex)]
        free = A["age"].to_dict()
        for i in rng.permutation(B.index.values):
            cand = np.array(list(free.keys())); ages = np.array(list(free.values()))
            gap = np.abs(ages - B.loc[i, "age"])
            if gap.min() > 3:
                continue
            j = cand[rng.choice(np.flatnonzero(gap == gap.min()))]
            ids += [j, i]; grp += [len(grp) // 2] * 2; del free[j]
    ids = np.array(ids)
    return Design(ids, label_pd(ids), groups=np.array(grp))

subsets = {
    "ALL": et_or_pd.index.values,
    "SERIES4": et_or_pd.index[et_or_pd["watch"] == "Series 4"].values,
    "SERIES4-noDBS": et_or_pd.index[(et_or_pd["watch"] == "Series 4") & (et_or_pd["dbs"] == 0)].values,
}
for tag, ids in subsets.items():
    d = Design(ids, label_pd(ids))
    print(f"\n=== A. PD ({d.y.sum()}) vs ET ({(1 - d.y).sum()}) | {tag} ===", flush=True)
    for name, table in GROUPS.items():
        auc, lo, hi = auc_ci(d.y, rep_scores(table.loc[ids].values, d))
        print(f"  {name:38s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
        rows.append(dict(section=f"A. PD vs ET ({tag})", comparison=name, n_pd=int(d.y.sum()),
                         n_other=int((1 - d.y).sum()), auc=auc, ci_low=lo, ci_high=hi))
    for marker, sign in [("kinetic_trem_unaff", -1), ("kinetic_trem_aff", -1), ("rest_vs_post_aff", 1)]:
        auc, lo, hi = auc_ci(d.y, sign * clinical.loc[ids, marker].values)
        print(f"  single marker {marker:24s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]")
        rows.append(dict(section=f"A. PD vs ET ({tag})", comparison=f"single marker: {marker}",
                         n_pd=int(d.y.sum()), n_other=int((1 - d.y).sum()), auc=auc, ci_low=lo, ci_high=hi))

designs = [et_matched(s) for s in range(10)]
print(f"\n=== A. PD vs ET | MATCHED (Series 4, sex, age +-3 y) | pairs={len(designs[0].y) // 2} ===")
plan = bootstrap_plan(designs)
for name in ["confounds (sex + age + watch + DBS)", "questionnaire", "clinical markers", "signal"]:
    sc = [oof(GROUPS[name].loc[d.ids].values, d.y, d.folds(s), s)[0] for s, d in enumerate(designs)]
    auc = np.mean([roc_auc_score(d.y, s_) for d, s_ in zip(designs, sc)])
    lo, hi = ci(boot_auc(sc, designs, plan))
    print(f"  {name:38s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
    rows.append(dict(section="A. PD vs ET (MATCHED)", comparison=name, n_pd=len(designs[0].y) // 2,
                     n_other=len(designs[0].y) // 2, auc=auc, ci_low=lo, ci_high=hi))
sc = [-clinical.loc[d.ids, "kinetic_trem_unaff"].values for d in designs]
auc = np.mean([roc_auc_score(d.y, s_) for d, s_ in zip(designs, sc)]); lo, hi = ci(boot_auc(sc, designs, plan))
print(f"  single marker kinetic_trem_unaff        AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]")
rows.append(dict(section="A. PD vs ET (MATCHED)", comparison="single marker: kinetic_trem_unaff",
                 n_pd=len(designs[0].y) // 2, n_other=len(designs[0].y) // 2, auc=auc, ci_low=lo, ci_high=hi))

print("\n=== B. Unseen DD conditions (Series 4): trained WITH vs WITHOUT the condition ===")
p4 = pool("PD", "DD", series4_only=True)
ids_all = p4.index.values
y_all = (p4["group"] == "PD").astype(int).values
X_all = features.loc[ids_all].values
cond = p4["condition"].values
seen = np.mean([oof(X_all, y_all, list(StratifiedKFold(5, shuffle=True, random_state=s).split(X_all, y_all)), s)[0]
                for s in range(N_REP)], axis=0)
for c in ["Essential Tremor", "Atypical Parkinsonism", "Other Movement Disorders", "Multiple Sclerosis"]:
    held = cond == c
    keep = ~held
    Xk, yk = X_all[keep], y_all[keep]
    sc_keep = np.zeros(keep.sum()); sc_held = np.zeros(held.sum())
    for s in range(N_REP):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Xk, yk):
            m = make_model(Xk.shape[1], s).fit(Xk[tr], yk[tr])
            sc_keep[te] += m.predict_proba(Xk[te])[:, 1] / N_REP
            sc_held += m.predict_proba(X_all[held])[:, 1] / (5 * N_REP)
    pd_mask_keep = yk == 1
    y_test = np.r_[np.ones(pd_mask_keep.sum()), np.zeros(held.sum())].astype(int)
    unseen = auc_ci(y_test, np.r_[sc_keep[pd_mask_keep], sc_held])
    pd_mask = y_all == 1
    seen_c = auc_ci(np.r_[np.ones(pd_mask.sum()), np.zeros(held.sum())].astype(int),
                    np.r_[seen[pd_mask], seen[held]])
    print(f"  PD vs {c:26s} n={held.sum():3d}  seen in training AUC {seen_c[0]:.3f} [{seen_c[1]:.3f}-{seen_c[2]:.3f}]"
          f"   unseen AUC {unseen[0]:.3f} [{unseen[1]:.3f}-{unseen[2]:.3f}]", flush=True)
    for kind, t in [("seen", seen_c), ("unseen", unseen)]:
        rows.append(dict(section="B. unseen conditions (Series 4)", comparison=f"PD vs {c} ({kind})",
                         n_pd=int(pd_mask.sum()), n_other=int(held.sum()), auc=t[0], ci_low=t[1], ci_high=t[2]))

print("\n=== C. PD subtypes ===")
pdp = labels[(labels["group"] == "PD") & labels["subtype"].notna()]
print("  Series 3 share by subtype:", pdp.groupby("subtype")["series3"].mean().round(2).to_dict(),
      "| DBS share:", pdp.groupby("subtype")["dbs"].mean().round(2).to_dict())
for tag, sub in [("all", pdp), ("Series 4", pdp[pdp["watch"] == "Series 4"])]:
    tr_ = sub[sub["subtype"].isin(["tremor", "rigid"])]
    ids = tr_.index.values; y = (tr_["subtype"] == "tremor").astype(int).values
    d = Design(ids, y)
    for name, table in [("confounds (sex + age + watch + DBS)", GROUPS["confounds (sex + age + watch + DBS)"]),
                        ("questionnaire", labels[Q]), ("clinical markers", clinical), ("signal", features)]:
        auc, lo, hi = auc_ci(y, rep_scores(table.loc[ids].values, d))
        print(f"  tremor ({y.sum()}) vs rigid ({(1 - y).sum()}) | {tag:8s} | {name:36s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
        rows.append(dict(section=f"C. tremor vs rigid ({tag})", comparison=name, n_pd=int(y.sum()),
                         n_other=int((1 - y).sum()), auc=auc, ci_low=lo, ci_high=hi))

y3 = pdp["subtype"].values; X3 = features.loc[pdp.index].values
preds = []
for s in range(N_REP):
    from sklearn.model_selection import cross_val_predict
    from sklearn.ensemble import ExtraTreesClassifier
    m = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                             n_jobs=2, random_state=s)
    preds.append(cross_val_predict(m, X3, y3, cv=StratifiedKFold(5, shuffle=True, random_state=s)))
bas = [balanced_accuracy_score(y3, p) for p in preds]
cm = confusion_matrix(y3, preds[0], labels=["tremor", "mixed", "rigid"])
print(f"  3 subtypes, signal: balanced accuracy {np.mean(bas):.3f} (sd {np.std(bas):.3f}; chance 0.333)")
print("  confusion (rows true tremor/mixed/rigid):", cm.tolist())
rows.append(dict(section="C. three subtypes", comparison="signal (balanced accuracy)", n_pd=len(y3),
                 n_other=np.nan, auc=np.mean(bas), ci_low=np.min(bas), ci_high=np.max(bas)))
pd.DataFrame(cm, index=["tremor", "mixed", "rigid"], columns=["tremor", "mixed", "rigid"]).to_csv(f"{OUT}/a3_confusion.csv")

for st in ["tremor", "mixed", "rigid"]:
    k = (cond != None) & (y_all == 1) & (labels.loc[ids_all, "subtype"].values == st)
    dd = y_all == 0
    t = auc_ci(np.r_[np.ones(k.sum()), np.zeros(dd.sum())].astype(int), np.r_[seen[k], seen[dd]])
    print(f"  {st:6s} PD (n={k.sum()}) vs DD (n={dd.sum()}), Series 4: AUC {t[0]:.3f} [{t[1]:.3f}-{t[2]:.3f}]")
    rows.append(dict(section="C. PD subtype vs DD (Series 4)", comparison=f"{st} PD vs DD", n_pd=int(k.sum()),
                     n_other=int(dd.sum()), auc=t[0], ci_low=t[1], ci_high=t[2]))
pd.DataFrame(rows).to_csv(f"{OUT}/a3_differential.csv", index=False)
print("\nSaved a3_differential.csv")
