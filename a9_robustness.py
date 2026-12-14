import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from common import FEATURE_GROUPS, features, d_matched, oof, bootstrap_plan, boot_auc, ci, OUT, N_JOBS

GRID = [dict(min_samples_leaf=l, max_features=m) for l in (1, 3, 10) for m in ("sqrt", 0.2)]

def tuned_oof(X, y, folds, seed):
    p = np.zeros(len(y)); chosen = []
    for tr, te in folds:
        best, best_auc = None, -1
        for g in GRID:
            m = ExtraTreesClassifier(n_estimators=300, bootstrap=True, oob_score=True,
                                     class_weight="balanced_subsample", n_jobs=N_JOBS, random_state=seed, **g).fit(X[tr], y[tr])
            inner = np.nan_to_num(m.oob_decision_function_[:, 1], nan=0.5)
            a = roc_auc_score(y[tr], inner)
            if a > best_auc:
                best, best_auc = m, a; bg = g
        p[te] = best.predict_proba(X[te])[:, 1]; chosen.append(f"leaf={bg['min_samples_leaf']},mf={bg['max_features']}")
    return p, chosen

rows = []
if sys.argv[1] == "tuning":
    for a, b in [("PD", "DD"), ("PD", "HC")]:
        designs = [d_matched(a, b, s) for s in range(5)]
        plan = bootstrap_plan(designs)
        fixed = [oof(features.loc[d.ids].values, d.y, d.folds(s), s)[0] for s, d in enumerate(designs)]
        tuned, picks = [], []
        for s, d in enumerate(designs):
            p, ch = tuned_oof(features.loc[d.ids].values, d.y, d.folds(s), s)
            tuned.append(p); picks += ch
            print(f"  {a} vs {b} draw {s}: fixed {roc_auc_score(d.y, fixed[s]):.3f}  tuned {roc_auc_score(d.y, p):.3f}", flush=True)
        for name, sc in [("fixed (main analysis)", fixed), ("nested-tuned", tuned)]:
            auc = np.mean([roc_auc_score(d.y, x) for d, x in zip(designs, sc)]); lo, hi = ci(boot_auc(sc, designs, plan))
            rows.append(dict(task=f"{a} vs {b}", model=name, auc=auc, ci_low=lo, ci_high=hi))
            print(f"=== {a} vs {b} | {name}: AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
        dif = boot_auc(tuned, designs, plan) - boot_auc(fixed, designs, plan)
        rows.append(dict(task=f"{a} vs {b}", model="tuned - fixed", auc=float(np.mean(
            [roc_auc_score(d.y, t) - roc_auc_score(d.y, f) for d, t, f in zip(designs, tuned, fixed)])),
            ci_low=ci(dif)[0], ci_high=ci(dif)[1]))
        print("  most chosen settings:", pd.Series(picks).value_counts().head(3).to_dict())
    pd.DataFrame(rows).to_csv(f"{OUT}/a9_tuning.csv", index=False)
else:
    for a, b in [("PD", "DD"), ("PD", "HC")]:
        for gap in (1, 3, 5):
            designs = [d_matched(a, b, s, max_gap=gap) for s in range(10)]
            plan = bootstrap_plan(designs)
            for name in ["confounds (sex + age + watch)", "questionnaire", "signal"]:
                sc = [oof(FEATURE_GROUPS[name].loc[d.ids].values, d.y, d.folds(s), s)[0] for s, d in enumerate(designs)]
                auc = np.mean([roc_auc_score(d.y, x) for d, x in zip(designs, sc)]); lo, hi = ci(boot_auc(sc, designs, plan))
                print(f"  {a} vs {b} | age window +-{gap} y | pairs {len(designs[0].y) // 2} | {name:30s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
                rows.append(dict(task=f"{a} vs {b}", age_window=gap, pairs=len(designs[0].y) // 2, features=name,
                                 auc=auc, ci_low=lo, ci_high=hi))
    pd.DataFrame(rows).to_csv(f"{OUT}/a9_caliper.csv", index=False)
