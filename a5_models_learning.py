import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import features, d_matched, d_series4, bootstrap_plan, boot_auc, ci, OUT, N_JOBS, make_model

N_DRAWS = 5
MODELS = {
    "extra trees (main)": lambda s: make_model(999, s),
    "random forest": lambda s: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                                      class_weight="balanced_subsample", n_jobs=N_JOBS, random_state=s),
    "gradient boosting": lambda s: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                                                  l2_regularization=1.0, class_weight="balanced", random_state=s),
    "logistic regression (L2)": lambda s: make_pipeline(StandardScaler(), LogisticRegression(
        C=0.01, class_weight="balanced", max_iter=5000)),
    "logistic regression (L1)": lambda s: make_pipeline(StandardScaler(), LogisticRegression(
        C=0.05, penalty="l1", solver="liblinear", class_weight="balanced", max_iter=5000)),
}

def oof_raw(model_fn, X, y, folds, seed):
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = model_fn(seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p

if sys.argv[1] == "models":
    rows = []
    for a, b in [("PD", "DD"), ("PD", "HC")]:
        designs = [d_matched(a, b, s) for s in range(N_DRAWS)]
        plan = bootstrap_plan(designs)
        print(f"=== {a} vs {b} | MATCHED ===", flush=True)
        for name, fn in MODELS.items():
            sc = [oof_raw(fn, features.loc[d.ids].values, d.y, d.folds(s), s) for s, d in enumerate(designs)]
            auc = np.mean([roc_auc_score(d.y, x) for d, x in zip(designs, sc)])
            lo, hi = ci(boot_auc(sc, designs, plan))
            print(f"  {name:28s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
            rows.append(dict(task=f"{a} vs {b}", model=name, auc=auc, ci_low=lo, ci_high=hi))
    pd.DataFrame(rows).to_csv(f"{OUT}/a5_models.csv", index=False)
else:
    rows = []
    for a, b in [("PD", "DD"), ("PD", "HC")]:
        d = d_series4(a, b)
        X, y = features.loc[d.ids].values, d.y
        print(f"=== learning curve {a} vs {b} | Series 4 | n={len(y)} ===", flush=True)
        for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
            aucs = []
            for s in range(5):
                rng = np.random.default_rng(s)
                p = np.zeros(len(y))
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
                    sub = []
                    for c in (0, 1):
                        k = tr[y[tr] == c]
                        sub += list(rng.choice(k, max(5, int(round(frac * len(k)))), replace=False))
                    sub = np.array(sub)
                    p[te] = make_model(999, s).fit(X[sub], y[sub]).predict_proba(X[te])[:, 1]
                aucs.append(roc_auc_score(y, p))
            n_train = int(round(0.8 * len(y) * frac))
            print(f"  {frac:.0%} of training folds (~{n_train} subjects): AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}", flush=True)
            rows.append(dict(task=f"{a} vs {b}", fraction=frac, n_train=n_train, auc=np.mean(aucs), sd=np.std(aucs)))
    pd.DataFrame(rows).to_csv(f"{OUT}/a5_learning.csv", index=False)
