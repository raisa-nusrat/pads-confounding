import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import OUT

N_SIM = 300
D_SIGNAL = np.sqrt(2) * norm.ppf(0.70)

def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))

def cv_auc(X, y, folds):
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)

rows = []
for n_pairs in (20, 50, 100, 200):
    for sim in range(N_SIM):
        rng = np.random.default_rng(1000 * n_pairs + sim)
        sex = np.repeat(rng.integers(0, 2, n_pairs), 2)
        age = np.repeat(rng.normal(64, 10, n_pairs), 2) + rng.uniform(-1.5, 1.5, 2 * n_pairs)
        y = np.tile([1, 0], n_pairs); pair = np.repeat(np.arange(n_pairs), 2)
        sig = rng.normal(0, 1, 2 * n_pairs) + D_SIGNAL * y
        C = np.c_[sex, age]; S = np.c_[sig]
        z = np.zeros(len(y))
        f_class = list(StratifiedKFold(5, shuffle=True, random_state=sim).split(z, y))
        f_pair = list(StratifiedGroupKFold(5, shuffle=True, random_state=sim).split(z, y, pair))
        for scheme, folds in [("class-stratified folds", f_class), ("pair-preserving folds", f_pair)]:
            a_conf = cv_auc(C, y, folds); a_sig = cv_auc(S, y, folds)
            rows.append(dict(n_pairs=n_pairs, sim=sim, scheme=scheme, auc_confounds=a_conf, auc_signal=a_sig,
                             contrast=a_sig - a_conf))
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/a11_simulation.csv", index=False)
s = df.groupby(["n_pairs", "scheme"]).agg(confounds_mean=("auc_confounds", "mean"),
                                          confounds_p5=("auc_confounds", lambda v: np.percentile(v, 5)),
                                          signal_mean=("auc_signal", "mean"), contrast_mean=("contrast", "mean"))
print("True values: confounds AUC 0.50, signal AUC 0.70, contrast 0.20")
print(s.round(3).to_string())
