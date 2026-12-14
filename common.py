import os
import warnings
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("PADS_V2_DATA", os.path.join(HERE, "data"))
OUT = os.environ.get("PADS_V2_OUT", os.path.join(HERE, "results"))
os.makedirs(OUT, exist_ok=True)
N_JOBS = int(os.environ.get("PADS_N_JOBS", "2"))

features = pd.read_csv(f"{DATA}/features.csv", index_col="id")
clinical = pd.read_csv(f"{DATA}/clinical_features.csv", index_col="id").drop(columns="affected_is_left")
labels = pd.read_csv(f"{DATA}/labels.csv", index_col="id")
labels["series3"] = (labels["watch"] == "Series 3").astype(int)
Q = [f"Q{i:02d}" for i in range(1, 31)]
_auth = f"{DATA}/authors_gender_matched_ids.csv"
AUTHORS_SUBSET = pd.read_csv(_auth)["id"].values if os.path.exists(_auth) else None

TASKS = ["Relaxed", "RelaxedTask", "StretchHold", "LiftHold", "HoldWeight", "PointFinger",
         "DrinkGlas", "CrossArms", "TouchIndex", "TouchNose", "Entrainment"]

FEATURE_GROUPS = {
    "confounds (sex + age + watch)": labels[["male", "age", "series3"]],
    "questionnaire": labels[Q],
    "signal": features,
    "signal + questionnaire": features.join(labels[Q]),
}

def make_model(n_features, seed, n_trees=300):
    if n_features <= 40:
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=5000, class_weight="balanced", C=0.5))
    return ExtraTreesClassifier(n_estimators=n_trees, min_samples_leaf=3, max_features="sqrt",
                                bootstrap=True, oob_score=True, class_weight="balanced_subsample",
                                n_jobs=N_JOBS, random_state=seed)

def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))

def fit_predict(X_tr, y_tr, X_te, seed, model_fn=make_model):
    m = model_fn(X_tr.shape[1], seed).fit(X_tr, y_tr)
    raw = m.predict_proba(X_te)[:, 1]
    if hasattr(m, "oob_decision_function_"):
        inner = m.oob_decision_function_[:, 1]
        inner = np.where(np.isnan(inner), np.nanmean(inner), inner)
    else:
        inner = cross_val_predict(model_fn(X_tr.shape[1], seed), X_tr, y_tr,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                  method="predict_proba")[:, 1]
    cand = np.unique(inner)
    thr = cand[int(np.argmax([balanced_accuracy_score(y_tr, inner >= t) for t in cand]))]
    platt = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(inner)[:, None], y_tr)
    cal = platt.predict_proba(_logit(raw)[:, None])[:, 1]
    return raw, cal, (raw >= thr).astype(int)

def oof(X, y, folds, seed, model_fn=make_model):
    raw, cal, pred = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y), dtype=int)
    for tr, te in folds:
        raw[te], cal[te], pred[te] = fit_predict(X[tr], y[tr], X[te], seed, model_fn)
    return raw, cal, pred

class Design:
    def __init__(self, ids, a, strat_kind="class", groups=None):
        self.ids = np.asarray(ids)
        self.y = (labels.loc[self.ids, "group"] == a).astype(int).values if isinstance(a, str) \
            else np.asarray(a).astype(int)
        self.strat_kind = strat_kind
        self.groups = None if groups is None else np.asarray(groups)

    def strat(self, y=None):
        y = self.y if y is None else y
        if self.strat_kind == "class_sex":
            return y * 2 + labels.loc[self.ids, "male"].values
        return y

    def folds(self, seed, y=None, k=5):
        y = self.y if y is None else y
        z = np.zeros(len(y))
        if self.groups is not None:
            return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(z, y, self.groups))
        return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(z, self.strat(y)))

def pool(a, b, series4_only=False, drop_dbs=False):
    p = labels[labels["group"].isin([a, b])]
    if series4_only:
        p = p[p["watch"] == "Series 4"]
    if drop_dbs:
        p = p[p["dbs"] == 0]
    return p

def d_full(a, b):
    return Design(pool(a, b).index.values, a)

def d_series4(a, b):
    return Design(pool(a, b, series4_only=True).index.values, a)

def d_authors(a, b):
    ids = [i for i in AUTHORS_SUBSET if labels.loc[i, "group"] in (a, b)]
    return Design(np.array(ids), a)

def d_controlled(a, b, seed, drop_dbs=False):
    rng = np.random.default_rng(seed)
    p = pool(a, b, series4_only=True, drop_dbs=drop_dbs)
    ids = []
    for g in (a, b):
        grp = p[p["group"] == g]
        k = min((grp["male"] == 1).sum(), (grp["male"] == 0).sum())
        for sex in (0, 1):
            ids += list(rng.choice(grp.index[grp["male"] == sex], k, replace=False))
    return Design(np.array(ids), a, strat_kind="class_sex")

def d_matched(a, b, seed, drop_dbs=False, max_gap=3):
    rng = np.random.default_rng(seed)
    p = pool(a, b, series4_only=True, drop_dbs=drop_dbs)
    ids, grp_id = [], []
    for sex in (0, 1):
        A = p[(p["group"] == a) & (p["male"] == sex)]
        B = p[(p["group"] == b) & (p["male"] == sex)]
        small, large = (A, B) if len(A) <= len(B) else (B, A)
        free = large["age"].to_dict()
        for i in rng.permutation(small.index.values):
            if not free:
                break
            cand = np.array(list(free.keys())); ages = np.array(list(free.values()))
            gap = np.abs(ages - small.loc[i, "age"])
            if gap.min() > max_gap:
                continue
            j = cand[rng.choice(np.flatnonzero(gap == gap.min()))]
            ids += [i, j]; grp_id += [len(grp_id) // 2] * 2; del free[j]
    return Design(np.array(ids), a, groups=np.array(grp_id))

def d_size_matched(a, b, seed, n_a, n_b):
    rng = np.random.default_rng(1000 + seed)
    p = pool(a, b)
    ids = list(rng.choice(p.index[p["group"] == a], n_a, replace=False))
    ids += list(rng.choice(p.index[p["group"] == b], n_b, replace=False))
    return Design(np.array(ids), a)

def calibration_slope(y, p):
    lp = _logit(p)
    return LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y).coef_[0, 0]

def metrics(y, raw, cal, pred):
    return dict(auc=roc_auc_score(y, raw), ba=balanced_accuracy_score(y, pred),
                sens=pred[y == 1].mean(), spec=1 - pred[y == 0].mean(),
                brier=brier_score_loss(y, cal), cal_slope=calibration_slope(y, cal))

def bootstrap_plan(designs, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    plan = []
    while len(plan) < n_boot:
        r = rng.integers(len(designs)); d = designs[r]
        if d.groups is None:
            i = rng.integers(0, len(d.y), len(d.y))
        else:
            g = np.unique(d.groups)
            pick = rng.choice(g, len(g))
            members = {k: np.flatnonzero(d.groups == k) for k in g}
            i = np.concatenate([members[k] for k in pick])
        if d.y[i].min() != d.y[i].max():
            plan.append((r, i))
    return plan

def boot_auc(scores, designs, plan):
    return np.array([roc_auc_score(designs[r].y[i], scores[r][i]) for r, i in plan])

def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def permute_labels(d, rng):
    y = d.y.copy()
    if d.groups is not None:
        for g in np.unique(d.groups):
            k = np.flatnonzero(d.groups == g)
            if rng.random() < 0.5:
                y[k] = y[k[::-1]]
        return y
    if d.strat_kind == "class_sex":
        male = labels.loc[d.ids, "male"].values
        for s in (0, 1):
            k = np.flatnonzero(male == s)
            y[k] = rng.permutation(y[k])
        return y
    return rng.permutation(y)

def save_pickle(obj, name):
    with open(os.path.join(OUT, name), "wb") as fh:
        pickle.dump(obj, fh)

def load_pickle(name):
    with open(os.path.join(OUT, name), "rb") as fh:
        return pickle.load(fh)
