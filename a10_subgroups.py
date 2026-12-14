import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import labels, load_pickle, ci, OUT

N_BOOT = 2000

def auc_boot(y, p, rng):
    while True:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            return roc_auc_score(y[i], p[i])

rows = []
for task in ["PD vs DD", "PD vs HC"]:
    for setting, splits in [("SERIES4", ["sex", "age", "dbs"]), ("FULL", ["watch"])]:
        P = load_pickle(f"a1_preds_{task.replace(' ', '')}_{setting}.pkl")
        ids = P["designs"][0].ids; y = P["designs"][0].y
        for feat in ["signal", "signal + questionnaire"]:
            raw = np.mean([r["raw"] for r in P["preds"][feat]], axis=0)
            cal = np.mean([r["cal"] for r in P["preds"][feat]], axis=0)
            lab = labels.loc[ids]
            groups = {"sex": {"women": lab["male"].values == 0, "men": lab["male"].values == 1},
                      "age": {"< 65 y": lab["age"].values < 65, ">= 65 y": lab["age"].values >= 65},
                      "dbs": {"no DBS": lab["dbs"].values == 0, "DBS": lab["dbs"].values == 1},
                      "watch": {"Series 4": lab["watch"].values == "Series 4", "Series 3": lab["watch"].values == "Series 3"}}
            for split in splits:
                (n1, m1), (n2, m2) = groups[split].items()
                rng = np.random.default_rng(0)
                b1, b2 = [], []
                ok = all(y[m].min() != y[m].max() and min(y[m].sum(), (1 - y[m]).sum()) >= 5 for m in (m1, m2))
                for name, m in [(n1, m1), (n2, m2)]:
                    if not (y[m].min() != y[m].max() and min(y[m].sum(), (1 - y[m]).sum()) >= 5):
                        rows.append(dict(task=task, setting=setting, features=feat, split=split, subgroup=name,
                                         n=int(m.sum()), n_pd=int(y[m].sum()), auc=np.nan))
                        continue
                    bs = [auc_boot(y[m], raw[m], rng) for _ in range(N_BOOT)]
                    (b1 if name == n1 else b2).extend(bs)
                    rows.append(dict(task=task, setting=setting, features=feat, split=split, subgroup=name,
                                     n=int(m.sum()), n_pd=int(y[m].sum()), auc=roc_auc_score(y[m], raw[m]),
                                     ci_low=ci(bs)[0], ci_high=ci(bs)[1],
                                     observed_pd_share=y[m].mean(), mean_predicted=cal[m].mean()))
                if ok:
                    d = np.array(b1) - np.array(b2)
                    a1 = roc_auc_score(y[m1], raw[m1]); a2 = roc_auc_score(y[m2], raw[m2])
                    rows.append(dict(task=task, setting=setting, features=feat, split=split,
                                     subgroup=f"difference ({n1} - {n2})", auc=a1 - a2, ci_low=ci(d)[0], ci_high=ci(d)[1],
                                     p=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/a10_subgroups.csv", index=False)
pd.set_option("display.width", 220)
print(df[df.features == "signal"].drop(columns=["features"]).round(3).to_string(index=False))
