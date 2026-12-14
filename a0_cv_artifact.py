import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import (FEATURE_GROUPS, Design, d_controlled, d_matched, oof, OUT)

N_DRAWS = 20
X_all = FEATURE_GROUPS["confounds (sex + age + watch)"]
rows = []
for a, b in [("PD", "DD"), ("PD", "HC")]:
    for name, builder in [("CONTROLLED", d_controlled), ("MATCHED", d_matched)]:
        for s in range(N_DRAWS):
            d = builder(a, b, s)
            X = X_all.loc[d.ids].values
            naive = Design(d.ids, a)
            for scheme, folds in [("class-stratified folds (v1)", naive.folds(s)),
                                  ("design-preserving folds (v2)", d.folds(s))]:
                raw, _, _ = oof(X, d.y, folds, s)
                rows.append(dict(task=f"{a} vs {b}", design=name, scheme=scheme, draw=s,
                                 auc=roc_auc_score(d.y, raw)))
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/a0_cv_artifact.csv", index=False)
summ = df.groupby(["task", "design", "scheme"])["auc"].agg(["mean", "std", "min", "max"]).round(3)
print(summ.to_string())
