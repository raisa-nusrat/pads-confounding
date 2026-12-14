import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import FEATURE_GROUPS, d_matched, permute_labels, oof, OUT

task, group, n_perm = sys.argv[1], sys.argv[2], int(sys.argv[3])
a, b = task.split(" vs ")
d = d_matched(a, b, 0)
X = FEATURE_GROUPS[group].loc[d.ids].values
obs = roc_auc_score(d.y, oof(X, d.y, d.folds(0), 0)[0])
rng = np.random.default_rng(123)
null = []
for k in range(n_perm):
    yp = permute_labels(d, rng)
    null.append(roc_auc_score(yp, oof(X, yp, d.folds(0, y=yp), 0)[0]))
    if (k + 1) % 25 == 0:
        print(f"  {task} {group}: {k + 1}/{n_perm}", flush=True)
null = np.array(null)
p = (1 + (null >= obs).sum()) / (1 + n_perm)
print(f"*** {task} | MATCHED draw 0 | {group}: AUC {obs:.3f}, null mean {null.mean():.3f} "
      f"(95th pct {np.percentile(null, 95):.3f}), p = {p:.4f}")
pd.DataFrame({"null_auc": null}).assign(observed=obs, p=p).to_csv(
    f"{OUT}/a6_perm_{task.replace(' ', '')}_{group.replace(' ', '').replace('+', 'plus')}.csv", index=False)
