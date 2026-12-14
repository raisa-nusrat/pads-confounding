import os
import numpy as np
import pandas as pd
from sktime.transformations.panel.rocket import MiniRocketMultivariate
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from common import d_full, d_controlled, d_matched, bootstrap_plan, boot_auc, ci, OUT, DATA

N_DRAWS, N_KERNELS = 3, 2000
signals = np.load(os.path.join(DATA, "signals.npy"), mmap_mode="r")
X_all = np.asarray(signals[..., ::2]).reshape(signals.shape[0], -1, signals.shape[-1] // 2).astype(np.float32)
X_all = X_all - X_all.mean(axis=-1, keepdims=True)

def oof_rocket(design, seed):
    x = X_all[design.ids - 1]
    score = np.zeros(len(design.y))
    for tr, te in design.folds(seed):
        mr = MiniRocketMultivariate(num_kernels=N_KERNELS, random_state=seed).fit(x[tr])
        clf = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-1, 4, 12), class_weight="balanced"))
        clf.fit(mr.transform(x[tr]).values, design.y[tr])
        score[te] = clf.decision_function(mr.transform(x[te]).values)
    return score

if __name__ == "__main__":
    rows = []
    for a, b in [("PD", "DD"), ("PD", "HC")]:
        for setting, maker in [("FULL", lambda s: d_full(a, b)), ("CONTROLLED", lambda s: d_controlled(a, b, s)),
                               ("MATCHED", lambda s: d_matched(a, b, s))]:
            designs = [maker(s) for s in range(N_DRAWS)]
            scores = []
            for s, d in enumerate(designs):
                scores.append(oof_rocket(d, s))
                print(f"  {a} vs {b} | {setting} | draw {s + 1}/{N_DRAWS}: AUC {roc_auc_score(d.y, scores[-1]):.3f}", flush=True)
            auc = np.mean([roc_auc_score(d.y, sc) for d, sc in zip(designs, scores)])
            lo, hi = ci(boot_auc(scores, designs, bootstrap_plan(designs)))
            print(f"=== MiniRocket {a} vs {b} | {setting}: AUC {auc:.3f} [{lo:.3f}-{hi:.3f}] ===", flush=True)
            rows.append(dict(task=f"{a} vs {b}", setting=setting, model="MiniRocket", auc=auc, ci_low=lo, ci_high=hi))
            pd.DataFrame(rows).to_csv(f"{OUT}/a8_minirocket.csv", index=False)
