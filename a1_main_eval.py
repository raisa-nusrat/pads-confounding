import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import (FEATURE_GROUPS, d_full, d_authors, d_series4, d_size_matched, d_controlled,
                    d_matched, oof, metrics, bootstrap_plan, boot_auc, ci, save_pickle, OUT)

N_REP, N_DRAWS = 5, 10
PAIRS = [("signal", "questionnaire"), ("signal + questionnaire", "questionnaire"),
         ("signal + questionnaire", "signal"), ("signal", "confounds (sex + age + watch)")]

def designs_for(setting, a, b):
    if setting == "FULL":
        return [d_full(a, b)] * N_REP
    if setting == "AUTHORS":
        return [d_authors(a, b)] * N_REP
    if setting == "SERIES4":
        return [d_series4(a, b)] * N_REP
    if setting == "CONTROLLED":
        return [d_controlled(a, b, s) for s in range(N_DRAWS)]
    if setting == "SIZE-MATCHED":
        ref = d_controlled(a, b, 0); n_a = int(ref.y.sum())
        return [d_size_matched(a, b, s, n_a, len(ref.y) - n_a) for s in range(N_DRAWS)]
    if setting == "MATCHED":
        return [d_matched(a, b, s) for s in range(N_DRAWS)]
    if setting == "MATCHED-noDBS":
        return [d_matched(a, b, s, drop_dbs=True) for s in range(N_DRAWS)]
    raise ValueError(setting)

def run(task, setting):
    a, b = task.split(" vs ")
    designs = designs_for(setting, a, b)
    d0 = designs[0]
    n_a = int(d0.y.sum()); n_b = len(d0.y) - n_a
    print(f"\n=== {task} | {setting} | {a}={n_a} {b}={n_b} | draws={len(designs)} ===", flush=True)
    plan = bootstrap_plan(designs)
    preds, rows = {}, []
    for name, table in FEATURE_GROUPS.items():
        P = []
        for s, d in enumerate(designs):
            raw, cal, pred = oof(table.loc[d.ids].values, d.y, d.folds(s), s)
            P.append(dict(ids=d.ids, y=d.y, raw=raw, cal=cal, pred=pred,
                          groups=d.groups, **metrics(d.y, raw, cal, pred)))
        preds[name] = P
        m = pd.DataFrame(P)[["auc", "ba", "sens", "spec", "brier", "cal_slope"]].mean()
        lo, hi = ci(boot_auc([p["raw"] for p in P], designs, plan))
        print(f"  {name:30s} AUC {m.auc:.3f} [{lo:.3f}-{hi:.3f}]  BA {m.ba:.3f}  sens {m.sens:.2f} "
              f"spec {m.spec:.2f}  Brier {m.brier:.3f}  slope {m.cal_slope:.2f}", flush=True)
        rows.append(dict(task=task, setting=setting, features=name, n_a=n_a, n_b=n_b,
                         auc_low=lo, auc_high=hi, **m.to_dict()))
    paired = []
    for f1, f2 in PAIRS:
        dif = boot_auc([p["raw"] for p in preds[f1]], designs, plan) - \
              boot_auc([p["raw"] for p in preds[f2]], designs, plan)
        point = np.mean([p1["auc"] - p2["auc"] for p1, p2 in zip(preds[f1], preds[f2])])
        p = min(1.0, 2 * min((dif <= 0).mean(), (dif >= 0).mean()))
        lo, hi = ci(dif)
        print(f"    {f1} - {f2}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.3f}")
        paired.append(dict(task=task, setting=setting, comparison=f"{f1} - {f2}",
                           diff=point, ci_low=lo, ci_high=hi, p=p))
    tag = f"{task.replace(' ', '')}_{setting}"
    pd.DataFrame(rows).to_csv(f"{OUT}/a1_{tag}.csv", index=False)
    pd.DataFrame(paired).to_csv(f"{OUT}/a1_paired_{tag}.csv", index=False)
    save_pickle({"designs": designs, "preds": preds}, f"a1_preds_{tag}.pkl")

if __name__ == "__main__":
    task = sys.argv[1]
    settings = sys.argv[2:] or ["FULL", "AUTHORS", "SERIES4", "SIZE-MATCHED", "CONTROLLED",
                                "MATCHED", "MATCHED-noDBS"]
    for st in settings:
        run(task, st)
