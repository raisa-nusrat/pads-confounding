import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import features, labels, Design, d_matched, oof, bootstrap_plan, boot_auc, ci, OUT, TASKS

N_DRAWS = 5

def feature_type(c):
    if "_sync_" in c:
        return "left-right sync"
    side = "asymmetry" if c.endswith("_asym") else "level"
    if any(k in c for k in ("trempow", "pkfrac", "_pk_", "b3_7")):
        what = "tremor band"
    elif "_rms_" in c:
        what = "movement size"
    elif "gyr_max" in c or "decr" in c:
        what = "speed / decrement"
    else:
        what = "slow / fast bands"
    return f"{what} ({side})"

cols = features.columns
SETS = {"all features": list(cols)}
for t in TASKS:
    SETS[f"ONLY {t}"] = [c for c in cols if c.split("_")[0] == t]
    SETS[f"WITHOUT {t}"] = [c for c in cols if c.split("_")[0] != t]
types = pd.Series({c: feature_type(c) for c in cols})
for ty in sorted(types.unique()):
    SETS[f"TYPE {ty}"] = list(types.index[types == ty])

analysis = sys.argv[1]
if analysis == "pd_vs_dd":
    designs = [d_matched("PD", "DD", s) for s in range(N_DRAWS)]
elif analysis == "pd_vs_hc":
    designs = [d_matched("PD", "HC", s) for s in range(N_DRAWS)]
else:
    sub = labels[(labels["group"] == "PD") & labels["subtype"].isin(["tremor", "rigid"])]
    designs = [Design(sub.index.values, (sub["subtype"] == "tremor").astype(int).values)] * N_DRAWS
plan = bootstrap_plan(designs)
rows = []
print(f"=== {analysis}: {len(designs[0].y)} subjects, {N_DRAWS} draws ===", flush=True)
for name, cs in SETS.items():
    sc = [oof(features.loc[d.ids, cs].values, d.y, d.folds(s), s)[0] for s, d in enumerate(designs)]
    auc = np.mean([roc_auc_score(d.y, x) for d, x in zip(designs, sc)])
    lo, hi = ci(boot_auc(sc, designs, plan))
    rows.append(dict(analysis=analysis, set=name, n_features=len(cs), auc=auc, ci_low=lo, ci_high=hi))
    print(f"  {name:40s} ({len(cs):3d}) AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
df = pd.DataFrame(rows)
full = df.loc[df.set == "all features", "auc"].iloc[0]
df["drop_vs_all"] = np.where(df.set.str.startswith("WITHOUT"), full - df.auc, np.nan)
df.to_csv(f"{OUT}/a4_{analysis}.csv", index=False)
