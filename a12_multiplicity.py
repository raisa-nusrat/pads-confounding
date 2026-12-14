import glob
import numpy as np
import pandas as pd
from common import OUT

def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); adj[i] = running
    return adj

pr = pd.concat([pd.read_csv(f) for f in glob.glob(f"{OUT}/a1_paired_*.csv")]).reset_index(drop=True)
pr["p_raw"] = np.maximum(pr["p"], 1 / 2000)
pr["p_holm"] = holm(pr["p_raw"]); pr["family"] = "paired AUC differences (a1)"
perms = []
for f in glob.glob(f"{OUT}/a6_perm_*.csv"):
    d = pd.read_csv(f); tag = f.split("a6_perm_")[1][:-4]
    perms.append(dict(task=tag.split("_")[0].replace("vs", " vs "), setting="MATCHED (draw 0)",
                      comparison=f"{tag.split('_')[1]} vs permuted labels", diff=d.observed.iloc[0] - d.null_auc.mean(),
                      p_raw=d.p.iloc[0]))
perms = pd.DataFrame(perms)
prim = (perms.task == "PD vs DD") & perms.comparison.str.startswith("signal")
perms["family"] = np.where(prim, "PRIMARY (not adjusted)", "other permutation tests")
perms["p_holm"] = perms["p_raw"]
sec = perms.family == "other permutation tests"
perms.loc[sec, "p_holm"] = holm(perms.loc[sec, "p_raw"])
out = pd.concat([perms, pr[["family", "task", "setting", "comparison", "diff", "ci_low", "ci_high", "p_raw", "p_holm"]]])
out.to_csv(f"{OUT}/a12_holm.csv", index=False)
print(out[out.family != "paired AUC differences (a1)"].round(4).to_string(index=False))
print(f"\nPaired differences: {len(pr)} tests; significant at 0.05 raw: {(pr.p_raw < .05).sum()}, after Holm: {(pr.p_holm < .05).sum()}")
print(pr[pr.p_holm < 0.05][["task", "setting", "comparison", "diff", "p_raw", "p_holm"]].round(4).to_string(index=False))
print("\nMATCHED design, all paired comparisons:")
print(pr[pr.setting == "MATCHED"][["task", "comparison", "diff", "ci_low", "ci_high", "p_raw", "p_holm"]].round(3).to_string(index=False))
