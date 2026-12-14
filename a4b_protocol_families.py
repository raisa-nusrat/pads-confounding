import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import features, labels, Design, d_matched, oof, bootstrap_plan, boot_auc, ci, OUT

FAM = {"rest (40 s)": ["Relaxed", "RelaxedTask"],
       "posture (30 s)": ["StretchHold", "LiftHold", "HoldWeight"],
       "kinetic (50 s)": ["PointFinger", "DrinkGlas", "CrossArms", "TouchIndex", "TouchNose"],
       "rest + posture (70 s)": ["Relaxed", "RelaxedTask", "StretchHold", "LiftHold", "HoldWeight"],
       "all except Entrainment (120 s)": ["Relaxed", "RelaxedTask", "StretchHold", "LiftHold", "HoldWeight",
                                          "PointFinger", "DrinkGlas", "CrossArms", "TouchIndex", "TouchNose"],
       "all 11 tasks (140 s)": None}
sub = labels[(labels["group"] == "PD") & labels["subtype"].isin(["tremor", "rigid"])]
ANALYSES = {"PD vs DD (matched)": [d_matched("PD", "DD", s) for s in range(5)],
            "PD vs HC (matched)": [d_matched("PD", "HC", s) for s in range(5)],
            "tremor vs rigid PD": [Design(sub.index.values, (sub["subtype"] == "tremor").astype(int).values)] * 5}
rows = []
for an, designs in ANALYSES.items():
    plan = bootstrap_plan(designs)
    for fam, tasks in FAM.items():
        cols = list(features.columns) if tasks is None else [c for c in features if c.split("_")[0] in tasks]
        sc = [oof(features.loc[d.ids, cols].values, d.y, d.folds(s), s)[0] for s, d in enumerate(designs)]
        auc = np.mean([roc_auc_score(d.y, x) for d, x in zip(designs, sc)])
        lo, hi = ci(boot_auc(sc, designs, plan))
        print(f"  {an:20s} | {fam:32s} AUC {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
        rows.append(dict(analysis=an, family=fam, n_features=len(cols), auc=auc, ci_low=lo, ci_high=hi))
pd.DataFrame(rows).to_csv(f"{OUT}/a4b_families.csv", index=False)
