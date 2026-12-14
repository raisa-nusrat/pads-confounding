import os, glob, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results"); F = os.path.join(HERE, "figures"); T = os.path.join(HERE, "tables")
os.makedirs(F, exist_ok=True); os.makedirs(T, exist_ok=True)
labels = pd.read_csv(os.path.join(HERE, "data/labels.csv"), index_col="id")
labels["series3"] = (labels["watch"] == "Series 3").astype(int)
clinical = pd.read_csv(os.path.join(HERE, "data/clinical_features.csv"), index_col="id")

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GREY, LIGHT, GRID = "#0b0b0b", "#52514e", "#9a9893", "#c9c8c3", "#e4e3df"
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "font.family": "DejaVu Sans",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "savefig.bbox": "tight",
    "lines.linewidth": 1.8, "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left"})
FEAT = [("confounds (sex + age + watch)", "Confounds only", GREY, "o"),
        ("questionnaire", "Questionnaire", ORANGE, "s"),
        ("signal", "Smartwatch signal", BLUE, "D"),
        ("signal + questionnaire", "Signal + questionnaire", AQUA, "^")]
SETTINGS = ["FULL", "AUTHORS", "SERIES4", "SIZE-MATCHED", "CONTROLLED", "MATCHED", "MATCHED-noDBS"]
SET_NAMES = ["All", "Authors'\nsubset", "Series 4\nonly", "Size-\nmatched", "Series 4\n+ sex", "Series 4\n+ sex + age\n(primary)", "Primary,\nno DBS"]

def save(fig, name):
    fig.savefig(f"{F}/{name}.png", dpi=300); fig.savefig(f"{F}/{name}.pdf"); plt.close(fig)
    print("saved", name)

def chance(ax, vertical=False):
    (ax.axvline if vertical else ax.axhline)(0.5, color=MUTED, lw=0.8, ls="--", zorder=1)

def whisk(ax, x, y, lo, hi, color, marker="o", horizontal=False, ms=5, label=None, mfc=None):
    if horizontal:
        ax.errorbar(y, x, xerr=[[y - lo], [hi - y]], fmt=marker, color=color, ms=ms, elinewidth=1,
                    capsize=0, label=label, mfc=mfc or color, zorder=3)
    else:
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=marker, color=color, ms=ms, elinewidth=1,
                    capsize=0, label=label, mfc=mfc or color, zorder=3)

a1 = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/a1_PD*.csv")])
a1p = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/a1_paired_*.csv")])

def fig1():
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1.25, 1.1], "wspace": 0.45})

    a = ax[0]
    groups = ["PD", "DD", "HC"]; shades = [INK, MUTED, GREY]
    meas = [("male", "Men (%)"), ("series3", "Recorded with Series 3 (%)")]
    for k, (col, nm) in enumerate(meas):
        for j, g in enumerate(groups):
            v = 100 * labels.loc[labels.group == g, col].mean()
            a.barh(k * 4 + j, v, color=shades[j], height=0.8)
            a.text(v + 1.5, k * 4 + j, f"{g} {v:.0f}%", va="center", fontsize=7.5, color=INK)
    a.set_yticks([1, 5]); a.set_yticklabels([m[1] for m in meas]); a.invert_yaxis()
    a.set_xlim(0, 100); a.set_xlabel("% of group"); a.grid(axis="y", visible=False)
    a.set_title("A  Groups differ in sex and watch model")

    d = pd.read_csv(f"{R}/a2_decodability.csv")
    b = ax[1]
    tnames = {"watch model (Series 3)": "Watch model", "sex (male)": "Sex", "age above group median": "Age (above median)"}
    for i, (t, tn) in enumerate(tnames.items()):
        for j, g in enumerate(groups):
            r = d[(d.target == t) & (d.group == g)]
            if not len(r):
                continue
            r = r.iloc[0]
            col = BLUE if t.startswith("watch") else GREY
            whisk(b, i * 4 + j, r.auc, r.ci_low, r.ci_high, col, horizontal=True)
            b.text(0.315, i * 4 + j, g, va="center", fontsize=7, color=MUTED)
    b.set_yticks([1, 5, 9]); b.set_yticklabels(list(tnames.values())); b.invert_yaxis()
    chance(b, vertical=True); b.set_xlim(0.3, 1.0); b.set_xlabel("AUC, predicted from the movement signal")
    b.grid(axis="y", visible=False)
    b.set_title("B  The signal encodes non-disease variables\n     (within one diagnosis group)")

    c = ax[2]
    art = pd.read_csv(f"{R}/a0_cv_artifact.csv")
    s = art.groupby(["task", "design", "scheme"]).auc.agg(["mean", "std"]).reset_index()
    combos = [("PD vs DD", "CONTROLLED"), ("PD vs DD", "MATCHED"), ("PD vs HC", "CONTROLLED"), ("PD vs HC", "MATCHED")]
    names = ["PD vs DD\nsex-\nbalanced", "PD vs DD\nage + sex\nmatched", "PD vs HC\nsex-\nbalanced", "PD vs HC\nage + sex\nmatched"]
    for i, (t, dz) in enumerate(combos):
        for scheme, off, col in [("class-stratified folds (v1)", -0.15, GREY), ("design-preserving folds (v2)", 0.15, BLUE)]:
            r = s[(s.task == t) & (s.design == dz) & (s.scheme == scheme)].iloc[0]
            c.errorbar(i + off, r["mean"], yerr=r["std"], fmt="o", color=col, ms=5, elinewidth=1, capsize=0)
    chance(c); c.set_xticks(range(4)); c.set_xticklabels(names, fontsize=7.5); c.set_ylim(0.2, 0.7)
    c.set_ylabel("AUC of a confounds-only model"); c.grid(axis="x", visible=False)
    c.legend(handles=[Line2D([], [], marker="o", ls="", color=GREY, label="class-stratified folds (common practice)"),
                      Line2D([], [], marker="o", ls="", color=BLUE, label="design-preserving folds (this study)")],
             loc="upper left", fontsize=7)
    c.set_title("C  Common folds push a confound\n     baseline below chance")
    save(fig, "fig1_confounders")

def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), sharey=True)
    for ax, task in zip(axes, ["PD vs DD", "PD vs HC"]):
        x = np.arange(len(SETTINGS))
        ax.axvspan(4.5, 5.5, color="#eef3fb", zorder=0, lw=0)
        chance(ax)
        for k, (feat, lab, col, mk) in enumerate(FEAT):
            d = a1[(a1.task == task) & (a1.features == feat)].set_index("setting").reindex(SETTINGS)
            off = (k - 1.5) * 0.1
            ax.errorbar(x + off, d.auc, yerr=[d.auc - d.auc_low, d.auc_high - d.auc], fmt=mk + "-", color=col,
                        ms=4.5, lw=1.4, elinewidth=0.9, capsize=0, label=lab, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(SET_NAMES, fontsize=7.2); ax.set_ylim(0.2, 1.02)
        ax.grid(axis="x", visible=False)
        sig = a1[(a1.task == task) & (a1.features == "signal")].set_index("setting")
        ttl = {"PD vs DD": "A  PD vs other movement disorders", "PD vs HC": "B  PD vs healthy controls"}[task]
        ax.set_title(f"{ttl}\nsignal AUC {sig.loc['FULL', 'auc']:.2f} (all) → {sig.loc['MATCHED', 'auc']:.2f} (primary)",
                     fontsize=9.5, loc="left")
    axes[0].set_ylabel("AUC (95% CI)")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.10))
    save(fig, "fig2_main_results")

def fig3():
    tc = np.load(f"{R}/timecourse.npz")
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.55, width_ratios=[1, 1.15])
    t = 0.5 + np.arange(960) / 100
    for k, task in enumerate(["LiftHold", "CrossArms"]):
        a = fig.add_subplot(gs[0, k])
        for watch, col in [("Series 4", BLUE), ("Series 3", ORANGE)]:
            q = tc[f"{task}|{watch}"]; n = int(tc[f"{task}|{watch}|n"][0])
            a.fill_between(t, q[0], q[2], color=col, alpha=0.18, lw=0)
            a.plot(t, q[1], color=col, lw=1.6, label=f"{watch} (n={n})")
        a.set_xlabel("time in recording (s)"); a.set_ylabel("wrist rotation speed (rad/s)")
        a.set_xlim(0.5, 10.1); a.set_ylim(0, None); a.legend(fontsize=7.5, loc="upper right")
        a.set_title(f"{'A' if k == 0 else 'B'}  {task}: the movement itself differs\n     between watch periods (median, IQR)")
    c = fig.add_subplot(gs[1, 0])
    loc = pd.read_csv(f"{R}/a2_localisation.csv")
    lt = loc[loc.by == "task"].pivot_table(index="level", columns="group", values="mean_abs_auc_dev").sort_values("HC")
    y = np.arange(len(lt))
    cols = [BLUE if i in ("LiftHold", "CrossArms") else GREY for i in lt.index]
    c.barh(y + 0.2, lt["HC"], height=0.38, color=cols)
    c.barh(y - 0.2, lt["PD"], height=0.38, color=cols, alpha=0.45)
    c.set_yticks(y); c.set_yticklabels(lt.index, fontsize=7.5); c.grid(axis="y", visible=False)
    c.set_xlabel("watch signature: mean |AUC \u2212 0.5| per feature")
    c.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.45)],
             labels=["controls", "PD"], fontsize=7, loc="lower right")
    c.set_title("C  Watch signature by task, LiftHold highest\n     (blue: the two tasks removed in D)")
    d = fig.add_subplot(gs[1, 1])
    cd = pd.read_csv(f"{R}/a2_cross_device.csv"); dc = pd.read_csv(f"{R}/a2b_device_controls.csv")
    g = lambda feats, test: dc[(dc.analysis == "PD vs HC") & (dc.features == feats) & (dc.test == test)].iloc[0]
    rows = [("CV within Series 4", g("all tasks", "CV within Series 4"), GREY),
            ("CV within Series 3", g("all tasks", "CV within Series 3"), GREY),
            ("Series 4 \u2192 Series 3", g("all tasks", "train Series 4 -> test Series 3"), BLUE),
            ("   + per-device z-scoring", cd[cd.variant == "per-device z-scoring"].iloc[0], BLUE),
            ("   + per-device rank normalisation", cd[cd.variant == "per-device rank normalization"].iloc[0], BLUE),
            ("   + drop 50% most device-specific features", cd[cd.variant == "drop 50% most device-specific features"].iloc[0], BLUE),
            ("   + drop LiftHold and CrossArms", g("without LiftHold + CrossArms", "train Series 4 -> test Series 3"), BLUE),
            ("Series 3 \u2192 Series 4", g("all tasks", "train Series 3 -> test Series 4"), ORANGE),
            ("   + drop LiftHold and CrossArms", g("without LiftHold + CrossArms", "train Series 3 -> test Series 4"), ORANGE)]
    for i, (nm, r, col) in enumerate(rows):
        whisk(d, i, r.auc, r.ci_low, r.ci_high, col, horizontal=True)
        d.text(r.ci_high + 0.01, i, f"{r.auc:.2f}", va="center", fontsize=7.5, color=INK)
    d.set_yticks(range(len(rows))); d.set_yticklabels([r[0] for r in rows], fontsize=7.5); d.invert_yaxis()
    chance(d, vertical=True); d.set_xlim(0.45, 1.02); d.set_xlabel("PD vs HC AUC (95% CI)"); d.grid(axis="y", visible=False)
    d.set_title("D  External device validation: PD vs HC\n     across watch generations")
    save(fig, "fig3_device_protocol")

def fig4():
    a3 = pd.read_csv(f"{R}/a3_differential.csv")
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.35, 0.9, 1.15], "wspace": 0.5})
    a = ax[0]
    feats = [("confounds (sex + age + watch + DBS)", "Confounds"), ("family history + alcohol response", "Family history + alcohol"),
             ("questionnaire", "Questionnaire"), ("single marker: kinetic_trem_unaff", "Kinetic tremor (1 marker)"),
             ("clinical markers", "Clinical markers (46)"), ("signal", "Signal (561)")]
    secs = [("A. PD vs ET (ALL)", "all", 0.35), ("A. PD vs ET (SERIES4)", "Series 4", 0.65), ("A. PD vs ET (MATCHED)", "matched pairs", 1.0)]
    for i, (f, fn) in enumerate(feats):
        for j, (sec, sn, alpha) in enumerate(secs):
            r = a3[(a3.section == sec) & (a3.comparison == f)]
            if not len(r):
                continue
            r = r.iloc[0]
            a.errorbar(r.auc, i + (j - 1) * 0.22, xerr=[[r.auc - r.ci_low], [r.ci_high - r.auc]], fmt="o", ms=4,
                       color=BLUE, alpha=alpha, elinewidth=1, capsize=0, label=sn if i == 5 else None)
    a.set_yticks(range(len(feats))); a.set_yticklabels([f[1] for f in feats]); chance(a, vertical=True)
    a.set_xlim(0.3, 1.0); a.set_xlabel("AUC (95% CI)"); a.grid(axis="y", visible=False)
    a.legend(fontsize=7, loc="upper left", title="cohort", title_fontsize=7)
    a.set_title("A  PD vs essential tremor")
    b = ax[1]
    grp = [("HC", labels.index[labels.group == "HC"]), ("PD", labels.index[labels.group == "PD"]),
           ("ET", labels.index[labels.condition == "Essential Tremor"])]
    data = [clinical.loc[ids, "kinetic_trem_unaff"].values for _, ids in grp]
    bp = b.boxplot(data, widths=0.55, showfliers=False, patch_artist=True, medianprops={"color": INK, "lw": 1.5})
    for p, col in zip(bp["boxes"], [LIGHT, LIGHT, BLUE]):
        p.set_facecolor(col); p.set_alpha(0.6); p.set_edgecolor(MUTED)
    for k, v in enumerate(data):
        b.scatter(np.random.default_rng(k).normal(k + 1, 0.06, len(v)), v, s=4, color=INK, alpha=0.3, lw=0)
    b.set_xticks([1, 2, 3]); b.set_xticklabels([f"{g}\n(n={len(i)})" for g, i in grp])
    b.set_ylabel("kinetic tremor, less tremulous side\n(log share of >4 Hz movement)"); b.grid(axis="x", visible=False)
    b.set_title("B  Kinetic tremor is highest in ET")
    c = ax[2]
    un = a3[a3.section == "B. unseen conditions (Series 4)"].copy()
    un["cond"] = un.comparison.str.replace("PD vs ", "").str.replace(r" \((seen|unseen)\)", "", regex=True)
    un["kind"] = un.comparison.str.extract(r"\((seen|unseen)\)")[0]
    conds = un[un.kind == "seen"].sort_values("auc").cond.tolist()
    for i, cnd in enumerate(conds):
        s = un[(un.cond == cnd) & (un.kind == "seen")].iloc[0]; u = un[(un.cond == cnd) & (un.kind == "unseen")].iloc[0]
        whisk(c, i + 0.12, s.auc, s.ci_low, s.ci_high, GREY, horizontal=True, label="in training" if i == 0 else None)
        whisk(c, i - 0.12, u.auc, u.ci_low, u.ci_high, BLUE, horizontal=True, label="never seen" if i == 0 else None)
    c.set_yticks(range(len(conds))); c.set_yticklabels([f"{x}\n(n={int(un[un.cond == x].n_other.iloc[0])})" for x in conds], fontsize=7.5)
    chance(c, vertical=True); c.set_xlim(0.3, 1.0); c.set_xlabel("AUC vs PD, Series 4 (95% CI)"); c.grid(axis="y", visible=False)
    c.legend(fontsize=7, loc="upper left")
    c.set_title("C  Disorders unseen in training are harder")
    save(fig, "fig4_differential")

def fig5():
    TASKS = ["Relaxed", "RelaxedTask", "StretchHold", "LiftHold", "HoldWeight", "PointFinger", "DrinkGlas",
             "CrossArms", "TouchIndex", "TouchNose", "Entrainment"]
    an = [("pd_vs_dd", "PD vs DD (matched)"), ("pd_vs_hc", "PD vs HC (matched)"), ("subtype", "Tremor vs rigid PD")]
    fig = plt.figure(figsize=(12, 6.6)); gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.35, height_ratios=[1.35, 1])
    for k, (tag, nm) in enumerate(an):
        d = pd.read_csv(f"{R}/a4_{tag}.csv").set_index("set")
        a = fig.add_subplot(gs[0, k])
        full = d.loc["all features"]
        a.axvspan(full.ci_low, full.ci_high, color="#eef3fb", lw=0); a.axvline(full.auc, color=BLUE, lw=1)
        order = sorted(TASKS, key=lambda t: d.loc[f"ONLY {t}", "auc"])
        for i, t in enumerate(order):
            r = d.loc[f"ONLY {t}"]
            whisk(a, i, r.auc, r.ci_low, r.ci_high, GREY, horizontal=True, ms=4)
        a.set_yticks(range(len(order))); a.set_yticklabels(order, fontsize=7.5); chance(a, vertical=True)
        a.set_xlim(0.3, 1.0); a.grid(axis="y", visible=False); a.set_xlabel("AUC, one task alone")
        a.text(0.98, 0.03, f"blue line: all tasks, {full.auc:.2f}\n(shaded: 95% CI)", transform=a.transAxes,
               ha="right", va="bottom", color=BLUE, fontsize=7)
        a.set_title(f"{'ABC'[k]}  {nm}")
    fam = pd.read_csv(f"{R}/a4b_families.csv")
    fams = ["rest (40 s)", "posture (30 s)", "kinetic (50 s)", "rest + posture (70 s)",
            "all except Entrainment (120 s)", "all 11 tasks (140 s)"]
    for k, a_nm in enumerate(["PD vs DD (matched)", "PD vs HC (matched)", "tremor vs rigid PD"]):
        a = fig.add_subplot(gs[1, k])
        dd = fam[fam.analysis == a_nm].set_index("family").reindex(fams)
        for i, f in enumerate(fams):
            r = dd.loc[f]
            whisk(a, i, r.auc, r.ci_low, r.ci_high, BLUE if f.startswith("all 11") else GREY, horizontal=True, ms=4)
        a.set_yticks(range(len(fams))); a.set_yticklabels(fams if k == 0 else [], fontsize=7.5); a.invert_yaxis()
        chance(a, vertical=True); a.set_xlim(0.3, 1.0); a.grid(axis="y", visible=False)
        a.set_xlabel("AUC (95% CI)"); a.set_title(f"{'DEF'[k]}  {['PD vs DD', 'PD vs HC', 'Tremor vs rigid'][k]}: task families")
    save(fig, "fig5_what_carries_signal")

def fig6():
    with open(f"{R}/a1_preds_PDvsDD_SERIES4.pkl", "rb") as fh:
        P = pickle.load(fh)
    y = P["designs"][0].y
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), gridspec_kw={"wspace": 0.35})
    a, b, c = ax
    prev = y.mean()
    series = [("signal", "Smartwatch signal", BLUE), ("signal + questionnaire", "Signal + questionnaire", AQUA),
              ("questionnaire", "Questionnaire", ORANGE)]
    pts = np.linspace(0.05, 0.95, 91)
    for name, lab, col in series:
        p = np.mean([r["cal"] for r in P["preds"][name]], axis=0)
        bins = np.quantile(p, np.linspace(0, 1, 9)); idx = np.clip(np.digitize(p, bins[1:-1]), 0, 7)
        mp = [p[idx == k].mean() for k in range(8)]; ob = [y[idx == k].mean() for k in range(8)]
        a.plot(mp, ob, "o-", color=col, ms=4, lw=1.3, label=lab)
        nb = [((p >= t) & (y == 1)).mean() - ((p >= t) & (y == 0)).mean() * t / (1 - t) for t in pts]
        b.plot(pts, nb, color=col, lw=1.6, label=lab)
    a.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--"); a.set_xlim(0, 1); a.set_ylim(0, 1)
    a.set_xlabel("predicted probability of PD"); a.set_ylabel("observed share with PD"); a.legend(fontsize=7, loc="upper left")
    a.set_title("A  Calibration, PD vs DD (Series 4)")
    b.plot(pts, prev - (1 - prev) * pts / (1 - pts), color=GREY, lw=1, label="treat all as PD")
    b.axhline(0, color=MUTED, lw=0.8, label="treat none"); b.set_ylim(-0.05, prev + 0.05); b.set_xlim(0.3, 0.95)
    b.set_xlabel("threshold probability"); b.set_ylabel("net benefit"); b.legend(fontsize=7, loc="upper right")
    b.set_title(f"B  Decision curve (PD prevalence {prev:.0%})")
    lc = pd.read_csv(f"{R}/a5_learning.csv")
    for task, col in [("PD vs DD", BLUE), ("PD vs HC", GREY)]:
        d = lc[lc.task == task]
        c.errorbar(d.n_train, d.auc, yerr=d.sd, fmt="o-", color=col, ms=4, lw=1.4, capsize=0, label=task)
    chance(c); c.set_ylim(0.45, 1.0); c.set_xlabel("training subjects (Series 4)"); c.set_ylabel("AUC (mean ± SD)")
    c.legend(fontsize=7.5, loc="lower right"); c.set_title("C  Learning curves")
    save(fig, "fig6_clinical_utility")

def figS():
    m = pd.read_csv(f"{R}/a5_models.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True)
    for a, task in zip(ax, ["PD vs DD", "PD vs HC"]):
        d = m[m.task == task].reset_index(drop=True)
        for i, r in d.iterrows():
            whisk(a, i, r.auc, r.ci_low, r.ci_high, BLUE if "main" in r.model else GREY, horizontal=True)
        a.set_yticks(range(len(d))); a.set_yticklabels(d.model); a.invert_yaxis(); chance(a, vertical=True)
        a.set_xlim(0.3, 1.0); a.grid(axis="y", visible=False); a.set_xlabel("AUC (95% CI), matched design")
        a.set_title(task)
    save(fig, "figS1_model_sensitivity")
    perms = sorted(glob.glob(f"{R}/a6_perm_*.csv"))
    if perms:
        fig, ax = plt.subplots(1, len(perms), figsize=(3.6 * len(perms), 2.8), squeeze=False)
        for a, f in zip(ax[0], perms):
            d = pd.read_csv(f)
            a.hist(d.null_auc, bins=25, color=LIGHT, edgecolor="white")
            a.axvline(d.observed.iloc[0], color=BLUE, lw=2)
            nm = os.path.basename(f)[8:-4].replace("vs", " vs ").replace("plus", " + ").replace("_", ", ")
            a.set_title(f"{nm}\nobserved {d.observed.iloc[0]:.2f}, p = {d.p.iloc[0]:.3f}", fontsize=8.5)
            a.set_xlabel("AUC with labels swapped within pairs"); a.set_ylabel("permutations"); a.grid(axis="x", visible=False)
        save(fig, "figS2_permutation")
    cm = pd.read_csv(f"{R}/a3_confusion.csv", index_col=0)
    fig, a = plt.subplots(figsize=(3.6, 3.2))
    pct = cm.values / cm.values.sum(axis=1, keepdims=True) * 100
    a.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{cm.values[i, j]}\n({pct[i, j]:.0f}%)", ha="center", va="center", fontsize=8,
                   color="white" if pct[i, j] > 55 else INK)
    a.set_xticks(range(3)); a.set_xticklabels(cm.columns); a.set_yticks(range(3))
    a.set_yticklabels([f"{c} (n={n})" for c, n in zip(cm.index, cm.values.sum(axis=1))])
    a.set_xlabel("predicted"); a.set_ylabel("true"); a.grid(False); a.set_title("Three PD subtypes (signal)")
    save(fig, "figS3_subtypes")

def figS_sim():
    d = pd.read_csv(f"{R}/a11_simulation.csv")
    s = d.groupby(["n_pairs", "scheme"]).agg(c=("auc_confounds", "mean"), c5=("auc_confounds", lambda v: np.percentile(v, 5)),
                                             c95=("auc_confounds", lambda v: np.percentile(v, 95)),
                                             k=("contrast", "mean"), k5=("contrast", lambda v: np.percentile(v, 5)),
                                             k95=("contrast", lambda v: np.percentile(v, 95))).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"wspace": 0.3})
    for scheme, col, off in [("class-stratified folds", GREY, -0.04), ("pair-preserving folds", BLUE, 0.04)]:
        r = s[s.scheme == scheme]; x = np.log10(r.n_pairs) + off
        ax[0].errorbar(x, r.c, yerr=[r.c - r.c5, r.c95 - r.c], fmt="o-", color=col, ms=5, lw=1.4, capsize=0, label=scheme)
        ax[1].errorbar(x, r.k, yerr=[r.k - r.k5, r.k95 - r.k], fmt="o-", color=col, ms=5, lw=1.4, capsize=0, label=scheme)
    ax[0].axhline(0.5, color=MUTED, lw=0.8, ls="--"); ax[0].text(np.log10(200), 0.51, "true value", ha="right", fontsize=7, color=MUTED)
    ax[1].axhline(0.2, color=MUTED, lw=0.8, ls="--"); ax[1].text(np.log10(200), 0.21, "true value", ha="right", fontsize=7, color=MUTED)
    for a in ax:
        a.set_xticks(np.log10([20, 50, 100, 200])); a.set_xticklabels([20, 50, 100, 200]); a.set_xlabel("matched pairs")
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("AUC of confounds-only model"); ax[1].set_ylabel("signal AUC minus confounds AUC")
    ax[0].legend(fontsize=7.5, loc="lower right")
    ax[0].set_title("A  Null confounds: true AUC 0.50"); ax[1].set_title("B  Contrast: true value 0.20")
    save(fig, "figS4_simulation")

def figS_sub():
    d = pd.read_csv(f"{R}/a10_subgroups.csv")
    d = d[(d.features == "signal") & ~d.subgroup.str.startswith("difference") & d.auc.notna()]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False, gridspec_kw={"wspace": 0.55})
    for a, task in zip(ax, ["PD vs DD", "PD vs HC"]):
        r = d[d.task == task].reset_index(drop=True)
        for i, row in r.iterrows():
            whisk(a, i, row.auc, row.ci_low, row.ci_high, BLUE if row.split == "watch" else GREY, horizontal=True)
        a.set_yticks(range(len(r)))
        a.set_yticklabels([f"{row.subgroup} (n={int(row.n)})" + (" *" if row.setting == "FULL" else "") for _, row in r.iterrows()], fontsize=7.5)
        a.invert_yaxis(); a.axvline(0.5, color=MUTED, lw=0.8, ls="--"); a.set_xlim(0.45, 1.0)
        a.grid(axis="y", visible=False); a.set_xlabel("AUC (95% CI), signal"); a.set_title(task)
    fig.text(0.01, -0.04, "Series 4 cohort for sex, age and DBS; * all subjects for watch model.", fontsize=7, color=MUTED)
    save(fig, "figS5_subgroups")

def figS_flow():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 6.2)); ax.set_xlim(0, 110); ax.set_ylim(0, 62); ax.axis("off")
    def box(x, y, w, h, txt, col=LIGHT, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=col, ec=MUTED, lw=0.8, alpha=0.9))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, fontweight="bold" if bold else "normal", color=INK)
    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
    L = labels
    n = lambda g, w=None: int(((L.group == g) & ((L.watch == w) if w else True)).sum())
    box(38, 54, 34, 6, f"PADS v1.0.0: {len(L)} participants\nPD {n('PD')} | DD {n('DD')} | HC {n('HC')}", "#dbe7f7", True)
    box(10, 43, 34, 6, f"Series 4: {(L.watch == 'Series 4').sum()}\nPD {n('PD', 'Series 4')} | DD {n('DD', 'Series 4')} | HC {n('HC', 'Series 4')}")
    box(66, 43, 34, 6, f"Series 3: {(L.watch == 'Series 3').sum()}\nPD {n('PD', 'Series 3')} | DD {n('DD', 'Series 3')} | HC {n('HC', 'Series 3')}")
    arrow(50, 54, 30, 49.6); arrow(60, 54, 80, 49.6)
    rows = [("FULL (all subjects)", "PD 276 vs DD 114", "PD 276 vs HC 79"),
            ("SERIES4", "183 vs 103", "183 vs 48"),
            ("CONTROLLED: + equal men/women", "94 vs 98", "94 vs 32"),
            ("MATCHED (primary): + age within 3 y", "88 pairs", "43 pairs"),
            ("MATCHED, no DBS", "72 pairs", "41 pairs")]
    ax.text(14, 37.5, "Evaluation designs", fontsize=8.5, fontweight="bold"); ax.text(53, 37.5, "PD vs DD", fontsize=8.5, fontweight="bold")
    ax.text(78, 37.5, "PD vs HC", fontsize=8.5, fontweight="bold")
    for i, (a, b, c) in enumerate(rows):
        y = 31 - i * 6.2
        col = "#dbe7f7" if "primary" in a else LIGHT
        box(4, y, 38, 4.4, a, col, "primary" in a); box(48, y, 20, 4.4, b, col); box(73, y, 20, 4.4, c, col)
    ax.text(97, 31 + 2.2, "external device\nvalidation:\ntrain Series 4,\ntest Series 3", fontsize=7, color=MUTED, va="center")
    ax.text(4, 0.5, "Also: PD vs ET 276 vs 28 (Series 4: 183 vs 22; 22 matched pairs); PD subtypes 244 (tremor 52, mixed 80, rigid 112). "
            "Sampled designs drawn 10 times.", fontsize=7, color=MUTED)
    save(fig, "figS6_flow")

def figS_ext():
    p = f"{R}/b3_external.csv"
    if not os.path.exists(p):
        print("skip figS7: run b2 + b3 first"); return
    d = pd.read_csv(p); d = d[~d.marker.str.contains("Spearman")].reset_index(drop=True)
    fig, a = plt.subplots(figsize=(7.5, 3.2))
    for i, r in d.iterrows():
        whisk(a, i - 0.12, r.pads_auc, r.pads_ci_low, r.pads_ci_high, GREY, horizontal=True, label="PADS (development)" if i == 0 else None)
        whisk(a, i + 0.12, r.ext_auc, r.ext_ci_low, r.ext_ci_high, BLUE, horizontal=True, label="BioStamp (external)" if i == 0 else None)
    a.set_yticks(range(len(d))); a.set_yticklabels(d.marker, fontsize=7.5); a.invert_yaxis()
    a.axvline(0.5, color=MUTED, lw=0.8, ls="--"); a.set_xlim(0.2, 1.02); a.grid(axis="y", visible=False)
    a.set_xlabel("PD vs controls, AUC (95% CI)"); a.legend(fontsize=7.5, loc="upper left")
    n = f"{int(d.ext_n_pd.iloc[0])} PD / {int(d.ext_n_ctrl.iloc[0])} controls"
    a.set_title(f"External check: same markers, direction and cut-off fixed in PADS ({n})")
    save(fig, "figS7_external")

def tables():
    rows = []
    for g in ["PD", "DD", "HC"]:
        d = labels[labels.group == g]
        rows.append({"Group": g, "n": len(d), "Men, n (%)": f"{d.male.sum()} ({100 * d.male.mean():.0f})",
                     "Age, mean (SD)": f"{d.age.mean():.1f} ({d.age.std():.1f})",
                     "Series 3, n (%)": f"{d.series3.sum()} ({100 * d.series3.mean():.0f})",
                     "DBS, n": int(d.dbs.sum()),
                     "Disease duration, median (IQR), y": "-" if g == "HC" else
                     f"{d.duration.median():.0f} ({d.duration.quantile(.25):.0f}-{d.duration.quantile(.75):.0f})",
                     "Family history, n (%)": f"{d.family_history.sum()} ({100 * d.family_history.mean():.0f})"})
    pd.DataFrame(rows).to_csv(f"{T}/table1_cohort.csv", index=False)
    wide = a1.copy()
    wide["cell"] = wide.apply(lambda r: f"{r.auc:.2f} [{r.auc_low:.2f}-{r.auc_high:.2f}]", axis=1)
    w = wide.pivot_table(index=["task", "setting"], columns="features", values="cell", aggfunc="first")
    w = w.reindex(columns=[f[0] for f in FEAT])
    w = w.reindex(sorted(w.index, key=lambda k: (k[0], SETTINGS.index(k[1]))))
    w.to_csv(f"{T}/table2_main_auc.csv")
    full = a1.copy(); full["o"] = full.setting.map(SETTINGS.index)
    full.sort_values(["task", "o", "features"]).drop(columns="o").round(3).to_csv(f"{T}/tableS1_all_metrics.csv", index=False)
    a1p.round(3).to_csv(f"{T}/tableS2_paired_differences.csv", index=False)
    pd.read_csv(f"{R}/a3_differential.csv").round(3).to_csv(f"{T}/table3_differential.csv", index=False)
    print("saved tables")

if __name__ == "__main__":
    import sys, traceback
    todo = sys.argv[1:] or ["tables", "fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "figS", "figS_sim", "figS_sub", "figS_flow", "figS_ext"]
    for name in todo:
        try:
            globals()[name]()
        except Exception:
            print("FAILED", name); traceback.print_exc()
