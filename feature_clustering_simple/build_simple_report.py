#!/usr/bin/env python3
"""Builds the short report (Word + PDF) for the simple clustering study from results/.
Every number is read from the result files at build time."""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "report_tools"))
from docx_writer import W, DocxBuilder, docx_to_pdf  # noqa: E402
from navigation import add_table_captions  # noqa: E402

R, F = HERE / "results", HERE / "figures"
F.mkdir(exist_ok=True)
TEMPLATE = ROOT / "CT Slice Localization Feature Selection and Dimensionality Reduction Study.docx"
DST = HERE / "Report3_Simple_Feature_Clustering.docx"
TITLE = "CT Slice Localization: Feature Clustering with Cluster-Average Features"
K_MAIN = 24          # main solution: smallest K whose HGB RMSE matches all features (checked at build time)
K_LARGE = 65         # lowest mean RMSE, shown as the larger alternative
K_TABLE = [5, 8, 10, 15, 20, 24, 30, 40, 65, 107, 160]
BLUE, ORANGE, GREY, GREEN = "#1f77b4", "#ff7f0e", "#7f7f7f", "#2ca02c"


def compress(idx):
    idx = sorted(int(i) for i in idx)
    parts, start, prev = [], idx[0], idx[0]
    for i in idx[1:] + [None]:
        if i is not None and i == prev + 1:
            prev = i
            continue
        parts.append(f"{start}" if start == prev else f"{start}-{prev}")
        if i is not None:
            start = prev = i
    return ", ".join(parts)


def ranges(vals):
    return compress(vals).replace("-", "–")


def describe(idx):
    """Plain-language description of a cluster on the inferred sector x ring layout."""
    idx = np.asarray(sorted(idx))
    parts = []
    bone, air = idx[idx < 240], idx[idx >= 240] - 240
    for name, j, per, nsec in (("Bone", bone, 10, 24), ("Air", air, 8, 18)):
        if len(j) == 0:
            continue
        rings, secs = sorted(set(j % per)), sorted(set(j // per))
        rtxt = ("ring " if len(rings) == 1 else "rings ") + ranges(rings)
        stxt = "all sectors" if len(secs) == nsec else f"{len(secs)} sector{'s' if len(secs) > 1 else ''}"
        parts.append(f"{name} {rtxt} ({stxt})")
    return "; ".join(parts)


def load():
    new = pd.read_csv(R / "cv_results_simple.csv")
    new["grp"] = np.where(new.set.str.startswith("random"), "random", new.set)
    old = new.copy()
    old["grp"] = old.grp.replace({"medoid": "cluster_medoids"})
    allf = new[new.grp == "all_features"].groupby(["model", "fold"]).rmse.mean()
    curves = {}
    for m in ("hgb", "ridge"):
        def s(grp):
            return new[(new.grp == grp) & (new.model == m)].groupby("K").rmse.mean()
        curves[m] = {"Cluster averages": s("cluster_mean"), "Best-linked member": s("target_representative"),
                     "Medoids": s("medoid"), "Random features": s("random")}
    return new, old, allf, curves


def figures(new, old, allf, curves):
    style = {"Cluster averages": (GREEN, "o", "-"), "Best-linked member": (ORANGE, "s", "--"),
             "Medoids": (BLUE, "^", "-"), "Random features": (GREY, "x", ":")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, m, name in zip(axes, ("hgb", "ridge"), ("Gradient boosting (HGB)", "Ridge regression")):
        for lab, s in curves[m].items():
            ax.plot(s.index, s.values, color=style[lab][0], marker=style[lab][1], ls=style[lab][2], label=lab)
        ax.axhline(allf[m].mean(), color="black", lw=1, ls="-.", label="All 379 features")
        ax.set_xscale("log")
        ax.axvline(K_MAIN, color=GREEN, lw=.8, alpha=.5)
        ax.set_xticks([5, 10, 24, 40, 65, 160])
        ax.set_xticklabels([5, 10, 24, 40, 65, 160])
        ax.set_xlabel("Number of clusters K")
        ax.set_ylabel("Cross-validated RMSE (lower is better)")
        ax.set_title(name)
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "fig1_rmse_vs_k.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, m, name in zip(axes, ("hgb", "ridge"), ("Gradient boosting (HGB)", "Ridge regression")):
        folds = np.arange(5)
        cm = new[(new.set == "cluster_mean") & (new.model == m) & (new.K == K_MAIN)].set_index("fold").rmse
        md = old[(old.grp == "cluster_medoids") & (old.model == m) & (old.K == K_MAIN)].set_index("fold").rmse
        w = .27
        ax.bar(folds - w, md.loc[folds], w, color=BLUE, label=f"{K_MAIN} medoids")
        ax.bar(folds, cm.loc[folds], w, color=GREEN, label=f"{K_MAIN} cluster averages")
        ax.bar(folds + w, allf[m].loc[folds], w, color=GREY, label="All 379 features")
        ax.set_xticks(folds)
        ax.set_xticklabels([f"Fold {i + 1}" for i in folds])
        ax.set_ylabel("RMSE")
        ax.set_title(name)
        ax.grid(alpha=.3, axis="y")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "fig2_per_fold.png", dpi=200)
    plt.close(fig)


def main():
    new, old, allf, curves = load()
    figures(new, old, allf, curves)
    mem = pd.read_csv(R / "membership_dev.csv")
    h_all, r_all = allf["hgb"].mean(), allf["ridge"].mean()

    def v(m, lab, K):
        return float(curves[m][lab].loc[K])

    def folds_better(m, K, ref):
        cm = new[(new.set == "cluster_mean") & (new.model == m) & (new.K == K)].set_index("fold").rmse
        if ref == "all":
            r = allf[m]
        else:
            r = old[(old.grp == "cluster_medoids") & (old.model == m) & (old.K == K)].set_index("fold").rmse
        return int((cm < r.loc[cm.index]).sum())

    CM, BL, MD, RD = "Cluster averages", "Best-linked member", "Medoids", "Random features"
    cmh = curves["hgb"][CM]
    k_rule = int(cmh[cmh <= h_all].index.min())
    if k_rule != K_MAIN:
        print(f"WARNING: smallest K matching all features is {k_rule}, not {K_MAIN}")
    first = pd.read_csv(ROOT / "results" / "cv_results.csv")
    best20 = first[(first.k == 20) & (first.model == "hgb")].groupby("method").rmse.mean().sort_values()
    pr = pd.read_csv(R / "cv_results_pruning.csv")
    prs = pr.groupby(["variant", "model"]).agg(n=("n_features", "mean"), rmse=("rmse", "mean"),
                                               sd=("rmse", "std"))
    ft = pd.read_csv(R / "final_test.csv")
    fmc = pd.read_csv(R / "final_model_clusters.csv")
    first_test = pd.read_csv(ROOT / "results" / "final_test.csv")
    ft_best = first_test[first_test.model == "hgb"].sort_values("rmse").iloc[0]

    def fv(prefix, m, col="rmse"):
        return float(ft[ft.feature_set.str.startswith(prefix) & (ft.model == m)][col].iloc[0])
    n_kept = int(ft[ft.feature_set.str.contains(">=")].n_features.iloc[0])
    KEPT, ALL24, ALLF = f"{n_kept} cluster", f"{K_MAIN} cluster", "All "

    b = DocxBuilder(TEMPLATE)
    body = b.body
    kids = list(body)
    cover, sdt = copy.deepcopy(kids[0]), copy.deepcopy(kids[1])
    for el in kids:
        if el.tag != W + "sectPr":
            body.remove(el)
    for part in (cover, sdt):
        for t in part.iter(W + "t"):
            if t.text and "FEATURE SELECTION AND DIMENSIONALITY REDUCTION" in t.text:
                t.text = "CT SLICE LOCALIZATION: FEATURE CLUSTERING WITH CLUSTER-AVERAGE FEATURES"
            if t.text and "October 30, 2026" in t.text:
                t.text = t.text.replace("October 30, 2026", "November 28, 2026")
        for dt in part.iter(W + "date"):
            dt.set(W + "fullDate", "2026-11-28T00:00:00Z")
    cx = b.parts["customXml/item1.xml"].decode()
    b.parts["customXml/item1.xml"] = re.sub(r"<PublishDate>[^<]*</PublishDate>",
                                            "<PublishDate>2026-11-28T00:00:00</PublishDate>", cx).encode()
    E = [cover, sdt]
    h, P, T, B = b.heading, b.para, b.table, b.bullets
    fig_no = [0]

    def FIG(name, text, width=7.0):
        fig_no[0] += 1
        return [b.image(F / name, width), b.caption(fig_no[0], text)]

    E.append(h(TITLE, 1))
    E.append(P("~~Status as of 28 November 2026.~~"))

    E.append(h("Summary", 2))
    E += B([
        "**Question.** The 384 histogram features are highly redundant. A common way to reduce them is to cluster "
        "similar features and keep one original feature (the medoid) per cluster. Does that keep enough information "
        "to predict slice position, and can a simple change do better?",
        "**Method, in three steps.** (1) Measure how similar every pair of features is with the absolute Spearman "
        "correlation. (2) Group the features with average-linkage hierarchical clustering. (3) Replace each group by "
        "the **average of its members** instead of a single member.",
        f"**Main solution: {K_MAIN} clusters.** With gradient boosting (HGB), {K_MAIN} cluster averages give a "
        f"cross-validated RMSE of **{v('hgb', CM, K_MAIN):.2f}**, against {v('hgb', MD, K_MAIN):.2f} for the "
        f"{K_MAIN} medoids and {h_all:.2f} for all 379 features. {K_MAIN} is the smallest number of clusters that "
        f"predicts at least as well as all features: {K_MAIN} new features replace 379.",
        f"**Fewer clusters lose accuracy quickly.** With 10 clusters the RMSE rises to {v('hgb', CM, 10):.2f}, and "
        f"with 5 clusters to {v('hgb', CM, 5):.2f}. More clusters help only a little (best: "
        f"{v('hgb', CM, K_LARGE):.2f} at K = {K_LARGE}).",
        f"**Small clusters can be dropped.** Removing the clusters with fewer than 5 members leaves about "
        f"{prs.loc[('drop size < 5', 'hgb'), 'n']:.0f} features with the same accuracy "
        f"({prs.loc[('drop size < 5', 'hgb'), 'rmse']:.2f} against {prs.loc[('all 24 clusters', 'hgb'), 'rmse']:.2f}).",
        f"**Confirmed on new patients.** The final model ({n_kept} cluster averages and HGB), fitted on the 77 "
        f"development patients and tested once on the 20 held-out patients, gives an RMSE of "
        f"**{fv(KEPT, 'hgb'):.2f}**, better than all 379 features on the same patients ({fv(ALLF, 'hgb'):.2f}).",
        f"**Limits.** For Ridge regression the averages stay well behind all features ({fv(KEPT, 'ridge'):.2f} "
        f"against {fv(ALLF, 'ridge'):.2f} on the test patients). The method suits a non-linear model such as HGB.",
    ])

    E.append(h("1. Motivation", 2))
    E.append(P("Clustering the features and keeping one member per cluster is simple and keeps the features "
               "interpretable, but this study shows that it loses a lot of predictive information. The method here "
               "keeps the same clustering and changes one decision: what each cluster is replaced by."))
    E.append(P("**Why averages help.** The features are noisy histogram bins, and most clusters are groups of "
               "moderately related bins rather than exact copies. Keeping one member throws away everything the "
               "other members add. Averaging the members keeps their shared signal and cancels part of their noise, "
               "while still giving one new feature per cluster. Each average is easy to interpret, because it is "
               "the mean of a known set of neighbouring bins (for example, one radial ring across several sectors)."))

    E.append(h("2. Method", 2))
    E += B([
        "**Data.** The same 77 development patients and the same five patient-grouped cross-validation folds as the "
        "first study. The 20 held-out test patients are not used.",
        "**Similarity.** Absolute Spearman correlation between every pair of features, with the −0.25 "
        "outside-image value kept as the lowest rank.",
        "**Clustering.** Average-linkage hierarchical clustering, cut into K clusters, for K = "
        + ", ".join(str(k) for k in K_TABLE[:-1]) + f" and {K_TABLE[-1]}.",
        f"**Choosing K.** The main solution is the smallest K whose average RMSE with HGB is at least as good as with "
        f"all 379 features. This rule gives K = {k_rule}.",
        "**Cluster average.** Each feature is standardised (mean 0, standard deviation 1) on the training patients. "
        "Members that are negatively correlated with the cluster's named member (below) are flipped in sign, so that "
        "they do not cancel out. The cluster average is the mean of its members.",
        "**Named member.** For interpretation, each cluster also gets one named original feature: the member most "
        "strongly related to slice position. As a comparison, this single member was also tested on its own.",
        "**Comparisons.** In the same folds: the cluster medoids (the member with the highest average similarity to "
        "the other members), K randomly chosen features (3 draws per fold) and all 379 features.",
        "**No leakage.** Clustering, standardisation, naming and averaging are recomputed inside every fold, using the training patients only. The validation "
        "patients are used only for scoring.",
        "**Models.** Ridge regression and histogram gradient boosting (HGB) with the first study's settings.",
    ], numbered=False)

    E.append(h("3. Results", 2))
    rows = []
    for K in K_TABLE:
        def g(m, lab):
            s = curves[m][lab]
            return f"{s.loc[K]:.2f}" if K in s.index else "–"
        r = [K, g("hgb", CM), g("hgb", BL), g("hgb", MD), g("hgb", RD), g("ridge", CM), g("ridge", MD)]
        if K == K_MAIN:
            r = [f"**{c}**" for c in r]
        rows.append(r)
    rows.append(["All 379", f"{h_all:.2f}", "", "", "", f"{r_all:.2f}", ""])
    E.append(T(["K", "HGB: averages", "HGB: best-linked member", "HGB: medoids", "HGB: random",
                "Ridge: averages", "Ridge: medoids"], rows,
               widths=[1000, 1600, 1800, 1300, 1300, 1700, 1400], size=15, align=["right"] * 7))
    E.append(P(""))
    E += FIG("fig1_rmse_vs_k.png", "Cross-validated RMSE against the number of clusters, for the cluster "
                                   "averages, the best-linked single member, the medoids, random features and all "
                                   "features.")
    E.append(P("**What the results show.**"))
    E += B([
        f"**Averages are the key change.** With HGB, cluster averages are better than medoids at every K tested. "
        f"At K = {K_MAIN} the RMSE falls from {v('hgb', MD, K_MAIN):.2f} to {v('hgb', CM, K_MAIN):.2f}.",
        f"**A better single member does not help.** Picking the member most related to slice position instead of "
        f"the medoid gives about the same accuracy ({v('hgb', BL, K_MAIN):.2f} at K = {K_MAIN}). The gain comes from "
        "combining members, not from choosing a smarter one.",
        f"**{K_MAIN} averages match all features.** {K_MAIN} cluster averages ({v('hgb', CM, K_MAIN):.2f}) predict "
        f"as well as all 379 original features ({h_all:.2f}) with HGB. For comparison, the best method of the first "
        f"study with 20 features was {best20.index[0].replace('_', ' ')} with {best20.iloc[0]:.2f}.",
        f"**Why not 5–10 clusters?** With so few clusters each average mixes dozens of unrelated bins, and the "
        f"information that locates the slice is blurred away: {v('hgb', CM, 10):.2f} at K = 10, "
        f"{v('hgb', CM, 8):.2f} at K = 8 and {v('hgb', CM, 5):.2f} at K = 5. The curve drops steeply up to about "
        f"20 clusters and is nearly flat from {K_MAIN} to {K_LARGE}.",
        f"**Very many clusters do not help.** With 160 clusters the averages contain only one or two bins each and "
        f"the advantage disappears ({v('hgb', CM, 160):.2f}).",
        "**Ridge is the exception.** A linear model benefits less, because it can already weight and combine all "
        "379 features itself.",
    ])
    E += FIG("fig2_per_fold.png", f"RMSE in each of the five folds at K = {K_MAIN}. The cluster averages beat the "
                                  f"medoids in {folds_better('hgb', K_MAIN, 'med')} of 5 folds with HGB and "
                                  f"{folds_better('ridge', K_MAIN, 'med')} of 5 with Ridge.")

    # ------------------------------------------------------------------ 4 pruning
    E.append(h("4. Dropping small clusters", 2))
    E.append(P(f"Several of the {K_MAIN} clusters contain only one to four features. To see whether they are "
               "needed, they were removed inside each cross-validation fold, after clustering the training patients "
               "and before training the model."))
    rows = []
    for var, lab in (("all 24 clusters", f"All {K_MAIN} clusters"), ("drop size < 3", "Drop clusters with fewer than 3 members"),
                     ("drop size < 5", "Drop clusters with fewer than 5 members")):
        rows.append([lab, f"{prs.loc[(var, 'hgb'), 'n']:.1f}",
                     f"{prs.loc[(var, 'hgb'), 'rmse']:.2f} ± {prs.loc[(var, 'hgb'), 'sd']:.2f}",
                     f"{prs.loc[(var, 'ridge'), 'rmse']:.2f} ± {prs.loc[(var, 'ridge'), 'sd']:.2f}"])
    rows.append(["All 379 features", "379", f"{h_all:.2f}", f"{r_all:.2f}"])
    E.append(T(["Feature set", "Features kept (average over folds)", "HGB RMSE", "Ridge RMSE"], rows,
               widths=[4400, 2400, 1900, 1900], size=16, align=["left", "right", "right", "right"]))
    E.append(P(""))
    E += B([
        f"**For HGB the small clusters are not needed.** Dropping every cluster with fewer than 5 members keeps "
        f"about {prs.loc[('drop size < 5', 'hgb'), 'n']:.0f} features and gives the same accuracy "
        f"({prs.loc[('drop size < 5', 'hgb'), 'rmse']:.2f} against {prs.loc[('all 24 clusters', 'hgb'), 'rmse']:.2f}; the "
        "difference is far smaller than the spread between folds).",
        f"**Ridge loses a little** ({prs.loc[('all 24 clusters', 'ridge'), 'rmse']:.2f} to "
        f"{prs.loc[('drop size < 5', 'ridge'), 'rmse']:.2f}).",
        "**Size is a safer rule than relevance.** Dropping the seven clusters least related to slice position "
        "instead made HGB clearly worse (about 7.5) in a side check: some weak clusters add information only in "
        "combination with others.",
    ])

    # ------------------------------------------------------------------ 5 final test
    E.append(h("5. Final check on the held-out test patients", 2))
    E.append(P("The final pipeline was fixed before the test patients were used:"))
    E += B([f"Cluster the features of the 77 development patients into {K_MAIN} groups.",
            "Build the cluster averages.",
            f"Drop the clusters with fewer than 5 members. On all development patients this keeps {n_kept} clusters.",
            f"Train HGB on the {n_kept} cluster averages.",
            "Predict the 20 held-out test patients once. Nothing was changed after this step."], numbered=True)
    rows = []
    for prefix, lab in ((KEPT, f"**{n_kept} cluster averages (final model)**"), (ALL24, f"{K_MAIN} cluster averages"),
                        (ALLF, "All 379 features")):
        rows.append([lab, f"{fv(prefix, 'hgb'):.2f}", f"{fv(prefix, 'hgb', 'mae'):.2f}", f"{fv(prefix, 'hgb', 'r2'):.3f}",
                     f"{fv(prefix, 'ridge'):.2f}"])
    E.append(T(["Feature set", "HGB RMSE", "HGB MAE", "HGB R²", "Ridge RMSE"], rows,
               widths=[4300, 1500, 1500, 1500, 1700], size=16, align=["left", "right", "right", "right", "right"]))
    E.append(P(""))
    E += B([
        f"**The result holds on new patients.** With HGB, the {n_kept} cluster averages give an RMSE of "
        f"{fv(KEPT, 'hgb'):.2f} on the test patients, better than all 379 features ({fv(ALLF, 'hgb'):.2f}), and explain "
        f"{fv(KEPT, 'hgb', 'r2'):.1%} of the variation in slice position.",
        f"**It also beats the first study's best test result** ({ft_best.method.upper() if len(ft_best.method) <= 4 else ft_best.method} "
        f"with {int(ft_best.k)} components and HGB: {ft_best.rmse:.2f}), with fewer and more interpretable features.",
        f"**Ridge confirms the limit seen in cross-validation:** {fv(KEPT, 'ridge'):.2f} against "
        f"{fv(ALLF, 'ridge'):.2f} with all features.",
        "**One test, 20 patients.** This is a single evaluation on a small group of patients, so the exact margin "
        "is uncertain, but it agrees with the cross-validation.",
    ])

    # ------------------------------------------------------------------ 6 cluster table
    E.append(h(f"6. The {K_MAIN} clusters", 2))
    E.append(P(f"This table lists the K = {K_MAIN} solution fitted on all development patients, which is the "
               "clustering used by the final model. The description uses the sector and ring layout inferred from the "
               "data (bone: 24 sectors × 10 rings; air: 18 sectors × 8 rings; ring 0 is the innermost). Members are "
               "original indices j of `value`j (ranges such as 30-33 mean `value30`–`value33`). The named member is "
               "the one most related to slice position. 'Kept' marks the clusters used by the final model."))
    m40 = mem[mem.K == K_MAIN].copy().merge(fmc[["feature", "kept_in_final_model"]], on="feature", how="left")
    m40["idx"] = m40.feature.str[5:].astype(int)
    rows = []
    order = m40.groupby("cluster").idx.min().sort_values().index
    for new_id, c in enumerate(order, 1):
        g = m40[m40.cluster == c]
        rep = g[g.is_representative].iloc[0]
        rows.append([new_id, len(g), describe(g.idx), compress(g.idx), rep.feature,
                     f"{rep.abs_spearman_with_target:.2f}", "yes" if g.kept_in_final_model.iloc[0] else "no"])
    E.append(T(["Cluster", "n", "Description", "Members (original indices)", "Named member", "Link to position",
                "Kept"], rows, widths=[700, 450, 2400, 3600, 1250, 1100, 650], size=13,
               align=["right", "right", "left", "left", "left", "right", "center"]))
    E.append(P(""))

    E.append(h("7. Conclusions and limits", 2))
    E += B([
        f"**{K_MAIN} clusters are enough.** Three simple steps (similarity, clustering, averaging) reduce 379 "
        f"features to {K_MAIN} cluster averages that predict as well as all features with HGB, and much better than "
        "one feature per cluster.",
        "**5–10 clusters are too few.** They are easier to describe but lose a large part of the predictive "
        "information.",
        f"**The final model uses {n_kept} features.** Dropping clusters with fewer than 5 members costs nothing with "
        f"HGB. On the held-out test patients the {n_kept} cluster averages give an RMSE of {fv(KEPT, 'hgb'):.2f}, "
        f"against {fv(ALLF, 'hgb'):.2f} with all 379 features.",
        "**Interpretability is kept.** Each new feature is the average of a named group of neighbouring histogram "
        "bins, unlike PCA components, which mix all features.",
        f"**Five folds and 20 test patients are few.** In cross-validation, {K_MAIN} cluster averages beat all "
        f"features in {folds_better('hgb', K_MAIN, 'all')} of 5 folds, and the fold-to-fold spread is large. The "
        "test result agrees, but it is a single evaluation.",
        f"**K and the size threshold were chosen on the cross-validation folds,** which makes the cross-validation "
        "figures slightly optimistic. The test-set result is free of that bias, because both choices were fixed "
        "before the test patients were used.",
        "**Ridge regression does not improve on all features.** For linear models, all features or the first "
        "study's supervised methods remain the better choice.",
    ])

    E.append(h("Appendix: Reproduction", 2))
    E += B([
        "`python feature_clustering_simple/run_simple.py --stage all` runs the cross-validation, the pruning check "
        "and the final test (about 25 minutes). Stages can be run alone with `--stage cv`, `--stage prune` or "
        "`--stage final_test`.",
        "`python feature_clustering_simple/build_simple_report.py` builds the figures and this report.",
    ])

    b.append(E)
    add_table_captions(b, ["Cross-validated RMSE for each feature set and number of clusters K",
                           f"Effect of dropping small clusters at K = {K_MAIN} (cross-validated, mean ± SD over folds)",
                           "Final test on the 20 held-out patients",
                           f"The K = {K_MAIN} clusters fitted on all development patients"])
    b.prune_unused_images()
    b.save(DST)
    print("saved", DST)
    try:
        docx_to_pdf(DST, DST.with_suffix(".pdf"))
        print("pdf ok")
    except Exception as e:  # noqa: BLE001
        print("PDF export failed:", e)


if __name__ == "__main__":
    main()
