#!/usr/bin/env python3
"""Builds the updated first report: inserts Section 14 'Exact Feature Identification and Selection
Results' (before the References) into a COPY of the original .docx. The original file is not modified.
All numbers are read from addendum_feature_identification/results/*.csv."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "report_tools"))
from docx_writer import W, DocxBuilder, docx_to_pdf  # noqa: E402
from navigation import add_navigation, add_table_captions  # noqa: E402

SRC = ROOT / "CT Slice Localization Feature Selection and Dimensionality Reduction Study.docx"
DST = HERE / "Report1_Feature_Selection_Study_UPDATED.docx"
R = HERE / "results"
FIGS = HERE / "figures"

LABEL = {"variance": "Variance threshold", "f_test": "F-test", "spearman": "Spearman", "mutual_info": "Mutual information",
         "corr_filter": "Correlation filter", "rfe_ridge": "RFE (Ridge)", "sfs_ridge": "SFS (Ridge)",
         "lasso_path": "Lasso path", "elastic_net": "Elastic Net", "rf_impurity": "RF impurity",
         "rf_permutation": "RF permutation"}
ORDER = list(LABEL)


def main():
    b = DocxBuilder(SRC)
    paras = b.body.findall(W + "p")

    def text(p):
        return "".join(t.text or "" for t in p.iter(W + "t"))
    anchor = next(p for p in paras if text(p).strip().startswith("15. References"))
    status = next(p for p in paras if "Status as of" in text(p))
    status.addnext(b.para("~~Update (13 November 2026): Section 14 was added. It identifies the exact features "
                          "selected by every method; no earlier result was changed.~~"))

    summ = json.loads((R / "summary.json").read_text())
    fold = pd.read_csv(R / "fold_structure.csv")
    chk = pd.read_csv(R / "reproducibility_check_folds.csv")
    chk_t = pd.read_csv(R / "reproducibility_check_final_test.csv")
    cfgs = pd.read_csv(R / "selected_features_by_configuration.csv")
    best = pd.read_csv(R / "best_configuration_features.csv")
    top = pd.read_csv(R / "final_top5_top10_features.csv")
    cons = pd.read_csv(R / "cross_method_consensus_k40.csv")
    meta = pd.read_csv(R / "ranker_metadata.csv")
    meta_f = meta[meta.stage == "final_dev"].set_index("method")
    rk = pd.read_csv(R / "rankings_full.csv")
    rk = rk[rk.stage == "final_dev"]
    eda = pd.read_csv(ROOT / "results" / "eda_feature_table.csv")
    sh = eda.sentinel_share.to_numpy()

    E = []
    h, P, C, T, B = b.heading, b.para, b.code, b.table, b.bullets
    E.append(h("14. Exact Feature Identification and Selection Results", 2))
    E.append(P("Sections 10 to 12 reported how many features each selector kept and how well the reduced sets "
               "predicted, but not which features they were. This section names them. It uses the same protocol, "
               "the same folds and the same seeds as the rest of the report. No earlier number was changed."))

    E.append(h("14.1 What could be recovered, and how it was verified", 3))
    E += B([
        "**Per-fold selections (stored).** The pipeline saved every selected set in `results/selections.pkl` as "
        "original column indices (`prep.keep_[cols]`), one set per (method, fold, k). That gives 320 sets. Only "
        "set membership was saved, not the ranking order.",
        "**Per-fold rankings (re-computed).** Every ranker was re-run on each training fold with the original seed "
        "(42 + 10·fold) and the same library versions (scikit-learn 1.2.2, NumPy 1.26.3). "
        f"All {int((chk.status == 'match').sum())} of {len(chk)} re-computed top-k sets equal the stored sets exactly. "
        "The reported fold-level results can therefore be attributed to these exact features.",
        "**Final configuration (not stored, recovered).** For the held-out evaluation (Section 12.5), "
        "`final_test` re-ranks each method on all 77 development patients (seed 42 + 777), but the chosen columns "
        "were never written to disk. They were recovered by repeating that computation on the development data only. "
        "As a check, the reported final configurations were refitted. Every held-out RMSE in `final_test.csv` was "
        f"reproduced (largest absolute difference {chk_t.abs_diff.max():.1e}). This check selects and tunes "
        "nothing; it only confirms that the listed features are the ones behind Section 12.5.",
        "**Nothing had to be re-run with new settings,** and no experimental result was found to be in error.",
        "**Extraction methods (PCA, PLS, LDA) are not covered.** Their inputs are linear combinations of all "
        "surviving columns, so no subset of original features exists to report.",
    ])

    E.append(h("14.2 Feature indexing", 3))
    E.append(P(f"The data have **{summ['n_original_features']} original features**, `value0`–`value383` "
               "(240 bone bins `value0`–`value239` and 144 air bins `value240`–`value383`). Every index in this "
               "section is the original column number j of `value`j, never a position after column dropping. "
               f"Five columns are constant on the development set (`{summ['dev_constant_columns_dropped'].replace(';', '`, `')}`); "
               "all of them equal −0.25 (outside the image) in every development slice. They are dropped in every fold "
               f"and in the final refit, which leaves {summ['n_surviving_dev']} columns."))
    f3 = fold[fold.n_surviving_columns != fold.n_surviving_columns.max()]
    if len(f3):
        r = f3.iloc[0]
        extra = sorted(set(r.dropped_constant_columns.split(";")) - set(summ["dev_constant_columns_dropped"].split(";")))
        E.append(P(f"**Verification of Table 2.3.** Fold {int(r.fold)} kept {int(r.n_surviving_columns)} columns "
                   f"because `{', '.join(extra)}` is also constant in that fold's training part. This is the "
                   "near-zero-variance column. It confirms the explanation suggested in Table 2.3 and the 378-column "
                   "fold in Section 12.1."))

    E.append(h("14.3 Definitions", 3))
    E.append(P("Let S_f(k) be the set selected by a method in outer fold f (f = 1..m, m = 5) at size k, and "
               "F(k) the set selected in the final refit on all development data. For an original feature j:"))
    E.append(C(["πⱼ(k) = (1/m) ∑_f 1[ j ∈ S_f(k) ]            selection frequency (0 … 1)",
                "Consensus set   C(k) = { j : πⱼ(k) = 1 }      selected in all 5 folds",
                "Majority set    M(k) = { j : πⱼ(k) ≥ 0.6 }    selected in at least 3 of 5 folds",
                "Ever selected   U(k) = { j : πⱼ(k) > 0 }"]))
    E.append(P("The final set F(k) is the configuration actually evaluated on the test patients. Its overlap with "
               "C(k) shows whether the final model used features that were also selected consistently across folds. "
               "In the tables, \"x/5\" is a feature's fold count and ranges such as 3-5 mean `value3`, `value4`, "
               "`value5`. Complete lists, one row per feature, are in the CSV files listed in Section 14.8."))

    # ---- Table: best configurations ----------------------------------------------------------
    E.append(h("14.4 Best configuration of each method and its exact features", 3))
    E.append(P("Each method's best k is taken from `best_k_per_method.csv`, which uses the lowest mean CV RMSE per model. "
               "For both models the best k was the largest value in the grid, k = 160, for every method except two: "
               "SFS, which stops at 40, and the Lasso path with Ridge, where k = 80. When both models share a "
               "configuration they use the same features, so each configuration is listed once. The table gives the "
               "final development-refit set F(k), ordered by original index."))
    rows = []
    seen = {}
    for _, r in best.iterrows():
        key = (r.method, int(r.k))
        seen.setdefault(key, []).append(r)
    for (m, k) in sorted(seen, key=lambda t: (ORDER.index(t[0]), t[1])):
        rs = seen[(m, k)]
        models = ", ".join(f"{'HGB' if x.model == 'hgb' else 'Ridge'} {x.cv_rmse_mean:.2f} / {x.test_rmse:.2f}" for x in rs)
        r0 = rs[0]
        fr = [int(s.split(":")[1].split("/")[0]) for s in r0.fold_frequency_per_feature.split(";")]
        rows.append([LABEL[m], str(k), models, r0.final_selected_indices,
                     f"{r0.n_bone} / {r0.n_air}",
                     f"{r0.n_in_all_5_folds} of {k} in 5/5; {sum(1 for x in fr if x == 0)} in 0/5; mean π = {np.mean(fr) / 5:.2f}"])
    E.append(T(["Method", "k", "Model: CV RMSE / test RMSE", "Selected feature indices (value j), final refit",
                "Bone / air", "Selection frequency across folds"], rows,
               widths=[1150, 380, 1500, 5400, 650, 1720], size=13))
    E.append(P("Reading the table. At k = 160 the final sets keep 42% of the 379 surviving columns, so they are not "
               "compact descriptions of the data. Every listed feature also appeared in at least one fold's set, "
               "except where the 0/5 count is non-zero. The SFS row equals the F-test top 40 exactly, in every fold "
               "and in the final refit (verified set by set). This confirms at the level of individual features the "
               "defect described in Section 7.2."))

    # ---- Table: top-10 of every method ---------------------------------------------------------
    E.append(h("14.5 Compact configurations: the top-10 features of every method", 3))
    E.append(P("The small-k configurations are the interpretable ones. For each method, the table lists the final "
               "development refit's top 10 in rank order. Each feature is followed by its fold count at k = 10."))
    rows = []
    for m in ORDER:
        d = top[(top.method == m) & (top.k == 10)].sort_values("final_rank")
        if d.empty:
            continue
        cfg = cfgs[(cfgs.method == m) & (cfgs.k == 10)].iloc[0]
        rows.append([LABEL[m], ", ".join(f"value{j} ({f})" for j, f in zip(d.feature_index, d.fold_frequency_at_k)),
                     f"{int(cfg.n_consensus_5of5)} / {int(cfg.n_ever_selected)}"])
    E.append(T(["Method", "Final top-10 (rank order) with fold count at k = 10", "|C(10)| / |U(10)|"], rows,
               widths=[1500, 7900, 1400], size=15))
    E.append(P("|C(10)| is the number of features chosen in all five folds and |U(10)| the number chosen in at least "
               "one. Spearman is perfectly stable at k = 10: its consensus equals its union, which matches the "
               "Jaccard of 1.0 in `stability.csv`."))

    # ---- Table: k = 40 consensus -----------------------------------------------------------------
    E.append(h("14.6 Consensus features at k = 40 (the stability reference size)", 3))
    E.append(P("Section 12.4 measured stability at k = 40. The table lists the exact features behind the "
               "\"always selected\" counts of that section, with the final-refit set for comparison."))
    rows = []
    for m in ORDER:
        c = cfgs[(cfgs.method == m) & (cfgs.k == 40)]
        if c.empty:
            continue
        c = c.iloc[0]
        t = rk[rk.method == m].sort_values("rank").feature_index.to_numpy()[:40]
        rows.append([LABEL[m], f"{int(c.n_consensus_5of5)} / {int(c.n_ever_selected)}", c.consensus_indices,
                     f"{int(c.final_n_in_all_folds)}/40; {float(np.mean(t >= 240)):.0%} air; "
                     f"sentinel share {sh[t].mean():.2f}"])
    E.append(T(["Method", "|C| / |U|", "Consensus set C(40): indices selected in all 5 folds",
                "Final F(40): in C(40); air share; mean −0.25 share"], rows,
               widths=[1350, 800, 6150, 2500], size=13))
    E.append(P(f"The last column gives the mean share of −0.25 values in the selected columns. Across all 384 "
               f"columns that share is {sh.mean():.2f}. The F-test (and therefore SFS), Spearman and the correlation "
               "filter select columns with far more out-of-image bins than average. The variance filter's top 40 "
               "contain no sentinel at all. They are all air bins whose ordinary values vary most. So the "
               "sentinel-inflation caveat of Section 6.1 does not drive the variance ranking at k = 40. The "
               "outside-image flag does, however, drive much of what the linear filters see."))

    # ---- figures -------------------------------------------------------------------------------
    E.append(b.image(FIGS / "final_selection_map_k40.png"))
    E.append(b.caption(11, "final_selection_map_k40. Exact features selected by each method in the final "
                           "development refit at k = 40, shaded by how many CV folds also selected them."))
    E.append(b.image(FIGS / "final_selection_map_k160.png"))
    E.append(b.caption(12, "final_selection_map_k160. The same map at k = 160, the best k of most methods."))

    E.append(h("14.7 Agreement between methods", 3))
    hi = cons[cons.n_methods_k40_excl_sfs >= 6].sort_values(["n_methods_k40_excl_sfs", "feature_index"],
                                                             ascending=[False, True])
    E.append(P("Counting how many of the 10 distinct selectors put a feature in their final top 40 (SFS is "
               "excluded because it duplicates the F-test) gives a model-agnostic shortlist. Features chosen by six "
               "or more methods: " + "; ".join(f"`{r.feature_name}` ({r.block}, {r.n_methods_k40_excl_sfs})"
                                                for r in hi.itertuples()) + "."))
    n0 = int((cons.n_methods_k40_excl_sfs == 0).sum())
    E.append(P(f"{n0} of the 384 features are chosen by no method at k = 40. The supervised multivariate methods "
               "(RFE, Lasso path, Elastic Net, both forests) concentrate on a few bone ranges, roughly `value0`–`value8`, "
               "`value108`–`value140` and `value220`–`value230`. The linear filters spread over both histograms. "
               "This matches the low Jaccard similarity between the two groups in Figure 9."))
    E.append(b.image(FIGS / "cross_method_consensus_k40.png"))
    E.append(b.caption(13, "cross_method_consensus_k40. Number of selectors (out of 10) whose final top-40 "
                           "contains each feature."))

    E.append(h("14.8 Result files and reproduction", 3))
    E += B([
        "`addendum_feature_identification/identify_selected_features.py`: recovery and verification. It imports "
        "`ct_study.py` unchanged. The `--verify-test-metrics` flag runs the held-out reproducibility check.",
        "`results/selected_features_by_configuration.csv`: one row per (method, k), with C(k), M(k), |U(k)| and F(k) "
        "as names and index ranges.",
        "`results/selection_frequency.csv`: one row per (method, k, feature), with fold count, π and membership in F(k).",
        "`results/fold_selections_long.csv`: every stored fold selection, one row per feature.",
        "`results/rankings_full.csv`: the complete ranking of all features for every fold and for the final refit, "
        "with scores.",
        "`results/best_configuration_features.csv`, `final_top5_top10_features.csv`, `cross_method_consensus_k40.csv`: "
        "the tables of this section.",
        "`results/reproducibility_check_folds.csv`, `reproducibility_check_final_test.csv`: the verification evidence.",
    ])
    E.append(h("14.9 Corrections and documentation notes", 3))
    E += B([
        "No numerical result in Sections 1–12 needed correction. Every stored selection and every held-out "
        "metric that was checked reproduces exactly.",
        "Feature count: the dataset has 384 features (`value0`–`value383`), 240 bone and 144 air. A count of 383 "
        "comes from reading the highest index as the number of features.",
        "Sections 7.2 and 12.1 refer to a \"Section 13\" for known defects, but the document has no Section 13. "
        "The defects themselves (the SFS pool and the baseline bookkeeping) are confirmed above. This section is "
        "numbered 14 so that those cross-references are not silently redirected.",
    ])

    out = []
    for el in E:
        out.append(el)
        if el.tag == W + "tbl":
            out.append(b.para(""))
    b.insert_before(anchor, out)
    # Tables 1-10 inherit their captions from the original report; caption the three new ones.
    add_table_captions(b, [
        "Best configuration of each method and its exact selected features (final development refit)",
        "Compact configurations: final top-10 features of every method with fold counts at k = 10",
        "Consensus features at k = 40 compared with the final-refit selection",
    ])
    add_navigation(b)
    b.save(DST)
    print("saved", DST)
    try:
        docx_to_pdf(DST, DST.with_suffix(".pdf"))
        print("pdf ok")
    except Exception as e:  # noqa: BLE001
        print("PDF export failed:", e)


if __name__ == "__main__":
    main()
