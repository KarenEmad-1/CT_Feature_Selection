#!/usr/bin/env python3
"""
Addendum to the first study: exact identification of the selected features
=========================================================================
Recovers, for every feature-selection method of `ct_study.py`, the exact original
features (value0..value383) that were selected:

  1. per outer CV fold and per k        -> read from results/selections.pkl (stored by the
                                           original run; sets of ORIGINAL column indices)
  2. full per-fold rankings             -> re-computed by re-running each ranker on the same
                                           training fold with the same seed, then CHECKED
                                           against selections.pkl (must match exactly)
  3. the final dev-refit configuration  -> `ct_study.final_test` re-ranks every method on the
                                           whole development set (seed + 777) but never saved
                                           the selected columns. They are recovered here by the
                                           identical computation on the development set only.
  4. optional (--verify-test-metrics)   -> refits the reported final configurations and checks
                                           that the held-out metrics reproduce results/final_test.csv
                                           to numerical precision. This is a reproducibility check
                                           only: it does not select, tune or change anything.

The original pipeline (ct_study.py) is imported, never modified. Nothing in results/ is overwritten.

Usage:
  python addendum_feature_identification/identify_selected_features.py
  python addendum_feature_identification/identify_selected_features.py --verify-test-metrics
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import ct_study as cs  # noqa: E402  (original pipeline, imported unchanged)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = HERE / "results"
FIG = HERE / "figures"
N_FEAT = len(cs.FEATURES)          # 384 = value0..value383

METHOD_LABEL = {
    "variance": "Variance threshold", "f_test": "F-test", "spearman": "Spearman correlation",
    "mutual_info": "Mutual information", "corr_filter": "Correlation filter",
    "rfe_ridge": "RFE (Ridge)", "sfs_ridge": "SFS (Ridge)", "lasso_path": "Lasso path",
    "elastic_net": "Elastic Net", "rf_impurity": "RF impurity importance",
    "rf_permutation": "RF permutation importance",
}


def block(j: int) -> str:
    return "bone" if j < cs.N_BONE else "air"


def compress(idx) -> str:
    """[1,2,3,7,9,10] -> '1-3, 7, 9-10' (indices sorted ascending)."""
    idx = sorted(int(i) for i in idx)
    if not idx:
        return ""
    parts, start, prev = [], idx[0], idx[0]
    for i in idx[1:] + [None]:
        if i is not None and i == prev + 1:
            prev = i
            continue
        parts.append(f"{start}" if start == prev else f"{start}-{prev}")
        if i is not None:
            start = prev = i
    return ", ".join(parts)


def names(idx) -> str:
    return ";".join(f"value{int(i)}" for i in sorted(idx))


def corr_filter_kept_count(ctx) -> int:
    """Re-traces score_corr_filter to report how many features passed the |r|<threshold rule.
    Uses an identically seeded rng, so the row subsample is the one the original ranker used."""
    c = ctx
    n = c.X.shape[0]
    idx = c.rng.choice(n, min(n, c.cfg.corr_rows), replace=False)
    C = np.nan_to_num(np.abs(np.corrcoef(c.X[idx], rowvar=False)))
    rel = cs._abs_pearson(c)
    kept = []
    for f in np.argsort(-rel, kind="stable"):
        if not kept or C[f, kept].max() < c.cfg.corr_threshold:
            kept.append(f)
    return len(kept)


def rank_all(Xtr, ytr, gtr, prep, cfg, seed, tag, rows, meta):
    """Run every ranker exactly as ct_study does and store the full ranking in ORIGINAL indices."""
    out = {}
    for method in cfg.selectors:
        _, fn = cs.RANKERS[method]
        ctx = cs.make_ctx(Xtr, ytr, gtr, prep, cfg, seed)
        t0 = time.perf_counter()
        scores, n_valid = fn(ctx)
        dt = time.perf_counter() - t0
        order = np.argsort(-scores, kind="stable")
        orig = prep.keep_[order]
        out[method] = (orig, n_valid)
        extra = {}
        if method == "corr_filter":
            extra["n_passing_threshold"] = corr_filter_kept_count(cs.make_ctx(Xtr, ytr, gtr, prep, cfg, seed))
        meta.append({"stage": tag, "method": method, "n_ranked": len(order),
                     "n_valid": n_valid if n_valid is not None else len(order),
                     "seconds": round(dt, 2), **extra})
        for r, (j, s) in enumerate(zip(orig, scores[order])):
            rows.append({"stage": tag, "method": method, "rank": r + 1, "feature_index": int(j),
                         "feature_name": f"value{int(j)}", "block": block(int(j)), "score": float(s),
                         "valid_rank": bool(n_valid is None or r < n_valid)})
        cs.log(f"  [{tag}] {method:<15} {dt:6.1f}s  n_valid={n_valid}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-test-metrics", action="store_true",
                    help="refit the reported final configurations and compare with results/final_test.csv")
    ap.add_argument("--figures-only", action="store_true", help="redraw figures from the saved CSV files")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if a.figures_only:
        return figures_from_files()

    cfg = cs.Config()
    cfg.cache_path = str(ROOT / "data" / "ct_slices.parquet")
    cfg.data_path = str(ROOT / "slice_localization_data.xlsx")
    env = json.loads((ROOT / "results" / "environment_and_split.json").read_text())
    # the original run's configuration is the source of truth
    for key, val in env["config"].items():
        if key not in ("data_path", "cache_path", "out_dir", "fig_dir"):
            setattr(cfg, key, tuple(val) if isinstance(val, list) else val)
    np.random.seed(cfg.seed)

    full = cs.load_data(cfg)
    dev, test = cs.split_dev_test(full, cfg)
    assert sorted(map(int, dev[cs.GROUP].unique())) == env["dev_patients"], "dev split differs from the original"
    assert sorted(map(int, test[cs.GROUP].unique())) == env["test_patients"], "test split differs from the original"
    dev = dev.iloc[::cfg.row_stride].reset_index(drop=True)
    X, y, g = cs.to_arrays(dev)

    with open(ROOT / "results" / "selections.pkl", "rb") as fh:
        stored = pickle.load(fh)

    # ---- 1. stored fold selections (long format) ---------------------------------------------
    long = [{"method": m, "k": k, "repeat": r, "fold": f, "feature_index": j,
             "feature_name": f"value{j}", "block": block(j)}
            for (m, r, f, k), s in stored.items() for j in sorted(s)]
    long = pd.DataFrame(long).sort_values(["method", "k", "fold", "feature_index"])
    long.to_csv(OUT / "fold_selections_long.csv", index=False)

    # ---- 2. re-run rankers per fold and verify -----------------------------------------------
    rank_rows, meta, checks = [], [], []
    folds = [(rep, f, tr, va) for rep in range(cfg.n_repeats)
             for f, (tr, va) in enumerate(cs.grouped_folds(g, cfg.n_folds, cfg.seed + rep))]
    fold_info = []
    for rep, f, tr, va in folds:
        prep = cs.Prep().fit(X[tr])
        Xtr = prep.transform(X[tr])
        dropped = sorted(set(range(N_FEAT)) - set(prep.keep_.tolist()))
        fold_info.append({"repeat": rep, "fold": f, "n_train_rows": len(tr), "n_val_rows": len(va),
                          "n_train_patients": len(np.unique(g[tr])), "n_val_patients": len(np.unique(g[va])),
                          "n_surviving_columns": len(prep.keep_), "dropped_constant_columns": names(dropped)})
        cs.log(f"fold {f}: {len(prep.keep_)} surviving columns; dropped {dropped}")
        ranked = rank_all(Xtr, y[tr], g[tr], prep, cfg, cfg.seed + 1000 * rep + 10 * f, f"fold{f}", rank_rows, meta)
        p = Xtr.shape[1]
        for method, (orig, n_valid) in ranked.items():
            for k in cfg.k_grid:
                if k >= p or (n_valid is not None and k > n_valid):
                    if (method, rep, f, k) in stored:
                        checks.append({"method": method, "fold": f, "k": k, "status": "stored-but-not-evaluable"})
                    continue
                key = (method, rep, f, k)
                rerun = frozenset(orig[:k].tolist())
                st = stored.get(key)
                checks.append({"method": method, "fold": f, "k": k,
                               "status": "match" if st == rerun else ("missing" if st is None else "MISMATCH"),
                               "n_symmetric_difference": None if st is None else len(st ^ rerun)})
    pd.DataFrame(fold_info).to_csv(OUT / "fold_structure.csv", index=False)
    checks = pd.DataFrame(checks)
    checks.to_csv(OUT / "reproducibility_check_folds.csv", index=False)
    cs.log(f"fold reproducibility: {checks.status.value_counts().to_dict()}")

    # ---- 3. final dev-refit rankings (as in ct_study.final_test, development data only) -------
    prep = cs.Prep().fit(X)
    Xd = prep.transform(X)
    final = rank_all(Xd, y, g, prep, cfg, cfg.seed + 777, "final_dev", rank_rows, meta)
    dropped_dev = sorted(set(range(N_FEAT)) - set(prep.keep_.tolist()))
    pd.DataFrame(rank_rows).to_csv(OUT / "rankings_full.csv", index=False)
    pd.DataFrame(meta).to_csv(OUT / "ranker_metadata.csv", index=False)

    # ---- 4. per (method, k): frequencies, consensus and final sets ----------------------------
    sets_by = {}
    for (m, r, f, k), s in stored.items():
        sets_by.setdefault((m, k), []).append(s)
    freq_rows, cfg_rows = [], []
    for (m, k), sets in sorted(sets_by.items()):
        cnt = pd.Series([j for s in sets for j in s]).value_counts()
        nset = len(sets)
        orig, n_valid = final[m]
        fin = set(orig[:k].tolist()) if (n_valid is None or k <= n_valid) and k < len(orig) else None
        for j, c in cnt.items():
            freq_rows.append({"method": m, "k": k, "feature_index": int(j), "feature_name": f"value{int(j)}",
                              "block": block(int(j)), "n_folds_selected": int(c), "n_folds": nset,
                              "frequency": c / nset, "in_final_dev_set": None if fin is None else int(j) in fin})
        cons = sorted(cnt[cnt == nset].index.tolist())
        maj = sorted(cnt[cnt / nset >= 0.6].index.tolist())
        row = {"method": m, "method_label": METHOD_LABEL[m], "k": k, "n_folds": nset,
               "n_consensus_5of5": len(cons), "n_majority_ge3of5": len(maj), "n_ever_selected": len(cnt),
               "consensus_indices": compress(cons), "consensus_names": names(cons),
               "majority_indices": compress(maj)}
        if fin is not None:
            ff = [cnt.get(j, 0) for j in sorted(fin)]
            row.update({"final_dev_indices": compress(fin), "final_dev_names": names(fin),
                        "final_n_bone": sum(j < cs.N_BONE for j in fin), "final_n_air": sum(j >= cs.N_BONE for j in fin),
                        "final_mean_fold_frequency": float(np.mean(ff)) / nset,
                        "final_n_in_all_folds": int(sum(c == nset for c in ff)),
                        "final_n_in_no_fold": int(sum(c == 0 for c in ff)),
                        "final_jaccard_vs_consensus": len(fin & set(cons)) / len(fin | set(cons)) if cons else 0.0})
        cfg_rows.append(row)
    pd.DataFrame(freq_rows).sort_values(["method", "k", "n_folds_selected", "feature_index"],
                                        ascending=[True, True, False, True]).to_csv(OUT / "selection_frequency.csv", index=False)
    cfg_df = pd.DataFrame(cfg_rows)
    cfg_df.to_csv(OUT / "selected_features_by_configuration.csv", index=False)

    # ---- 5. best configurations (CV) with their exact features --------------------------------
    best = pd.read_csv(ROOT / "results" / "best_k_per_method.csv")
    ft = pd.read_csv(ROOT / "results" / "final_test.csv")
    best = best[best.kind == "selection"]
    brow = []
    for _, r in best.iterrows():
        m, k = r.method, int(r.k)
        orig, _ = final[m]
        fin = orig[:k]
        cnt = pd.Series([j for s in sets_by[(m, k)] for j in s]).value_counts()
        t = ft[(ft.method == m) & (ft.model == r.model) & (ft.k == k)]
        brow.append({"model": r.model, "method": m, "method_label": METHOD_LABEL[m], "k": k,
                     "cv_rmse_mean": r.rmse_mean, "cv_rmse_std": r.rmse_std,
                     "test_rmse": float(t.rmse.iloc[0]) if len(t) else np.nan,
                     "final_selected_indices_ranked": " ".join(map(str, fin.tolist())),
                     "final_selected_indices": compress(fin), "final_selected_names": names(fin),
                     "n_bone": int((fin < cs.N_BONE).sum()), "n_air": int((fin >= cs.N_BONE).sum()),
                     "fold_frequency_per_feature": ";".join(f"value{j}:{int(cnt.get(j, 0))}/5" for j in sorted(fin)),
                     "n_in_all_5_folds": int(sum(cnt.get(j, 0) == 5 for j in fin)),
                     "n_in_0_folds": int(sum(cnt.get(j, 0) == 0 for j in fin))})
    best_df = pd.DataFrame(brow).sort_values(["model", "cv_rmse_mean"])
    best_df.to_csv(OUT / "best_configuration_features.csv", index=False)

    # ---- 6. top-10 lists with frequencies (compact, for the report) ---------------------------
    top_rows = []
    for m in cfg.selectors:
        orig, n_valid = final[m]
        for k in (5, 10):
            if (m, k) not in sets_by:
                continue
            cnt = pd.Series([j for s in sets_by[(m, k)] for j in s]).value_counts()
            for r, j in enumerate(orig[:k]):
                top_rows.append({"method": m, "k": k, "final_rank": r + 1, "feature_index": int(j),
                                 "feature_name": f"value{int(j)}", "block": block(int(j)),
                                 "fold_frequency_at_k": f"{int(cnt.get(j, 0))}/5"})
    pd.DataFrame(top_rows).to_csv(OUT / "final_top5_top10_features.csv", index=False)

    # ---- 7. cross-method consensus at k = 40 (final dev sets) ---------------------------------
    k40 = {m: set(final[m][0][:40].tolist()) for m in cfg.selectors}
    cons = pd.DataFrame({"feature_index": range(N_FEAT)})
    cons["feature_name"] = [f"value{j}" for j in range(N_FEAT)]
    cons["block"] = [block(j) for j in range(N_FEAT)]
    for m in cfg.selectors:
        cons[m] = cons.feature_index.isin(k40[m]).astype(int)
    indep = [m for m in cfg.selectors if m != "sfs_ridge"]  # SFS at k=40 == F-test top-40 (known defect)
    cons["n_methods_k40_excl_sfs"] = cons[indep].sum(1)
    cons.sort_values(["n_methods_k40_excl_sfs", "feature_index"], ascending=[False, True]).to_csv(
        OUT / "cross_method_consensus_k40.csv", index=False)

    summary = {"n_original_features": N_FEAT, "dev_constant_columns_dropped": names(dropped_dev),
               "n_surviving_dev": int(len(prep.keep_)),
               "fold_check": checks.status.value_counts().to_dict(),
               "sfs_k40_equals_ftest_k40_in_every_fold": all(
                   stored[("sfs_ridge", 0, f, 40)] == stored[("f_test", 0, f, 40)] for f in range(cfg.n_folds)),
               "sfs_k40_equals_ftest_k40_final": k40["sfs_ridge"] == k40["f_test"],
               "f_test_vs_pearson_note": "F-test order equals |Pearson| order (strictly monotone transform)"}

    # ---- 8. optional: verify the final configurations reproduce final_test.csv ---------------
    if a.verify_test_metrics:
        Xt, yt, _ = cs.to_arrays(test)
        Xte = prep.transform(Xt)
        vr = []
        for _, r in best.iterrows():
            m, k = r.method, int(r.k)
            cols = np.searchsorted(prep.keep_, final[m][0][:k])
            res = cs.evaluate(r.model, Xd[:, cols], y, g, Xte[:, cols], yt, cfg)
            t = ft[(ft.method == m) & (ft.model == r.model) & (ft.k == k)]
            vr.append({"model": r.model, "method": m, "k": k, "rmse_reported": float(t.rmse.iloc[0]),
                       "rmse_recomputed": res["rmse"], "abs_diff": abs(float(t.rmse.iloc[0]) - res["rmse"])})
            cs.log(f"  verify {r.model}/{m}/{k}: reported {float(t.rmse.iloc[0]):.6f} recomputed {res['rmse']:.6f}")
        vr = pd.DataFrame(vr)
        vr.to_csv(OUT / "reproducibility_check_final_test.csv", index=False)
        summary["final_test_max_abs_rmse_diff"] = float(vr.abs_diff.max())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    make_figures(cfg, final, sets_by, best_df, cons)
    cs.log(f"done -> {OUT}")


def figures_from_files():
    cfg = cs.Config()
    rk = pd.read_csv(OUT / "rankings_full.csv")
    rk = rk[rk.stage == "final_dev"]
    meta = pd.read_csv(OUT / "ranker_metadata.csv")
    meta = meta[meta.stage == "final_dev"].set_index("method")
    final = {m: (d.sort_values("rank").feature_index.to_numpy(),
                 None if meta.loc[m, "n_valid"] == meta.loc[m, "n_ranked"] else int(meta.loc[m, "n_valid"]))
             for m, d in rk.groupby("method")}
    with open(ROOT / "results" / "selections.pkl", "rb") as fh:
        stored = pickle.load(fh)
    sets_by = {}
    for (m, r, f, k), s in stored.items():
        sets_by.setdefault((m, k), []).append(s)
    cons = pd.read_csv(OUT / "cross_method_consensus_k40.csv")
    make_figures(cfg, final, sets_by, None, cons)


def make_figures(cfg, final, sets_by, best_df, cons):
    methods = list(cfg.selectors)
    labels = [METHOD_LABEL[m] for m in methods]
    # Fig A: final dev-refit selected sets at k = 40, coloured by fold frequency at k = 40
    for k, fname in ((40, "final_selection_map_k40.png"), (160, "final_selection_map_k160.png")):
        M = np.full((len(methods), N_FEAT), np.nan)
        ok = []
        for i, m in enumerate(methods):
            orig, n_valid = final[m]
            if (m, k) not in sets_by:
                continue
            ok.append(i)
            cnt = pd.Series([j for s in sets_by[(m, k)] for j in s]).value_counts()
            M[i, :] = 0
            for j in orig[:k]:
                M[i, j] = max(cnt.get(j, 0), 0.5) / 5     # selected in final set; shade = fold frequency
        fig, ax = plt.subplots(figsize=(15, 0.42 * len(methods) + 2.2))
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("white")
        Mm = np.ma.masked_invalid(M)
        Mm = np.ma.masked_where(Mm == 0, Mm)
        ax.set_facecolor("white")
        im = ax.imshow(Mm, aspect="auto", cmap=cmap, vmin=-0.15, vmax=1, interpolation="nearest")
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(labels)
        ax.axvline(cs.N_BONE - 0.5, color="k", ls="--", lw=1)
        for xx, txt in ((cs.N_BONE / 2, "bone histogram (value0-value239)"),
                        (cs.N_BONE + 72, "air histogram (value240-value383)")):
            ax.text(xx, 1.01, txt, ha="center", va="bottom", fontsize=9, transform=ax.get_xaxis_transform())
        for i in range(len(methods) - 1):
            ax.axhline(i + 0.5, color="#e6e6e6", lw=0.6)
        ax.set_xlabel("original feature index j (feature name = value j); white = not selected")
        ax.set_xticks(range(0, N_FEAT + 1, 20))
        ax.set_title(f"Features selected by each method in the final development refit (k = {k}); "
                     f"colour = fraction of the 5 CV folds that also selected the feature", fontsize=10, pad=22)
        cb = fig.colorbar(im, ax=ax, fraction=0.025)
        cb.ax.set_ylim(0, 1)
        cb.set_label("fold selection frequency (0.1 = final refit only)")
        for i in range(len(methods)):
            if i not in ok:
                ax.text(N_FEAT / 2, i, "k not evaluable for this method", ha="center", va="center", fontsize=8)
        cs.savefig(fig, FIG / fname)

    # Fig B: cross-method consensus at k = 40
    fig, ax = plt.subplots(figsize=(14, 3.8))
    c = cons.sort_values("feature_index")
    colors = np.where(c.block == "bone", "#2a78d6", "#eb6834")
    ax.bar(c.feature_index, c.n_methods_k40_excl_sfs, color=colors, width=1.0)
    ax.axvline(cs.N_BONE - 0.5, color="k", ls="--", lw=1)
    ax.set(xlabel="original feature index j", ylabel="number of methods (of 10)",
           title="Cross-method agreement: how many of the 10 distinct selectors put each feature in their final top-40 "
                 "(SFS excluded: identical to the F-test at k = 40)", xlim=(-1, N_FEAT))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2a78d6", label="bone"), Patch(color="#eb6834", label="air")], loc="upper right")
    cs.savefig(fig, FIG / "cross_method_consensus_k40.png")


if __name__ == "__main__":
    main()
