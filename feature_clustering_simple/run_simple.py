#!/usr/bin/env python3
"""Simple feature clustering with target-aware representatives.

Three steps, repeated inside each of the first study's five patient-grouped CV folds
(training patients only, so no validation information leaks in):
  1. similarity between features = absolute Spearman correlation;
  2. average-linkage hierarchical clustering, cut into K clusters;
  3. representative of each cluster = the member most correlated (|Spearman|) with slice position.
The K representatives are then fed to Ridge and HGB with the first study's settings.
Only the 77 development patients are used; the held-out test patients are never read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import ct_study as cs  # noqa: E402  (first study's pipeline: data, split, folds, models)

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
K_GRID = [5, 8, 10, 15, 20, 24, 30, 40, 65, 107, 160]
SEED = 42


def load_dev():
    cfg = cs.Config()
    cfg.cache_path = str(ROOT / "data" / "ct_slices.parquet")
    cfg.data_path = str(ROOT / "slice_localization_data.xlsx")
    dev, _test = cs.split_dev_test(cs.load_data(cfg), cfg)
    del _test                                   # held-out patients are not used
    X, y, g = cs.to_arrays(dev)
    return X, y, g, cfg


def spearman(X):
    """Signed Spearman correlation between all columns of X."""
    return np.nan_to_num(np.corrcoef(np.apply_along_axis(rankdata, 0, X), rowvar=False))


def abs_spearman(X, y=None):
    """|Spearman| between all columns of X, or between each column of X and y."""
    R = np.apply_along_axis(rankdata, 0, X)
    if y is None:
        return np.abs(np.nan_to_num(np.corrcoef(R, rowvar=False)))
    r = rankdata(y)
    Rc, rc = R - R.mean(0), r - r.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (Rc * rc[:, None]).sum(0) / np.sqrt((Rc ** 2).sum(0) * (rc ** 2).sum())
    return np.abs(np.nan_to_num(c))


def cluster(S, K):
    D = 1 - S
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="average")
    return fcluster(Z, K, criterion="maxclust")


def target_representatives(labels, relevance):
    """For each cluster, the member with the highest |Spearman| with the target."""
    return np.array(sorted(np.flatnonzero(labels == c)[np.argmax(relevance[labels == c])]
                           for c in np.unique(labels)))


def medoids(S, labels):
    """For each cluster, the member with the highest mean |Spearman| to the other members."""
    out = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        out.append(idx[np.argmax(S[np.ix_(idx, idx)].sum(1))])
    return np.array(sorted(out))


def cluster_means(Z, labels, reps, Ssigned):
    """One new feature per cluster: average of its standardised members, each sign-aligned to the
    cluster's representative so that negatively correlated members do not cancel out."""
    cols = []
    for r in reps:
        idx = np.flatnonzero(labels == labels[r])
        sign = np.where(Ssigned[idx, r] < 0, -1.0, 1.0)
        cols.append((Z[:, idx] * sign).mean(1))
    return np.column_stack(cols)


def main():
    X, y, g, cfg = load_dev()
    cfg.models = ("ridge", "hgb")
    folds = cs.grouped_folds(g, 5, cfg.seed)
    rows, members = [], []
    rng = np.random.default_rng(SEED)
    base = pd.read_csv(ROOT / "results" / "cv_results.csv")   # first study: all-features baseline per fold
    for f, (tr, va) in enumerate(folds):
        for m in cfg.models:
            bb = base[(base.fold == f) & (base.method == "baseline_all") & (base.model == m)].iloc[0]
            rows.append({"fold": f, "K": int(bb.k), "set": "all_features", "model": m,
                         "rmse": bb.rmse, "mae": bb.mae, "r2": bb.r2})
        prep = cs.Prep().fit(X[tr])
        Xtr, Xva = prep.transform(X[tr]), prep.transform(X[va])
        raw = X[tr][:, prep.keep_]
        Ss = spearman(raw)                          # step 1
        S = np.abs(Ss)
        rel = abs_spearman(raw, y[tr])              # relevance to slice position (training only)
        for K in K_GRID:
            lab = cluster(S, K)                     # step 2
            reps = target_representatives(lab, rel)  # step 3
            meds = medoids(S, lab)
            sets = {"target_representative": (Xtr[:, reps], Xva[:, reps]),
                    "medoid": (Xtr[:, meds], Xva[:, meds]),
                    "cluster_mean": (cluster_means(Xtr, lab, reps, Ss), cluster_means(Xva, lab, reps, Ss))}
            for r in range(3):
                cols = rng.choice(Xtr.shape[1], K, replace=False)
                sets[f"random_{r}"] = (Xtr[:, cols], Xva[:, cols])
            for kind, (A, B) in sets.items():
                for m in cfg.models:
                    res = cs.evaluate(m, A, y[tr], g[tr], B, y[va], cfg)
                    rows.append({"fold": f, "K": K, "set": kind, "model": m, **res})
            members.append({"fold": f, "K": K,
                            "representatives": " ".join(f"value{prep.keep_[j]}" for j in reps)})
            cs.log(f"fold {f} K={K} done")
    pd.DataFrame(rows).to_csv(OUT / "cv_results_simple.csv", index=False)
    pd.DataFrame(members).to_csv(OUT / "fold_representatives.csv", index=False)

    # final clustering on all development patients (for the membership table and figures)
    keep = np.flatnonzero(X.var(0) > 0)
    S, rel = abs_spearman(X[:, keep]), abs_spearman(X[:, keep], y)
    out = []
    for K in K_GRID:
        lab = cluster(S, K)
        reps = set(target_representatives(lab, rel))
        out += [{"K": K, "feature": f"value{keep[j]}", "cluster": int(lab[j]), "abs_spearman_with_target": rel[j],
                 "is_representative": j in reps} for j in range(len(keep))]
    pd.DataFrame(out).to_csv(OUT / "membership_dev.csv", index=False)
    (OUT / "run_config.json").write_text(json.dumps({"seed": SEED, "K_grid": K_GRID, "linkage": "average",
                                                     "similarity": "abs Spearman (sentinel kept as lowest rank)",
                                                     "representative": "max abs Spearman with target"}, indent=2))
    cs.log("done")


# --------------------------------------------------------------------------- #
# Final pipeline: 24 cluster averages, drop clusters with fewer than 5 members
# --------------------------------------------------------------------------- #
K_FINAL, MIN_SIZE = 24, 5


def build_features(Xfit_raw, Xfit_std, yfit, others_std, K=K_FINAL, min_size=MIN_SIZE):
    """Cluster on the fitting data, then return the cluster averages (all clusters and the kept ones) for the
    fitting data and for every array in others_std. Nothing is learned from others_std."""
    Ss = spearman(Xfit_raw)
    lab = cluster(np.abs(Ss), K)
    reps = target_representatives(lab, abs_spearman(Xfit_raw, yfit))
    sizes = np.array([(lab == lab[r]).sum() for r in reps])
    keep = sizes >= min_size
    feats = [cluster_means(A, lab, reps, Ss) for A in [Xfit_std] + list(others_std)]
    return feats, keep, lab, reps, sizes


def stage_prune():
    """Inside the five CV folds: all 24 clusters vs. dropping clusters with fewer than 3 or 5 members."""
    X, y, g, cfg = load_dev()
    cfg.models = ("ridge", "hgb")
    rows = []
    for f, (tr, va) in enumerate(cs.grouped_folds(g, 5, cfg.seed)):
        prep = cs.Prep().fit(X[tr])
        (A, B), _, _, _, sizes = build_features(X[tr][:, prep.keep_], prep.transform(X[tr]), y[tr],
                                                [prep.transform(X[va])])
        for name, keep in {"all 24 clusters": np.ones(K_FINAL, bool), "drop size < 3": sizes >= 3,
                           "drop size < 5": sizes >= 5}.items():
            for m in cfg.models:
                res = cs.evaluate(m, A[:, keep], y[tr], g[tr], B[:, keep], y[va], cfg)
                rows.append({"fold": f, "variant": name, "n_features": int(keep.sum()), "model": m, **res})
        cs.log(f"prune fold {f} done")
    pd.DataFrame(rows).to_csv(OUT / "cv_results_pruning.csv", index=False)


def stage_final_test():
    """Fit everything on the 77 development patients and evaluate ONCE on the 20 held-out test patients.
    Nothing is tuned after this step."""
    cfg = cs.Config()
    cfg.cache_path = str(ROOT / "data" / "ct_slices.parquet")
    cfg.data_path = str(ROOT / "slice_localization_data.xlsx")
    cfg.models = ("ridge", "hgb")
    dev, test = cs.split_dev_test(cs.load_data(cfg), cfg)
    Xd, yd, gd = cs.to_arrays(dev)
    Xt, yt, _ = cs.to_arrays(test)
    prep = cs.Prep().fit(Xd)
    Xd_s, Xt_s = prep.transform(Xd), prep.transform(Xt)
    (A, B), keep, lab, reps, sizes = build_features(Xd[:, prep.keep_], Xd_s, yd, [Xt_s])
    rows = []
    sets = {f"{int(keep.sum())} cluster averages (clusters with >= {MIN_SIZE} members)": (A[:, keep], B[:, keep]),
            f"{K_FINAL} cluster averages (all clusters)": (A, B),
            f"All {Xd_s.shape[1]} features": (Xd_s, Xt_s)}
    for name, (P, Q) in sets.items():
        for m in cfg.models:
            rows.append({"feature_set": name, "n_features": P.shape[1], "model": m,
                         **cs.evaluate(m, P, yd, gd, Q, yt, cfg)})
    pd.DataFrame(rows).to_csv(OUT / "final_test.csv", index=False)
    kept_clusters = {int(lab[r]) for r, k in zip(reps, keep) if k}
    pd.DataFrame({"feature": [f"value{prep.keep_[j]}" for j in range(len(lab))], "cluster": lab,
                  "kept_in_final_model": [int(c) in kept_clusters for c in lab]}
                 ).to_csv(OUT / "final_model_clusters.csv", index=False)
    cs.log("final test done (do not tune anything after looking at it)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="cv", choices=["cv", "prune", "final_test", "all"])
    a = ap.parse_args()
    if a.stage in ("cv", "all"):
        main()
    if a.stage in ("prune", "all"):
        stage_prune()
    if a.stage in ("final_test", "all"):
        stage_final_test()
