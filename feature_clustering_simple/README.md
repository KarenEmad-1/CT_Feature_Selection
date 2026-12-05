# Simple feature clustering

Three steps: absolute Spearman similarity -> average-linkage clustering -> replace each cluster by the
average of its (standardised, sign-aligned) members. Evaluated in the first study's five patient-grouped
folds; development patients only, test patients never read.

| File | Content |
|---|---|
| `Report3_Simple_Feature_Clustering.docx` / `.pdf` | Short report. |
| `run_simple.py` | Cross-validation and final clustering (about 5 minutes). |
| `build_simple_report.py` | Figures and report from `results/`. |
| `results/cv_results_simple.csv` | RMSE/MAE/R2 per fold, K, feature set and model. |
| `results/membership_dev.csv` | Cluster of every feature for each K (all development patients). |
| `results/fold_representatives.csv` | Named member of each cluster, per fold and K. |
| `results/cv_results_pruning.csv` | K = 24: all clusters vs. dropping clusters with < 3 or < 5 members (CV). |
| `results/final_test.csv` | One-time evaluation on the 20 held-out test patients. |
| `results/final_model_clusters.csv` | Cluster of every feature in the final model and whether it is kept. |

Final model: 24 clusters, drop clusters with < 5 members (17 kept), HGB on the 17 cluster averages.

```
python feature_clustering_simple/run_simple.py --stage all      # or: cv / prune / final_test
python feature_clustering_simple/build_simple_report.py
```
