# Group A: First-report addendum (exact selected features)

Adds **Section 14, "Exact Feature Identification and Selection Results"**, to the first report. The original
`.docx`, `ct_study.py` and `results/` are not modified.

| File | Content |
|---|---|
| `Report1_Feature_Selection_Study_UPDATED.docx` / `.pdf` | First report with Section 14 inserted before the References. |
| `identify_selected_features.py` | Recovers and verifies the selected features. Imports `ct_study.py` unchanged. |
| `build_addendum_report.py` | Inserts Section 14 into a copy of the original `.docx`. |
| `results/selected_features_by_configuration.csv` | One row per (method, k): consensus (5/5), majority (>=3/5), ever-selected, final dev-refit set. |
| `results/selection_frequency.csv` | One row per (method, k, feature): fold count, frequency, whether it is in the final set. |
| `results/best_configuration_features.csv` | Best k per method and model, with CV/test RMSE and the exact final features. |
| `results/final_top5_top10_features.csv` | Final top-5/top-10 in rank order, with fold frequency. |
| `results/fold_selections_long.csv` | All 320 stored fold selections (from `results/selections.pkl`). |
| `results/rankings_full.csv` | Full ranking of every feature for every fold and for the final refit. |
| `results/cross_method_consensus_k40.csv` | How many methods put each feature in their final top-40. |
| `results/reproducibility_check_*.csv`, `summary.json` | Verification: 320/320 fold sets match; final test RMSEs reproduced (max diff 1.8e-15). |
| `figures/*.png` | Selection maps (k = 40, 160) and cross-method consensus. |

Reproduce:
```
python addendum_feature_identification/identify_selected_features.py --verify-test-metrics
python addendum_feature_identification/build_addendum_report.py
```
`--verify-test-metrics` refits the reported final configurations and compares their held-out RMSE with
`results/final_test.csv`. It is a reproducibility check only: it selects or tunes nothing. Omit the flag to
avoid touching the test patients at all.
