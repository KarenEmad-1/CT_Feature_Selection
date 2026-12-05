# CT Slice Localization: Feature Selection, Dimensionality Reduction and Feature Clustering

Predict **where an axial CT slice sits in the body** (0 = head, 100 = feet) from 384 polar-histogram features, while using as few features as possible.

Coursework for **DS630 – Advanced Bayesian Inference** (M.Sc. in Data Science). It contains two studies:

1. **Feature selection and dimensionality reduction:** 11 selection methods and 3 extraction methods, compared under one leak-free protocol.
2. **Simple feature clustering:** groups of look-alike features, each replaced by its average. This reduces 379 features to 17 and slightly improves accuracy.

---

## Key results

Final test on **20 held-out patients**, used once after every choice was fixed. The model is gradient boosting (HGB) unless stated otherwise. RMSE is in units of slice position (0–100).

| Feature set | Inputs | Test RMSE | Test R² |
|---|---:|---:|---:|
| Mean predictor (reference) | 0 | 21.90 | −0.04 |
| All features (baseline) | 379 | 5.24 | 0.941 |
| PCA (Study 1) | 80 | 4.94 | 0.947 |
| RFE with Ridge (Study 1) | 160 | 5.05 | 0.945 |
| **Cluster averages (Study 2)** | **17** | **4.63** | **0.954** |

The 17 cluster averages give the lowest test error, using about 4.5% as many inputs as the full model.

---

## Data

The data is **not included** in this repository. It is the public UCI dataset *Relative location of CT slices on axial axis*:

- about 53,500 CT slices from 97 patients;
- 384 features: 240 describe bone and 144 describe air, as polar histograms of rings × sectors;
- target `reference`: slice position from 0 to 100.

Download it from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/206/relative+location+of+ct+slices+on+axial+axis) and save it in the project folder as `slice_localization_data.xlsx` or `slice_localization_data.csv`. If you use the CSV, pass `--data slice_localization_data.csv`. The first run caches it to `data/ct_slices.parquet`.

---

## Evaluation protocol

Both studies use the same protocol, so their results are directly comparable.

- **Exact duplicate rows are dropped.** Then **patients** are split: 77 for development, 20 held out for testing (seed 42).
- **The test patients are touched only once,** in the final stage. Nothing is tuned afterwards.
- **5-fold cross-validation grouped by patient.** No patient appears in both training and validation.
- **No leakage.** Inside every fold, everything is fitted on the training patients only: dropping constant columns, scaling, feature selection, extraction or clustering, and the model.
- **Models:** Ridge regression, with α tuned by an inner grouped CV, and `HistGradientBoostingRegressor`.
- **Metrics:** RMSE (primary), MAE and R². Study 1 compares methods against the baseline with the Nadeau–Bengio corrected resampled t-test and a Holm correction.

---

## Study 1: Feature selection and dimensionality reduction

`ct_study.py` compares 14 methods, each at several sizes: k = 5–160 features, or 5–80 components.

| Family | Methods |
|---|---|
| Filter | variance, F-test, Spearman correlation, mutual information, correlation filter |
| Wrapper | recursive feature elimination (Ridge), sequential forward selection (Ridge) |
| Embedded | Lasso path, elastic net, random-forest impurity, random-forest permutation importance |
| Extraction | PCA, PLS, LDA on binned target |

The study also reports how stable each method's selection is across folds, how much the methods agree with each other, and how long each one takes.

`addendum_feature_identification/` adds a section to the report that lists the **exact features** each method selected, verified against the stored fold selections.

## Study 2: Simple feature clustering

`feature_clustering_simple/run_simple.py`:

1. **Compare.** Measure the similarity between features as |Spearman ρ|; the distance is 1 − |ρ|.
2. **Group.** Run average-linkage hierarchical clustering and cut the tree into **24 groups**.
3. **Average.** Replace each group by the equal-weight mean of its standardised, sign-aligned members.
4. **Trim.** Drop the groups with fewer than 5 members, which leaves **17 features**.

Averaging is the key step. With 24 groups, cross-validated RMSE (HGB) is **6.77** for group averages, against **10.32** for keeping one member (the medoid) per group, and **6.93** for all 379 features.

`feature_clustering_simple/concepts_guide.html` is a study guide to every concept the method uses.

---

## Repository layout

```
.
├── ct_study.py                         Study 1 pipeline (EDA, CV, report, final test)
├── requirements.txt
├── CT Slice Localization ... Study.docx / .pdf      Study 1 report
├── results/                            Study 1 CV and test results (CSV, JSON)
├── figures/                            Study 1 figures
├── addendum_feature_identification/    Study 1 addendum: exact selected features
├── feature_clustering_simple/          Study 2
│   ├── run_simple.py                   CV, pruning check and final test
│   ├── build_simple_report.py          Figures and report
│   ├── Report3_Simple_Feature_Clustering.docx / .pdf
│   ├── concepts_guide.html             Study guide
│   ├── results/                        Study 2 results (CSV, JSON)
│   └── figures/
└── report_tools/                       Helpers for building the Word reports
```

---

## Reproducing the results

Tested with Python 3.11.5, NumPy 1.26.3, pandas 2.2.2, SciPy 1.11.4 and scikit-learn 1.2.2.

```bash
pip install -r requirements.txt

# Study 1
python ct_study.py --stage all --fast     # quick smoke test
python ct_study.py --stage all            # EDA + CV + report (never touches the test patients)
python ct_study.py --stage final          # held-out test, run once

# Study 1 addendum
python addendum_feature_identification/identify_selected_features.py
python addendum_feature_identification/build_addendum_report.py

# Study 2
python feature_clustering_simple/run_simple.py --stage all     # or: cv / prune / final_test
python feature_clustering_simple/build_simple_report.py
```

Run `python ct_study.py --help` for all options.
