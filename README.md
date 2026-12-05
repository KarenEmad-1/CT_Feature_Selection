# CT Slice Localization: Feature Selection and Clustering

Coursework for DS630 (Advanced Bayesian Inference). The task is to predict the position of an axial CT slice in the body (0 = head, 100 = feet) from 384 polar-histogram features.

## Contents

| Path | What it is |
|---|---|
| `ct_study.py` | Study 1: feature selection and dimensionality reduction (EDA, grouped CV, final test). |
| `CT Slice Localization Feature Selection and Dimensionality Reduction Study.docx` / `.pdf` | Study 1 report. |
| `results/`, `figures/` | Study 1 outputs. |
| `addendum_feature_identification/` | Addendum to Study 1: which features each method selected. |
| `feature_clustering_simple/` | Study 2: Spearman similarity, average-linkage clustering into 24 groups, one averaged feature per group (17 kept). See its README and `concepts_guide.html`. |
| `report_tools/` | Helpers for building the Word reports. |

## Data

The data is not in this repository. Download the *Relative location of CT slices on axial axis* dataset from the UCI Machine Learning Repository and save it as `slice_localization_data.xlsx` (or `.csv`) in this folder. The first run caches it to `data/ct_slices.parquet`.

## Running

```
pip install -r requirements.txt
python ct_study.py --stage all            # study 1 (never touches the test patients)
python ct_study.py --stage final          # study 1 final test, run once
python feature_clustering_simple/run_simple.py --stage all
python feature_clustering_simple/build_simple_report.py
```
