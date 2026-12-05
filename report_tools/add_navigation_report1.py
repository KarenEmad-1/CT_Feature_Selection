#!/usr/bin/env python3
"""Adds table captions, a table of contents, a table of figures and a table of tables to the original
first report (written in Word, so it is edited in place), then re-exports its PDF with Word.
Safe to run again: captioned tables are skipped and the navigation block is replaced."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from docx_writer import W, DocxBuilder, docx_to_pdf  # noqa: E402
from navigation import add_navigation, add_table_captions, is_table_caption  # noqa: E402

DOC = HERE.parent / "CT Slice Localization Feature Selection and Dimensionality Reduction Study.docx"

# One caption per table, in document order (Sections 1-12).
REPORT1_TABLE_CAPTIONS = [
    "Summary of the work completed",
    "Exploratory data analysis results (development set)",
    "Comparison of the L1 (Lasso), L2 (Ridge) and Elastic Net penalties",
    "Expected chance overlap and Jaccard similarity of two random feature sets of size k",
    "Reference points: cross-validated RMSE of the benchmark models",
    "HGB: cross-validated RMSE versus number of selected features k",
    "Ridge: cross-validated RMSE versus number of selected features k",
    "Feature extraction results and paired statistical tests",
    "Selection stability at k = 40",
    "Final held-out test results (single run, 20 patients)",
]


def main():
    b = DocxBuilder(DOC)
    todo = [t for t in b.body.findall(W + "tbl") if not is_table_caption(t.getprevious())]
    add_table_captions(b, REPORT1_TABLE_CAPTIONS if todo else [])
    add_navigation(b)
    b.save(DOC)
    print("saved", DOC)
    docx_to_pdf(DOC, DOC.with_suffix(".pdf"))
    print("pdf ok")


if __name__ == "__main__":
    main()
