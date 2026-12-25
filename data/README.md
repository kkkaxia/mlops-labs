# Data

| File | What it is | Source and licence |
|---|---|---|
| `breast_cancer.csv` | 569 breast tumours, 30 measurements of cell nuclei, column `benign`: 1 benign, 0 malignant | W. Wolberg, O. Mangasarian, N. Street, W. Street, [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `housing.csv`, not in the repository | 20 640 districts of California from the census of 1990, median price in 100 000 dollars | R. Pace, R. Barry, Sparse Spatial Autoregressions, 1997. The licence is not stated |

`breast_cancer.csv` is the table that scikit-learn gives with `load_breast_cancer`. Only the name of the last column was changed, and a test compares
all values.

`housing.csv` is downloaded by `python -m mlopslab.housing` from the public copy that scikit-learn uses. The archive is checked with SHA-256. The
finished table must have the MD5 `ca5b757f0729c68d74d05bf9d9ca8486`, the one that DVC wrote in class on 27 November 2026.
