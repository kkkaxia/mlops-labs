"""The table used by every lab: Breast Cancer Wisconsin (Diagnostic), 569 tumours described by 30 numbers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "data" / "breast_cancer.csv"
TARGET = "benign"  # 1 is benign and 0 is malignant, as in scikit-learn
NAMES = ["malignant", "benign"]  # the name of class 0, then of class 1


def read(path: Path = TABLE) -> tuple[pd.DataFrame, pd.Series]:
    """Columns with measurements and the column with the answer."""
    table = pd.read_csv(path)
    return table.drop(columns=TARGET), table[TARGET]
