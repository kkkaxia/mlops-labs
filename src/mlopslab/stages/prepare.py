"""Divides the table into a training and a test part with the same share of malignant tumours in both."""

from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split

from mlopslab import data

FOLDER = Path("data/prepared")


def split(X, y, test_size: float, seed: int):
    """Training columns, test columns, training answers, test answers."""
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def main() -> None:
    settings = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["data"]
    X_train, X_test, y_train, y_test = split(*data.read(Path("data/breast_cancer.csv")), **settings)
    FOLDER.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{data.TARGET: y_train}).to_csv(FOLDER / "train.csv", index=False, lineterminator="\n")
    X_test.assign(**{data.TARGET: y_test}).to_csv(FOLDER / "test.csv", index=False, lineterminator="\n")
    print(f"{len(X_train)} tumours to learn from, {len(X_test)} for the test")


if __name__ == "__main__":
    main()
