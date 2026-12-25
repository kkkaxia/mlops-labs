"""Trains the random forest with the settings from params.yaml."""

from pathlib import Path

import joblib
import yaml
from sklearn.ensemble import RandomForestClassifier

from mlopslab import data

MODEL = Path("models/forest.joblib")


def main() -> None:
    settings = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["model"]
    model = RandomForestClassifier(**settings).fit(*data.read(Path("data/prepared/train.csv")))
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL)
    print(f"{len(model.estimators_)} trees saved in {MODEL}")


if __name__ == "__main__":
    main()
