"""Scores the model on the test part, saves metrics.json and adds a run to MLflow."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml

from mlopslab import data, tracking


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    test, model = Path("data/prepared/test.csv"), joblib.load("models/forest.joblib")
    X, y = data.read(test)
    predicted = model.predict(X)
    metrics = tracking.metrics(y, predicted)
    Path("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame({"actual": y, "predicted": predicted}).replace(dict(enumerate(data.NAMES))).to_csv(
        "predictions.csv", index=False, lineterminator="\n"
    )
    versions = {"train_md5": file_md5(Path("data/prepared/train.csv")), "test_md5": file_md5(test)}
    tracking.start("pipeline")
    with tracking.run("dvc repro", versions):  # training is a separate stage, so the run covers only saving
        address = tracking.log({**params["data"], **params["model"]}, metrics, model=model)
    print(json.dumps(metrics, indent=2))
    print(f"Saved in {tracking.store()} as {address}")


if __name__ == "__main__":
    main()
