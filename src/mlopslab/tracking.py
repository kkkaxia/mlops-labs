"""Metrics of a model and their history in MLflow.

Runs go to the folder mlflow/ unless the variable MLFLOW_TRACKING_URI names a server, for example
http://127.0.0.1:5050. The first version of lab 3 had the address of a server in the code.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # must be set before MLflow is imported

import mlflow
import numpy as np
from mlflow.tracking import MlflowClient

FOLDER = Path("mlflow")
FOREST_TYPES = ["sklearn.tree._tree.Tree"]  # the only type in a forest that skops does not trust by itself


def store() -> str:
    """Address of the MLflow store."""
    return os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(FOLDER / 'mlflow.db').as_posix()}"


def start(experiment: str) -> None:
    """Choose the store and the experiment, create both when they are missing."""
    for name in ("alembic", "mlflow"):  # hundreds of lines about creating tables in a new database
        logging.getLogger(name).setLevel(logging.WARNING)
    uri = store()
    mlflow.set_tracking_uri(uri)
    if uri.startswith("sqlite"):
        FOLDER.mkdir(parents=True, exist_ok=True)
        if mlflow.get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment, artifact_location=(FOLDER / "artifacts").resolve().as_uri())
    mlflow.set_experiment(experiment)


def confusion(actual, predicted) -> np.ndarray:
    """Rows are the true classes, columns the predicted ones: malignant first, then benign."""
    table = np.zeros((2, 2), dtype=int)
    np.add.at(table, (np.asarray(actual), np.asarray(predicted)), 1)
    return table


def metrics(actual, predicted) -> dict[str, float]:
    """Accuracy, the mean F1 of both classes and the number of tumours of each kind that were missed."""
    table = confusion(actual, predicted)
    right = np.diag(table)
    f1 = 2 * right / (table.sum(axis=0) + table.sum(axis=1))
    return {
        "accuracy": round(float(right.sum() / table.sum()), 6),
        "f1_macro": round(float(f1.mean()), 6),
        "malignant_missed": int(table[0, 1]),
        "benign_flagged": int(table[1, 0]),
    }


def run(name: str, tags: dict | None = None) -> mlflow.ActiveRun:
    """Start a run. The model is trained inside it, so MLflow shows how long that took."""
    return mlflow.start_run(run_name=name, tags=tags)


def log(params: dict, values: dict[str, float], *, model=None) -> str | None:
    """Save the results in the run that is open now and return the address of the model, if there is one."""
    mlflow.log_params(params)
    mlflow.log_metrics(values)
    if model is None:
        return None
    requirements = ["scikit-learn", "skops"]
    saved = mlflow.sklearn.log_model(
        model, name="model", skops_trusted_types=FOREST_TYPES, pip_requirements=requirements
    )
    return saved.model_uri


def history(experiment: str, batch: str) -> list[dict]:
    """Parameters and metrics of the runs with this tag, the oldest first. MLflow returns parameters as text."""
    client = MlflowClient()
    found = client.get_experiment_by_name(experiment)
    chosen = f"attributes.status = 'FINISHED' and tags.batch = '{batch}'"
    runs = client.search_runs([found.experiment_id], chosen, order_by=["attributes.start_time ASC"])
    return [{"name": run.info.run_name, "params": run.data.params, "metrics": run.data.metrics} for run in runs]
