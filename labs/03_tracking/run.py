"""Lab 3: runs in MLflow, and what makes two runs differ: the seed, the depth of trees or the division of the data.

python labs/03_tracking/run.py
"""

import uuid
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from mlopslab import data, evaluate, report, tracking
from mlopslab import style as kz
from mlopslab.stages.prepare import split

HERE = Path(__file__).parent
EXPERIMENT = "lab 3"
# Every group changes one setting and leaves the others as in params.yaml.
GROUPS = {
    "seed of the forest": ("random_state", range(20)),
    "max_depth, from 1 to 20": ("max_depth", range(1, 21)),
    "division of the data": ("seed", range(20)),
}


def train_and_log(settings: dict, batch: str) -> dict[str, dict]:
    """One MLflow run for every value of every group. Returns the metrics without asking MLflow for them."""
    X, y = data.read()
    direct = {}
    for group, (name, values) in GROUPS.items():
        for value in values:
            chosen = {part: {k: value if k == name else v for k, v in settings[part].items()} for part in settings}
            X_train, X_test, y_train, y_test = split(X, y, **chosen["data"])
            run = f"{name} {value}"
            with tracking.run(run, {"batch": batch, "group": group}):
                model = RandomForestClassifier(**chosen["model"], n_jobs=-1).fit(X_train, y_train)
                direct[run] = tracking.metrics(y_test, model.predict(X_test))
                tracking.log({**chosen["data"], **chosen["model"]}, direct[run])
    return direct


def first_version(settings: dict, batch: str) -> dict:
    """The model of the first version: metrics checked against scikit-learn, model read back from MLflow."""
    X_train, X_test, y_train, y_test = split(*data.read(), **settings["data"])
    with tracking.run("first version", {"batch": f"{batch}, model"}):
        model = RandomForestClassifier(**settings["model"]).fit(X_train, y_train)
        predicted = model.predict(X_test)
        values = tracking.metrics(y_test, predicted)
        address = tracking.log(settings["model"], values, model=model)
    returned = mlflow.sklearn.load_model(address)
    table = tracking.confusion(y_test, predicted)
    return {
        **values,
        "test tumours": len(y_test),
        "accuracy interval": evaluate.share_interval(int(np.trace(table)), len(y_test)),
        "confusion": table.tolist(),
        "same as scikit-learn": bool(
            (table == confusion_matrix(y_test, predicted)).all()
            and np.isclose(values["accuracy"], accuracy_score(y_test, predicted), atol=1e-6)
            and np.isclose(values["f1_macro"], f1_score(y_test, predicted, average="macro"), atol=1e-6)
        ),
        "model read back gives the same answers": bool((returned.predict(X_test) == predicted).all()),
    }


def dots(ax, counts: dict[str, list[int]]) -> None:
    """One row for a group; the size of a dot and the number in it tell how many runs had this result."""
    for y, values in enumerate(counts.values()):
        ax.plot([min(values), max(values)], [y, y], color=kz.QUIET, linewidth=2, zorder=1)
        for wrong, times in Counter(values).items():
            ax.scatter(wrong, y, s=190 + 34 * times, color=kz.SERIES[1 if y == 2 else 0], linewidth=0, zorder=2)
            ax.annotate(f"{times}", (wrong, y), ha="center", va="center_baseline", color="white", fontsize=10)
    ax.set(ylim=(len(counts) - 0.5, -0.5))
    ax.set_yticks(range(len(counts)), counts, color=kz.INK, fontsize=12)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")


def chart(first: dict, wrong: dict[str, list[int]]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.4), width_ratios=[1, 1.7], gridspec_kw={"wspace": 0.55})
    for (i, j), count in np.ndenumerate(np.array(first["confusion"])):
        left.add_patch(plt.Rectangle((j + 0.02, i + 0.02), 0.96, 0.96, color=kz.SERIES[0 if i == j else 1]))
        left.text(j + 0.5, i + 0.5, count, ha="center", va="center", color="white", fontsize=26, fontweight="semibold")
    left.set(xlim=(0, 2), ylim=(2, 0))
    left.set_xticks([0.5, 1.5], [f"called {name}" for name in data.NAMES], color=kz.INK)
    left.set_yticks([0.5, 1.5], data.NAMES, color=kz.INK, rotation=90, va="center")
    for spine in left.spines.values():
        spine.set_visible(False)
    kz.tag(left, "first version")
    dots(right, wrong)
    low, high = min(map(min, wrong.values())), max(map(max, wrong.values()))
    right.set(xlabel=f"wrong answers out of {first['test tumours']}", xticks=range(low, high + 1))
    right.set(xlim=(low - 0.7, high + 0.7))
    kz.tag(right, "one thing changed, 20 runs each", dark=False)
    kz.heading(
        fig,
        "Another division gives from 1 to 10 wrong answers, another seed always 6",
        "Left: the model of the first version. Right: numbers in the dots count the MLflow runs with this result.",
        x=left.get_position().x0 - 0.03,
        y=0.98,
    )
    kz.save(fig, HERE / "figure.png")


def main() -> None:
    kz.use()
    settings = yaml.safe_load((data.ROOT / "params.yaml").read_text(encoding="utf-8"))
    tracking.start(EXPERIMENT)
    batch = uuid.uuid4().hex
    first = first_version(settings, batch)
    direct = train_and_log(settings, batch)
    found = {run["name"]: run["metrics"] for run in tracking.history(EXPERIMENT, batch)}
    wrong = {
        group: [int(found[f"{name} {v}"]["malignant_missed"] + found[f"{name} {v}"]["benign_flagged"]) for v in values]
        for group, (name, values) in GROUPS.items()
    }
    chart(first, wrong)
    report.save(
        HERE,
        {
            "first version": first,
            "runs": len(found),
            "runs read back with the same metrics": sum(found[name] == direct[name] for name in direct),
            "wrong answers": wrong,
            "accuracy": {
                group: {
                    "lowest": 1 - max(values) / first["test tumours"],
                    "highest": 1 - min(values) / first["test tumours"],
                }
                for group, values in wrong.items()
            },
        },
    )


if __name__ == "__main__":
    main()
