"""Lab 2: all searches with Optuna. They take about an hour of processor time, so they are saved in searches.json.

python labs/02_tuning/search.py            # every part
python labs/02_tuning/search.py tumours    # one part: tumours, seeds, noise, houses or trials
"""

import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, train_test_split

from mlopslab import data, housing, report, tuning
from mlopslab.tuning import HOUSES, SEED, TUMOURS, noise, tuned_and_default

SAVED = Path(__file__).with_name("searches.json")


def nested(task, X, y, splits) -> list:
    """A separate search for every split; the test rows of a split are not used by its search."""
    return [
        delayed(tuned_and_default)(task, (X.iloc[train], y.iloc[train]), (X.iloc[test], y.iloc[test]), number)
        for number, (train, test) in enumerate(splits)
    ]


def tumours() -> list:
    """50 divisions of 569 tumours: ten times five folds."""
    X, y = data.read()
    return nested(TUMOURS, X, y, RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(X, y))


def houses() -> list:
    """10 divisions of 20 640 districts: two times five folds."""
    X, y = housing.read()
    return nested(HOUSES, X, y, RepeatedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(X))


def seeds() -> list:
    """The division of the first version with 20 different seeds of the search."""
    X, y = data.read()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    return [delayed(tuned_and_default)(TUMOURS, (X_train, y_train), (X_test, y_test), seed) for seed in range(20)]


def random_answers() -> list:
    """20 tables of random numbers with random answers, each scored on 2000 new rows."""
    jobs = []
    for seed in range(20):
        X, y = noise(seed, 2455)
        jobs.append(delayed(tuning.tuned_and_default)(TUMOURS, (X[:455], y[:455]), (X[455:], y[455:]), seed))
    return jobs


def typical(rows: list[dict]) -> int:
    """The division whose two gains, in the search and on new rows, are closest to the average of all divisions."""
    gains = np.array([[row[f"{kind}_tuned"] - row[f"{kind}_default"] for kind in ("cv", "test")] for row in rows])
    return int(np.argmin(np.hypot(*(gains - gains.mean(axis=0)).T).round(9)))


def trials() -> list:
    """Every trial of one search, for the animation. The search is one of the 50 in the part tumours."""
    X, y = data.read()
    number = typical(json.loads(SAVED.read_text(encoding="utf-8"))["tumours"])
    splits = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(X, y)
    train, test = list(splits)[number]
    parts = (X.iloc[train], y.iloc[train]), (X.iloc[test], y.iloc[test])
    return [delayed(lambda: {"division": number, **tuning.history(TUMOURS, *parts, number)})()]


PARTS = {"tumours": tumours, "seeds": seeds, "noise": random_answers, "houses": houses, "trials": trials}


def main() -> None:
    saved = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}
    for part in sys.argv[1:] or PARTS:
        saved[part] = Parallel(n_jobs=-2, verbose=5)(PARTS[part]())
        report.save_rows(SAVED, {name: saved[name] for name in PARTS if name in saved})


if __name__ == "__main__":
    main()
