"""Search for forest parameters with Optuna, scored on rows that had no part in the search."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

SEED = 42
TRIALS = 50


@dataclass(frozen=True)
class Task:
    """A kind of forest, what it is scored by and what the search may change."""

    forest: type
    scoring: str
    space: Callable[[optuna.Trial], dict]
    folds: int
    trials: int
    shuffled: bool  # whether rows are shuffled before the division into folds

    def model(self, params: dict | None = None):
        return self.forest(**(params or {}), random_state=SEED)

    def cross_validate(self, X, y, params: dict | None = None) -> float:
        kind = StratifiedKFold if self.forest is RandomForestClassifier else KFold
        folds = kind(self.folds, shuffle=self.shuffled, random_state=SEED if self.shuffled else None)
        return float(cross_val_score(self.model(params), X, y, cv=folds, scoring=self.scoring).mean())

    def score(self, train, test, params: dict | None = None) -> float:
        return float(self.model(params).fit(*train).score(*test))


def _shape(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
    }


def tumour_space(trial: optuna.Trial) -> dict:
    """The six parameters and ranges of the first version."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        **_shape(trial),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
    }


# Folds without shuffling and 50 trials, as in the first version.
TUMOURS = Task(RandomForestClassifier, "accuracy", tumour_space, folds=5, trials=TRIALS, shuffled=False)
# Forests on 20 640 rows are slow, so the number of trees stays at the default 100. Rows are sorted by place.
HOUSES = Task(RandomForestRegressor, "r2", _shape, folds=3, trials=30, shuffled=True)


def search(task: Task, X, y, seed: int) -> optuna.Study:
    """Look for the best cross-validation score on the given rows. The caller never passes test rows here."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(lambda trial: task.cross_validate(X, y, task.space(trial)), n_trials=task.trials)
    return study


def tuned_and_default(task: Task, train, test, seed: int) -> dict:
    """Search on the training rows, then score the winner and the default forest on the test rows."""
    study = search(task, *train, seed)
    return {
        "cv_default": task.cross_validate(*train),
        "cv_tuned": study.best_value,
        "test_default": task.score(train, test),
        "test_tuned": task.score(train, test, study.best_params),
        "params": study.best_params,
    }


def history(task: Task, train, test, seed: int) -> dict:
    """The same search trial by trial. The test rows score every new best forest, but the search does not see it."""
    study = search(task, *train, seed)
    scores, test_scores = [], []
    for trial in study.trials:
        if trial.value > max(scores, default=-np.inf):
            on_test = task.score(train, test, trial.params)
        scores.append(trial.value)
        test_scores.append(on_test)
    return {
        "cv_default": task.cross_validate(*train),
        "test_default": task.score(train, test),
        "cv": scores,
        "test_of_best": test_scores,
    }


def noise(seed: int, rows: int, columns: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Random numbers with random answers, half of them 1. No model can be right more often than in 50%."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, columns)), rng.permutation(np.arange(rows) % 2)
