"""Stopping weak trials early. A trial is a gradient boosting model that grows to 300 trees."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import optuna
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

TREES = 300
SEED = 42
TRIALS = 40
Stop = Callable[[int, float], bool]  # number of trees, validation accuracy; True stops the trial


@dataclass(frozen=True)
class Parts:
    """Rows to learn from (60%), rows for choosing the parameters (20%) and rows for the final score (20%)."""

    train: tuple
    validation: tuple
    test: tuple


def divide(X, y, seed: int = SEED) -> Parts:
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, random_state=seed, stratify=y_rest
    )
    return Parts((X_train, y_train), (X_val, y_val), (X_test, y_test))


def ask_after_training(params: dict, parts: Parts, stop: Stop) -> tuple[GradientBoostingClassifier, dict, bool]:
    """The first version: all trees are trained before the first question whether to stop.

    Returns the model, the validation accuracy after every tree and whether the trial was stopped.
    """
    model = _model(params).fit(*parts.train)
    X, y = parts.validation
    curve = {}
    for trees, predicted in enumerate(model.staged_predict(X), start=1):
        curve[trees] = float((predicted == y).mean())
        if stop(trees, curve[trees]):
            return model, curve, True
    return model, curve, False


def ask_during_training(params: dict, parts: Parts, stop: Stop) -> tuple[GradientBoostingClassifier, dict, bool]:
    """The same question after every tree, before the next one is trained. Returns the same as ask_after_training."""
    X, y = np.asarray(parts.validation[0], dtype=np.float32), np.asarray(parts.validation[1])
    curve, stopped = {}, False
    share = np.mean(parts.train[1])
    raw = np.full(len(y), np.log(share / (1 - share)))  # every model starts from the share of benign tumours

    def after_tree(number: int, model: GradientBoostingClassifier, _: dict) -> bool:
        nonlocal raw, stopped
        raw = raw + model.learning_rate * model.estimators_[number, 0].predict(X)
        curve[number + 1] = float(((raw > 0) == y).mean())
        stopped = bool(stop(number + 1, curve[number + 1]))
        return stopped

    model = _model(params).fit(*parts.train, monitor=after_tree)
    return model, curve, stopped


def _model(params: dict) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(**params, n_estimators=TREES, random_state=SEED)


def median_pruner(warmup: int = 20) -> optuna.pruners.BasePruner:
    """Stops a trial that is worse than the median of the finished ones at the same number of trees."""
    return optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=warmup)


METHODS = {
    "no pruning": (ask_during_training, optuna.pruners.NopPruner),
    "asked after training": (ask_after_training, median_pruner),
    "asked during training": (ask_during_training, median_pruner),
}


def search(method: str, parts: Parts, seed: int, trials: int = TRIALS) -> dict:
    """One search: trees trained in every trial, processor time and the quality of the winner."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train, make_pruner = METHODS[method]
    trained, stopped = [], 0

    def objective(trial: optuna.Trial) -> float:
        nonlocal stopped
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
        }

        def stop(number: int, score: float) -> bool:
            trial.report(score, number - 1)  # Optuna counts steps from 0
            return trial.should_prune()

        model, curve, weak = train(params, parts, stop)
        trained.append(len(model.estimators_))
        stopped += weak
        if weak:
            raise optuna.TrialPruned
        return curve[TREES]

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed), pruner=make_pruner()
    )
    start = time.process_time()
    study.optimize(objective, n_trials=trials)
    seconds = time.process_time() - start
    winner = _model(study.best_params).fit(*parts.train)
    return {
        "trees": sum(trained),
        "trained": trained,
        "stopped": stopped,
        "seconds": seconds,
        "validation": study.best_value,
        "test": float(winner.score(*parts.test)),
        "params": study.best_params,
    }
