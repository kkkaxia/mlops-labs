"""Small examples with answers that are known in advance or calculated by hand."""

import hashlib

import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import confusion_matrix, f1_score

from mlopslab import data, evaluate, housing, pruning, tracking, tuning
from mlopslab.stages.prepare import split


def test_table_is_the_one_from_scikit_learn():
    X, y = data.read()
    original = load_breast_cancer()
    assert (X.to_numpy() == original.data).all()
    assert (y == original.target).all()
    assert [name for name in X.columns] == list(original.feature_names)


def test_metrics_calculated_by_hand():
    actual, predicted = [0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 0]
    found = tracking.metrics(actual, predicted)
    # malignant: 2 found, 1 missed, 1 false alarm, F1 = 4/6; benign: 4, 1, 1, F1 = 8/10
    assert found == {"accuracy": 0.75, "f1_macro": 0.733333, "malignant_missed": 1, "benign_flagged": 1}


def test_metrics_agree_with_scikit_learn():
    rng = np.random.default_rng(0)
    actual, predicted = rng.integers(0, 2, 300), rng.integers(0, 2, 300)
    assert (tracking.confusion(actual, predicted) == confusion_matrix(actual, predicted)).all()
    assert tracking.metrics(actual, predicted)["f1_macro"] == pytest.approx(
        f1_score(actual, predicted, average="macro"), abs=1e-6
    )


def test_difference_calculated_by_hand():
    # differences 1, 2, 3: mean 2, variance 1, error sqrt(1/3 + 1/4), quantile of Student's t with 2 degrees 4.3027
    found = evaluate.compare([0, 0, 0], [1, 2, 3], test_to_train=1 / 4)
    assert found.mean == pytest.approx(2)
    assert found.margin == pytest.approx(4.3027 * np.sqrt(7 / 12), abs=1e-3)
    assert found.within_noise


def test_share_interval_from_the_paper_formula():
    low, high = evaluate.share_interval(137, 143)
    assert (low, high) == pytest.approx((0.9115, 0.9806), abs=1e-4)


def test_every_part_has_the_same_share_of_malignant_tumours():
    X, y = data.read()
    _, X_test, y_train, y_test = split(X, y, test_size=0.25, seed=42)
    assert len(X_test) == 143
    assert y_test.mean() == pytest.approx(y_train.mean(), abs=0.005)


def test_housing_archive_with_a_wrong_checksum_is_refused(monkeypatch):
    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return b"something else"

    monkeypatch.setattr(housing.urllib.request, "urlopen", lambda *_, **__: Answer())
    with pytest.raises(ValueError, match="not the expected file"):
        housing.download()


def test_search_never_sees_the_test_rows(monkeypatch):
    """Other test rows must change only the final scores, not the chosen parameters."""
    small = tuning.Task(tuning.TUMOURS.forest, "accuracy", tuning.tumour_space, folds=3, trials=3, shuffled=False)
    X, y = data.read()
    X_train, X_test, y_train, y_test = split(X, y, test_size=0.7, seed=1)
    first = tuning.tuned_and_default(small, (X_train, y_train), (X_test, y_test), 0)
    other = tuning.tuned_and_default(small, (X_train, y_train), (X_test, 1 - y_test), 0)
    assert (first["params"], first["cv_tuned"]) == (other["params"], other["cv_tuned"])
    assert first["test_tuned"] == pytest.approx(1 - other["test_tuned"])


def test_random_answers_are_half_ones_and_repeatable():
    X, y = tuning.noise(3, 100)
    assert y.sum() == 50
    assert (tuning.noise(3, 100)[0] == X).all()


@pytest.mark.parametrize("params", [{"learning_rate": 0.1, "max_depth": 3}, {"learning_rate": 0.002, "max_depth": 8}])
def test_asking_during_training_changes_neither_the_model_nor_its_scores(params):
    parts = pruning.divide(*data.read())
    after, slow, _ = pruning.ask_after_training(params, parts, lambda *_: False)
    during, fast, stopped = pruning.ask_during_training(params, parts, lambda *_: False)
    assert not stopped
    assert len(slow) == pruning.TREES
    assert slow == fast
    assert (after.predict_proba(parts.test[0]) == during.predict_proba(parts.test[0])).all()


def test_only_asking_during_training_saves_trees():
    parts = pruning.divide(*data.read())
    params = {"learning_rate": 0.1, "max_depth": 2}
    after, slow, _ = pruning.ask_after_training(params, parts, lambda trees, _: trees == 50)
    during, fast, stopped = pruning.ask_during_training(params, parts, lambda trees, _: trees == 50)
    assert stopped
    assert slow == fast
    assert (len(slow), len(after.estimators_), len(during.estimators_)) == (50, 300, 50)


def median_stop(finished: np.ndarray, scores: np.ndarray, warmup: int) -> int | None:
    """First step at which the median rule stops a trial, calculated without Optuna.

    Rows of finished are earlier trials, columns are steps counted from 0. A trial is stopped when its best score
    so far is below the median of the scores that the finished trials had at this step.
    """
    for step, best in enumerate(np.maximum.accumulate(scores)):
        if step >= warmup and best < np.median(finished[:, step]):
            return step
    return None


def test_median_rule_of_optuna_agrees_with_an_independent_one():
    """Made-up learning curves: the step at which Optuna stops a trial against the rule written without it."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    curves = np.random.default_rng(5).normal(size=(40, 60)).cumsum(axis=1)
    study = optuna.create_study(direction="maximize", pruner=pruning.median_pruner(warmup=20))
    finished, stops = [], 0
    for curve in curves:
        trial, stopped = study.ask(), None
        for step, score in enumerate(curve):
            trial.report(score, step)
            if trial.should_prune():
                stopped = step
                break
        expected = median_stop(np.array(finished), curve, warmup=20) if len(finished) >= 5 else None
        assert stopped == expected
        if stopped is not None:
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            stops += 1
        else:
            study.tell(trial, curve[-1])
            finished.append(curve)
    assert 5 < stops < 35


def test_housing_table_has_the_checksum_from_class():
    table = housing.fetch().read_bytes()
    assert hashlib.md5(table).hexdigest() == "ca5b757f0729c68d74d05bf9d9ca8486"
    assert len(pd.read_csv(housing.TABLE)) == 20640
