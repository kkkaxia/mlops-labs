"""The numbers in results.json, and therefore in the texts, must follow from the code."""

import json
import math
import runpy
import shutil
from pathlib import Path

import pytest
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold

from mlopslab import data, housing, pruning, report, tuning
from mlopslab.versions import Copy

ROOT = Path(__file__).parents[1]
LABS = ROOT / "labs"


@pytest.mark.parametrize("lab", ["01_versions", "02_tuning", "02_pruning", "03_tracking"])
def test_running_a_lab_again_gives_the_saved_numbers(lab, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow runs of lab 3 stay out of the repository
    for file in (LABS / lab).glob("*.[pj][ys]*"):
        if file.name != "results.json":
            shutil.copy(file, tmp_path)
    runpy.run_path(str(tmp_path / "run.py"), run_name="__main__")
    assert (tmp_path / "figure.png").stat().st_size > 10_000
    found, saved = _flat(report.load(tmp_path)), _flat(report.load(LABS / lab))
    assert found.keys() == saved.keys()
    different = {name: (saved[name], found[name]) for name in saved if not _close(saved[name], found[name])}
    assert not different


def test_pipeline_gives_the_saved_metrics_and_then_has_nothing_to_do(tmp_path):
    copy = Copy(tmp_path)
    assert copy.repro() == ["prepare", "train", "evaluate"]
    for name in ("metrics.json", "predictions.csv"):
        assert (tmp_path / name).read_text(encoding="utf-8") == (ROOT / name).read_text(encoding="utf-8")
    assert copy.repro() == []


def searches(lab: str) -> dict:
    return json.loads((LABS / lab / "searches.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("number", [0, 17, 49])
def test_saved_winner_of_a_tumour_search_has_the_saved_scores(number):
    X, y = data.read()
    parts = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=tuning.SEED).split(X, y)
    _check_winner(tuning.TUMOURS, X, y, list(parts)[number], searches("02_tuning")["tumours"][number], 0.005)


def test_saved_winner_of_a_house_search_has_the_saved_scores():
    """On Linux the forests differ a little from the saved ones from macOS, by up to 0.001."""
    X, y = housing.read()
    parts = RepeatedKFold(n_splits=5, n_repeats=2, random_state=tuning.SEED).split(X)
    _check_winner(tuning.HOUSES, X, y, list(parts)[3], searches("02_tuning")["houses"][3], 0.002)


def _check_winner(task, X, y, split, saved: dict, tolerance: float) -> None:
    train, test = ((X.iloc[rows], y.iloc[rows]) for rows in split)
    found = {
        "cv_default": task.cross_validate(*train),
        "cv_tuned": task.cross_validate(*train, saved["params"]),
        "test_default": task.score(train, test),
        "test_tuned": task.score(train, test, saved["params"]),
    }
    assert found == pytest.approx({name: saved[name] for name in found}, abs=tolerance)


@pytest.mark.parametrize("method", list(pruning.METHODS))
def test_saved_pruning_searches_are_possible(method):
    """A trial that was not stopped has 300 trees, a stopped one at least 21, because the rule waits for 20 steps."""
    for row in searches("02_pruning")[method]:
        assert row["trees"] == sum(row["trained"])
        assert len(row["trained"]) == pruning.TRIALS
        whole = pruning.TREES * (pruning.TRIALS - row["stopped"])
        assert whole + 21 * row["stopped"] <= row["trees"] <= pruning.TREES * pruning.TRIALS
        assert row["trained"].count(pruning.TREES) >= pruning.TRIALS - row["stopped"]
        if method != "asked during training":
            assert row["trees"] == pruning.TREES * pruning.TRIALS


def test_saved_pruning_decisions_do_not_depend_on_when_the_question_is_asked():
    saved = searches("02_pruning")
    for after, during in zip(saved["asked after training"], saved["asked during training"], strict=True):
        assert [after[name] for name in ("stopped", "params")] == [during[name] for name in ("stopped", "params")]


def test_animation_shows_the_first_typical_search():
    """Seven divisions are equally close to the average, up to rounding of the computer; the first one is shown."""
    saved = searches("02_tuning")
    gains = [[row[f"{kind}_tuned"] - row[f"{kind}_default"] for kind in ("cv", "test")] for row in saved["tumours"]]
    middle = [sum(column) / len(gains) for column in zip(*gains, strict=True)]
    away = [math.dist(gain, middle) for gain in gains]
    closest = [number for number, distance in enumerate(away) if math.isclose(distance, min(away), abs_tol=1e-9)]
    assert closest == [3, 22, 33, 35, 43, 45, 47]
    assert saved["trials"][0]["division"] == closest[0]


def test_animation_shows_one_of_the_saved_searches():
    saved = searches("02_tuning")
    shown, winner = saved["trials"][0], saved["tumours"][saved["trials"][0]["division"]]
    assert max(shown["cv"]) == winner["cv_tuned"]
    assert shown["test_of_best"][-1] == winner["test_tuned"]
    assert [shown["cv_default"], shown["test_default"]] == [winner["cv_default"], winner["test_default"]]


def test_repeating_the_pruning_searches():
    """Boosting differs a little between systems and scikit-learn versions, so only the comparison must hold exactly."""
    parts, saved = pruning.divide(*data.read(), seed=1), searches("02_pruning")
    found = {method: pruning.search(method, parts, 1) for method in pruning.METHODS}
    after, during = found["asked after training"], found["asked during training"]
    for name in ("stopped", "params", "validation", "test"):
        assert during[name] == after[name], name
    assert found["no pruning"]["trees"] == after["trees"] == 40 * 300
    assert during["trees"] == pytest.approx(saved["asked during training"][1]["trees"], rel=0.05)
    for method, result in found.items():
        assert result["validation"] == pytest.approx(saved[method][1]["validation"], abs=0.02), method


def _close(saved, found) -> bool:
    if isinstance(saved, float):
        return found == pytest.approx(saved, rel=0.001, abs=0.0002)
    return found == saved


def _flat(value, name=""):
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in _flat(item, f"{name}/{key}").items()}
    if isinstance(value, list):
        return {f"{name}/length": len(value)} | {
            k: v for i, item in enumerate(value) for k, v in _flat(item, f"{name}/{i}").items()
        }
    return {name: value}
