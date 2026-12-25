"""The numbers in both READMEs and on the lab pages are the ones from results.json."""

from pathlib import Path

import pytest

from mlopslab import report

ROOT = Path(__file__).parents[1]
RESULTS = {
    folder.name: report.load(folder) for folder in (ROOT / "labs").iterdir() if (folder / "results.json").exists()
}


def gain(found: dict) -> str:
    return f"{found['mean'] * 100:.1f} ± {found['margin'] * 100:.1f}"


def numbers() -> dict[str, list[str]]:
    """Fragments that must be present in the texts, by the lab they come from."""
    tuning, pruning, runs = (RESULTS[name] for name in ("02_tuning", "02_pruning", "03_tracking"))
    asked = pruning["methods"]["asked during training"]
    share = asked["trees compared with no pruning"]
    division = runs["accuracy"]["division of the data"]
    return {
        "02_tuning": [
            gain(tuning["tumours"]["gain on new rows"]),
            gain(tuning["houses"]["gain on new rows"]),
            f"{tuning['tumours']['gain in cross-validation']['mean'] * 100:.1f}",
            f"{tuning['random answers']['best cross-validation score'] + 1e-6:.1%}",  # saved as 0.5445, exactly 0.54451
        ],
        "02_pruning": [
            f"{share:.0%}",
            f"{1 - share:.0%}",
            f"{asked['trials stopped in all searches']}",
        ],
        "03_tracking": [f"{division['lowest']:.1%}", f"{division['highest']:.1%}"],
    }


@pytest.mark.parametrize("name", ["README.md", "README.pl.md"])
def test_main_page_has_the_saved_numbers(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    wanted = [part.replace(".", ",") if name.endswith("pl.md") else part for lab in numbers().values() for part in lab]
    assert [part for part in wanted if part not in text] == []


@pytest.mark.parametrize("lab", list(numbers()))
def test_lab_page_has_the_saved_numbers(lab):
    text = (ROOT / "labs" / lab / "README.md").read_text(encoding="utf-8")
    if lab == "02_tuning":
        for table in ("tumours", "houses"):
            found = RESULTS[lab][table]
            inside = found["gain in cross-validation"]
            assert f"{inside['mean'] * 100:.1f} ± {inside['standard deviation'] * 100:.1f}" in text
            lost = found["gain lost on new rows"]
            assert f"{lost['mean'] * 100:.2f} ± {lost['margin'] * 100:.2f}" in text
    if lab == "02_pruning":
        assert gain(RESULTS[lab]["pruned minus full, new rows"]) in text
        times = [row["processor time compared with no pruning"] for row in RESULTS[lab]["methods"].values()]
        assert "| processor time | " + " | ".join(f"{time:.0%}" for time in times) + " |" in text
        trees = RESULTS[lab]["methods"]["asked during training"]["trees in all searches"]
        assert f"{trees:,}".replace(",", " ") in text
    assert [part for part in numbers()[lab] if part not in text] == []


def test_verdicts_in_the_texts():
    tuning, pruning = RESULTS["02_tuning"], RESULTS["02_pruning"]
    assert tuning["tumours"]["gain on new rows"]["verdict"] == "within noise"
    assert tuning["houses"]["gain on new rows"]["verdict"] == "larger than noise"
    assert pruning["pruned minus full, new rows"]["verdict"] == "within noise"
    assert tuning["tumours"]["tuned better, equal, worse"] == [8, 17, 25]
    assert tuning["one division"]["different winners"] == 20
