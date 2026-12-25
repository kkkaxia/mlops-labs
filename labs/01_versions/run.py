"""Lab 1: which stages DVC runs again after a change, compared with what the graph of the pipeline says.

python labs/01_versions/run.py
"""

import hashlib
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

from mlopslab import housing, report
from mlopslab import style as kz
from mlopslab.versions import STAGES, Copy

HERE = Path(__file__).parent


def deeper(copy: Copy) -> None:
    copy.edit("params.yaml", lambda text: text.replace("max_depth: 6", "max_depth: 4"))


def shallower(copy: Copy) -> None:
    copy.edit("params.yaml", lambda text: text.replace("max_depth: 4", "max_depth: 6"))


def one_value(copy: Copy) -> None:
    copy.edit("data/breast_cancer.csv", lambda text: text.replace("17.99,", "17.98,", 1))


def comment(copy: Copy) -> None:
    copy.edit("src/mlopslab/stages/train.py", lambda text: text + "# a comment\n")


def lost_model(copy: Copy) -> None:
    (copy.folder / "models" / "forest.joblib").unlink()


# Change, what does it, stages that should start. Changes are made one after another in the same copy.
# After max_depth goes back to 6, DVC takes the model from its cache. The outputs of evaluate are kept in git and not
# in the cache (cache: false), so this stage has to run again.
STEPS = [
    ("first run", lambda copy: None, ["prepare", "train", "evaluate"]),
    ("no change", lambda copy: None, []),
    ("max_depth from 6 to 4", deeper, ["train", "evaluate"]),
    ("max_depth back to 6", shallower, ["evaluate"]),
    ("a comment in train.py", comment, ["train"]),
    ("the model file deleted", lost_model, []),
    ("one number in the data", one_value, ["prepare", "train", "evaluate"]),
]


def chart(rows: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, row in enumerate(rows.values()):
        for j, stage in enumerate(STAGES):
            ran = stage in row["started"]
            ax.barh(i, 0.94, left=j + 0.03, height=0.8, color=kz.SERIES[1] if ran else kz.GRID)
            ax.text(j + 0.5, i, "runs" if ran else "skipped", ha="center", va="center_baseline",
                    color="white" if ran else kz.MUTED, fontweight="semibold" if ran else "normal")  # fmt: skip
    ax.set_yticks(range(len(rows)), rows, color=kz.INK, fontsize=12)
    ax.set_xticks([j + 0.5 for j in range(len(STAGES))], STAGES, color=kz.INK, fontsize=12)
    ax.xaxis.tick_top()
    ax.invert_yaxis()
    ax.set(xlim=(0, len(STAGES)))
    for side in ("left", "top", "bottom"):
        ax.spines[side].set_visible(False)
    kz.heading(
        fig,
        "Only the stages that a change can reach are run again",
        "Changes made one after another in a copy of the repository, each followed by dvc repro.",
        x=ax.get_position().x0 - 0.17,
        y=0.95,
    )
    kz.save(fig, HERE / "figure.png")


def main() -> None:
    kz.use()
    rows = {}
    with tempfile.TemporaryDirectory() as folder:
        copy = Copy(Path(folder))
        for name, change, expected in STEPS:
            change(copy)
            started = copy.repro()
            rows[name] = {
                "started": started,
                "as expected": started == expected,
                "accuracy": json.loads((copy.folder / "metrics.json").read_text(encoding="utf-8"))["accuracy"],
            }
    chart(rows)
    table = housing.fetch().read_bytes()
    report.save(
        HERE,
        {
            "changes": rows,
            "housing.csv": {
                "rows": table.count(b"\n") - 1,
                "md5": hashlib.md5(table).hexdigest(),
                "same as in class": hashlib.md5(table).hexdigest() == housing.FILE_MD5,
            },
        },
    )


if __name__ == "__main__":
    main()
