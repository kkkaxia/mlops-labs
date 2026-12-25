"""Lab 2, pruning: how much training is saved by stopping weak trials, and does the result change.

python labs/02_pruning/run.py       # a few seconds
python labs/02_pruning/search.py    # repeats the searches, about 20 minutes of processor time
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mlopslab import data, pruning, report
from mlopslab import style as kz
from mlopslab.evaluate import compare

HERE = Path(__file__).parent


def column(rows: list[dict], name: str) -> np.ndarray:
    return np.array([row[name] for row in rows])


def main() -> None:
    kz.use()
    saved = json.loads((HERE / "searches.json").read_text(encoding="utf-8"))
    full, late, early = (saved[name] for name in pruning.METHODS)
    parts = pruning.divide(*data.read())
    ratio = len(parts.test[1]) / len(parts.train[1])  # 114 / 341, the validation part has 114 rows as well
    results = {
        "divisions": len(full),
        "trials in a search": pruning.TRIALS,
        "methods": {
            name: {
                "trees in all searches": int(column(rows, "trees").sum()),
                "trials stopped in all searches": int(column(rows, "stopped").sum()),
                "trees compared with no pruning": float(column(rows, "trees").sum() / column(full, "trees").sum()),
                "processor time compared with no pruning": float(
                    column(rows, "seconds").sum() / column(full, "seconds").sum()
                ),
                "validation": float(column(rows, "validation").mean()),
                "new rows": float(column(rows, "test").mean()),
            }
            for name, rows in saved.items()
        },
        "first search, trials stopped at 21 trees": early[0]["trained"].count(21),
        "fewest and most trees in one search": [int(f(column(early, "trees"))) for f in (min, max)],
        "pruned minus full, validation": compare(
            column(full, "validation"), column(early, "validation"), test_to_train=ratio
        ).report(),
        "pruned minus full, new rows": compare(
            column(full, "test"), column(early, "test"), test_to_train=ratio
        ).report(),
        "searches with the same winner as without pruning": sum(
            a["params"] == b["params"] for a, b in zip(full, early, strict=True)
        ),
        "searches with the same winner whenever asked": sum(
            a["params"] == b["params"] for a, b in zip(late, early, strict=True)
        ),
    }
    chart(early[0]["trained"], results["methods"])
    report.save(HERE, results)


def chart(trained: list[int], methods: dict[str, dict]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.4), width_ratios=[1.5, 1], gridspec_kw={"wspace": 0.5})
    colors = [kz.SERIES[0] if trees == pruning.TREES else kz.SERIES[1] for trees in trained]
    left.bar(range(1, len(trained) + 1), trained, width=0.72, color=colors)
    left.set(xlabel="trial", ylabel="trees trained", xlim=(0.2, len(trained) + 0.8), yticks=[0, 100, 200, 300])
    left.set_xticks([1, 10, 20, 30, 40])
    left.grid(axis="y")
    kz.tag(left, "one search, asked during training")
    shares = [row["trees compared with no pruning"] * 100 for row in methods.values()]
    kz.hbar(right, methods, shares, highlight=["asked during training"], fmt="{:.0f}%")
    kz.tag(right, "trees trained, 20 searches", dark=False)
    kz.heading(
        fig,
        "Stopping weak trials saves training only when it happens during training",
        "Orange trials were stopped by the median rule, which is asked for the first time after 21 trees.",
        x=left.get_position().x0 - 0.05,
        y=0.98,
    )
    kz.save(fig, HERE / "figure.png")


if __name__ == "__main__":
    main()
