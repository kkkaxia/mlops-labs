"""Lab 2: does the search for parameters help on data it has not seen? The searches are read from searches.json.

python labs/02_tuning/run.py       # a few seconds
python labs/02_tuning/search.py    # repeats the searches, one to three hours of processor time
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mlopslab import report
from mlopslab import style as kz
from mlopslab.evaluate import compare

HERE = Path(__file__).parent
POINTS = 100  # results are shown in percentage points
RATIO = 1 / 4  # test rows for one training row, the same in every division into five folds


def column(rows: list[dict], name: str) -> np.ndarray:
    return np.array([row[name] for row in rows])


def nested(rows: list[dict], digits: int = 5) -> dict:
    """Every row comes from its own division, so the differences are paired and get the corrected interval."""
    cv_gain = column(rows, "cv_tuned") - column(rows, "cv_default")
    gain = column(rows, "test_tuned") - column(rows, "test_default")
    better = np.sign(np.round(column(rows, "test_tuned") - column(rows, "test_default"), digits))
    return {
        "divisions": len(rows),
        "default, new rows": float(column(rows, "test_default").mean()),
        "tuned, new rows": float(column(rows, "test_tuned").mean()),
        "tuned, own cross-validation": float(column(rows, "cv_tuned").mean()),
        # The highest of many trials cannot be tested like a usual mean, so only its spread is given.
        "gain in cross-validation": {"mean": float(cv_gain.mean()), "standard deviation": float(cv_gain.std(ddof=1))},
        "gain on new rows": compare(0 * gain, gain, test_to_train=RATIO).report(),
        "gain lost on new rows": compare(gain, cv_gain, test_to_train=RATIO).report(),
        "winners by max_features": dict(Counter(str(row["params"]["max_features"]) for row in rows).most_common()),
        "tuned better, equal, worse": [int((better == sign).sum()) for sign in (1, 0, -1)],
    }


def one_division(rows: list[dict]) -> dict:
    """The division of the first version. Only the seed of the search changes, so no interval is given."""
    test = column(rows, "test_tuned")
    return {
        "searches": len(rows),
        "cv default": rows[0]["cv_default"],
        "test default": rows[0]["test_default"],
        "cv tuned, lowest and highest": [float(f(column(rows, "cv_tuned"))) for f in (min, max)],
        "test tuned, lowest and highest": [float(f(test)) for f in (min, max)],
        "test the same as default": int(np.isclose(test, rows[0]["test_default"]).sum()),
        "different winners": len({json.dumps(row["params"]) for row in rows}),
    }


def random_answers(rows: list[dict]) -> dict:
    """Tables are independent of each other here, so the usual interval of the mean is enough."""
    best = column(rows, "cv_tuned")
    return {
        "tables": len(rows),
        "right answer": 0.5,
        "best cross-validation score": float(best.mean()),
        "highest of all": float(best.max()),
        "margin": float(1.96 * best.std(ddof=1) / np.sqrt(len(best))),
        "winner on new rows": float(column(rows, "test_tuned").mean()),
    }


def main() -> None:
    kz.use()
    saved = json.loads((HERE / "searches.json").read_text(encoding="utf-8"))
    results = {
        "tumours": nested(saved["tumours"]),
        "houses": nested(saved["houses"]),
        "one division": one_division(saved["seeds"]),
        "random answers": random_answers(saved["noise"]),
    }
    chart(saved)
    report.save(HERE, results)


def chart(saved: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, gridspec_kw={"wspace": 0.1})
    parts = [("tumours", "569 tumours, accuracy"), ("houses", "20 640 districts, R2")]
    for ax, (name, label) in zip(axes, parts, strict=True):
        spread(ax, saved[name])
        kz.tag(ax, label, dark=name == "tumours")
    axes[1].set_yticklabels([])
    kz.heading(
        fig,
        "The gain of Optuna is confirmed on 20 640 districts, not on 569 tumours",
        "Small dots: divisions, each with its own search. Lines: standard deviation (blue), 95% interval (orange).",
        x=axes[0].get_position().x0 - 0.125,
        y=0.97,
    )
    kz.save(fig, HERE / "figure.png")


def spread(ax, rows: list[dict]) -> None:
    """Differences for every division, their mean and the line around it: in cross-validation and on new rows."""
    rng = np.random.default_rng(0)
    found = nested(rows)
    lines = [
        ("cv", found["gain in cross-validation"], "standard deviation"),
        ("test", found["gain on new rows"], "margin"),
    ]
    for y, (kind, gain, around) in enumerate(lines):
        difference = (column(rows, f"{kind}_tuned") - column(rows, f"{kind}_default")) * POINTS
        mean, reach = gain["mean"] * POINTS, gain[around] * POINTS
        color = kz.SERIES[y]
        ax.scatter(difference, y + 0.16 + rng.uniform(0, 0.22, len(difference)), s=22, color=color, alpha=0.45, lw=0)
        ax.plot([mean - reach, mean + reach], [y - 0.04] * 2, color=color, linewidth=3)
        ax.plot(mean, y - 0.04, "o", color=color, markersize=11)
        ax.text(mean + reach + 0.15, y - 0.04, f"{mean:+.1f} ± {reach:.1f}", va="center", color=kz.INK, fontsize=12,
                fontweight="semibold")  # fmt: skip
    ax.axvline(0, color=kz.INK, linewidth=0.9, zorder=0.5)
    ax.set(ylim=(1.55, -0.45), xlabel="tuned minus default, percentage points")
    ax.set_yticks([0.1, 1.1], ["in the search itself", "on new rows"], color=kz.INK, fontsize=12)
    ax.spines["left"].set_visible(False)


if __name__ == "__main__":
    main()
