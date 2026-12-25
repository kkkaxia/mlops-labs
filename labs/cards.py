"""Draws the pictures for the table in the main README, all of the same size, from the saved results.

python labs/cards.py
"""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

from mlopslab import report
from mlopslab import style as kz
from mlopslab.versions import STAGES

LABS = Path(__file__).parent
OUT = LABS.parent / "docs" / "cards"
WIDTH, HEIGHT, DPI = 900, 600, 150


def card(name: str, draw, box: tuple[float, float, float, float]) -> None:
    """One picture; box is the place of the axes in fractions of the card."""
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI))
    ax = fig.add_axes(box)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set(xticks=[], yticks=[])
    draw(ax)
    fig.savefig(OUT / f"{name}.png", dpi=DPI)
    plt.close(fig)


def stages(ax) -> None:
    changes = report.load(LABS / "01_versions")["changes"]
    rows = {"nothing": "no change", "a comment": "a comment in train.py", "max_depth": "max_depth from 6 to 4",
            "the data": "one number in the data"}  # fmt: skip
    for i, name in enumerate(rows.values()):
        for j, stage in enumerate(STAGES):
            ran = stage in changes[name]["started"]
            ax.barh(i, 0.92, left=j + 0.04, height=0.84, color=kz.SERIES[1] if ran else kz.GRID)
    ax.set(xlim=(0, 3), ylim=(3.5, -0.5))
    ax.set_yticks(range(4), rows, fontsize=16, color=kz.INK)
    ax.set_xticks([0.5, 1.5, 2.5], STAGES, fontsize=16, color=kz.INK)
    ax.text(-0.02, 1.05, "changed:", transform=ax.transAxes, ha="right", fontsize=13, color=kz.MUTED)
    ax.text(0.015, 1.05, "runs again", transform=ax.transAxes, fontsize=13, color=kz.SERIES[1], fontweight="semibold")


def gains(ax, *, size: float = 24) -> None:
    found = report.load(LABS / "02_tuning")["tumours"]
    rows = [
        ("in the search", "gain in cross-validation", "standard deviation"),
        ("on new rows", "gain on new rows", "margin"),
    ]
    for y, (label, name, around) in enumerate(rows):
        mean, margin = found[name]["mean"] * 100, found[name][around] * 100
        color = kz.SERIES[y]
        ax.plot([mean - margin, mean + margin], [y, y], color=color, linewidth=size / 4, solid_capstyle="butt")
        ax.plot(mean, y, "o", color=color, markersize=size / 1.3)
        ax.text(mean, y - 0.2, f"{mean:+.1f}", ha="center", fontsize=size, fontweight="semibold", color=color)
        ax.text(-2.05, y - 0.31, label, fontsize=size * 0.62, color=kz.INK)
    ax.axvline(0, color=kz.INK, linewidth=1.2, zorder=0)
    ax.text(0.06, 1.42, "default forest", fontsize=size * 0.5, color=kz.MUTED)
    ax.set(xlim=(-2.05, 1.6), ylim=(1.5, -0.55))


def trees(ax) -> None:
    methods = report.load(LABS / "02_pruning")["methods"]
    shares = [row["trees compared with no pruning"] * 100 for row in methods.values()]
    names = ["no pruning", "first version", "now"]
    for x, (name, share) in enumerate(zip(names, shares, strict=True)):
        ax.bar(x, share, width=0.62, color=kz.SERIES[1] if x == 2 else kz.QUIET)
        ax.text(x, share + 2.5, f"{share:.0f}%", ha="center", fontsize=24, fontweight="semibold",
                color=kz.SERIES[1] if x == 2 else kz.INK)  # fmt: skip
        ax.text(x, -4, name, ha="center", va="top", fontsize=16, color=kz.INK)
    ax.set(ylim=(0, 118), xlim=(-0.45, 2.45))
    ax.text(0, 1.03, "trees trained", transform=ax.transAxes, fontsize=14, color=kz.MUTED)


def divisions(ax) -> None:
    wrong = report.load(LABS / "03_tracking")["wrong answers"]
    for y, (label, name) in enumerate(
        {"other seeds": "seed of the forest", "other divisions": "division of the data"}.items()
    ):
        values = Counter(wrong[name])
        ax.plot([min(values), max(values)], [y, y], color=kz.QUIET, linewidth=3, zorder=1)
        ax.scatter(values.keys(), [y] * len(values), s=[260 + 60 * n for n in values.values()],
                   color=kz.SERIES[y], linewidth=0, zorder=2)  # fmt: skip
        ax.text(0.5, y - 0.36, label, fontsize=17, color=kz.INK)
    ax.set(xlim=(0.4, 10.6), ylim=(1.45, -0.6), xticks=[1, 6, 10])
    ax.tick_params(axis="x", labelsize=16)
    ax.set_xlabel("wrong answers out of 143", fontsize=14)


def main() -> None:
    kz.use()
    OUT.mkdir(parents=True, exist_ok=True)
    card("01_versions", stages, (0.25, 0.1, 0.72, 0.76))
    card("02_tuning", gains, (0.05, 0.03, 0.9, 0.94))
    card("02_pruning", trees, (0.05, 0.14, 0.9, 0.76))
    card("03_tracking", divisions, (0.06, 0.2, 0.88, 0.77))


if __name__ == "__main__":
    main()
