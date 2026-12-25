"""Draws docs/tuning.gif: one search trial by trial, then the results of all 50 searches.

python labs/02_tuning/animation.py         # a few seconds, reads searches.json
python labs/02_tuning/search.py trials     # repeats the search that is shown, about a minute
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from mlopslab import data
from mlopslab import style as kz
from mlopslab.evaluate import compare

SAVED = Path(__file__).with_name("searches.json")
OUT = data.ROOT / "docs" / "tuning.gif"
WIDTH, HEIGHT, DPI = 900, 500, 100
POINTS = 100  # results are shown in percentage points
FIRST, TRIAL, PAUSE, STEP, LAST = 1200, 90, 700, 100, 2800  # how long frames stay, in milliseconds
STEPS = 10  # frames in which the 50 divisions appear
TITLE = "The search finds a better score, new rows do not confirm it"
NOTE = "Accuracy, 569 tumours. Grey: single trials. Lines: standard deviation (blue), 95% interval (orange)."
WAYS = [("cv", "in the search", kz.SERIES[0]), ("test", "on new rows", kz.SERIES[1])]


def gains(rows: list[dict], kind: str) -> np.ndarray:
    return np.array([row[f"{kind}_tuned"] - row[f"{kind}_default"] for row in rows]) * POINTS


def frame(saved: dict, trials: int, divisions: int) -> Image.Image:
    """The picture after a number of trials of the left search and with a number of divisions on the right."""
    one = saved["trials"][0]
    tried = (np.array(one["cv"]) - one["cv_default"]) * POINTS
    lines = {
        "cv": np.maximum.accumulate(tried),
        "test": (np.array(one["test_of_best"]) - one["test_default"]) * POINTS,
    }
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI)
    left, right = fig.add_axes((0.085, 0.13, 0.53, 0.6)), fig.add_axes((0.66, 0.13, 0.32, 0.6))
    x = np.arange(1, trials + 1)
    left.scatter(x, tried[:trials], s=26, color=kz.QUIET, lw=0)
    for kind, label, color in WAYS:
        now = lines[kind][trials - 1]
        left.step(x, lines[kind][:trials], where="post", color=color, linewidth=2.6)
        left.plot(trials, now, "o", color=color, markersize=9)
        value = f"{now:+.1f}" if abs(now) > 0.05 else "0.0"
        left.text(51, 1.5 if kind == "cv" else -1.5, f"{label} {value}", ha="right", va="center",
                  color=color, fontsize=13, fontweight="semibold")  # fmt: skip
    left.set(xlim=(0, 52), xticks=[1, 10, 20, 30, 40, 50], xlabel="trial of Optuna")
    left.set_ylabel("points above the default forest")
    kz.tag(left, "one search")

    rng = np.random.default_rng(0)
    for place, (kind, _, color) in enumerate(WAYS):
        found, shift = gains(saved["tumours"], kind), rng.uniform(-0.2, 0.2, len(saved["tumours"]))
        right.scatter(place + shift[:divisions], found[:divisions], s=20, color=color, alpha=0.45, lw=0)
        if divisions == len(found):
            interval = compare(0 * found, found, test_to_train=1 / 4)
            reach = found.std(ddof=1) if kind == "cv" else interval.margin
            right.errorbar(place + 0.36, found.mean(), yerr=reach, fmt="o", color=color, markersize=9, linewidth=3)
            right.text(place + 0.1, 3.5, f"{found.mean():+.1f} ± {reach:.1f}", ha="center", va="center",
                       fontsize=13, fontweight="semibold", color=color)  # fmt: skip
    right.set(xlim=(-0.45, 1.6), xticks=[0.1, 1.1], yticklabels=[])
    right.set_xticklabels([label for _, label, _ in WAYS])
    kz.tag(right, "all 50 searches", dark=False)
    for ax in (left, right):
        ax.set(ylim=(-5, 4), yticks=range(-4, 4))
        ax.axhline(0, color=kz.INK, linewidth=0.9, zorder=0.5)
        ax.grid(axis="y")
    fig.text(0.02, 0.925, TITLE, fontsize=16, fontweight="semibold", color=kz.INK)
    fig.text(0.02, 0.865, NOTE, fontsize=10, color=kz.MUTED)
    fig.canvas.draw()
    picture = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return picture


def main() -> None:
    plt.switch_backend("agg")  # a window on a dense screen would double the size
    kz.use()
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    every, trials = len(saved["tumours"]), len(saved["trials"][0]["cv"])
    whole = frame(saved, trials, every)  # also the first frame, because some readers show only that one
    shown = [(whole, FIRST)]
    shown += [(frame(saved, n, 0), TRIAL) for n in range(1, trials)] + [(frame(saved, trials, 0), PAUSE)]
    shown += [(frame(saved, trials, every * n // STEPS), STEP) for n in range(1, STEPS)] + [(whole, LAST)]
    palette = whole.quantize(96, dither=Image.Dither.NONE)
    frames = [picture.quantize(palette=palette, dither=Image.Dither.NONE) for picture, _ in shown]
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=[time for _, time in shown], loop=0)
    print(f"{OUT.name}: {OUT.stat().st_size / 1e6:.2f} MB, {sum(time for _, time in shown) / 1000:.1f} s")


if __name__ == "__main__":
    main()
