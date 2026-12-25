"""Is one score better than another, or is the difference within noise?"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt

import numpy as np
from scipy.stats import t as student


@dataclass(frozen=True)
class Difference:
    """Mean difference of two sets of scores with half the width of its 95% interval."""

    mean: float
    margin: float

    @property
    def within_noise(self) -> bool:
        return abs(self.mean) <= self.margin

    def report(self) -> dict:
        return {**asdict(self), "verdict": "within noise" if self.within_noise else "larger than noise"}


def compare(first, second, *, test_to_train: float) -> Difference:
    """How much the second set of scores is higher than the first. Both come from the same splits.

    Training parts of repeated splits overlap, so the usual standard error is far too small. The variance is
    therefore multiplied by 1/n + test rows / training rows, the correction of Nadeau and Bengio (2003).
    With five folds the ratio is 1/4.
    """
    difference = np.asarray(second, dtype=float) - np.asarray(first, dtype=float)
    n = len(difference)
    error = sqrt(difference.var(ddof=1) * (1 / n + test_to_train))
    return Difference(float(difference.mean()), float(error * student.ppf(0.975, n - 1)))


def share_interval(right: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of Wilson for a share, for example for accuracy on a test part."""
    share, spread = right / total, z * z / total
    middle = share + spread / 2
    reach = z * sqrt((share * (1 - share) + spread / 4) / total)
    return (middle - reach) / (1 + spread), (middle + reach) / (1 + spread)
