"""Lab 2, pruning: 20 divisions of the data, three searches on each. About 20 minutes of processor time.

python labs/02_pruning/search.py
"""

from pathlib import Path

from joblib import Parallel, delayed

from mlopslab import data, pruning, report

SAVED = Path(__file__).with_name("searches.json")
DIVISIONS = 20


def one(method: str, number: int) -> dict:
    """Division and search share one number, so the methods can be compared in pairs."""
    result = pruning.search(method, pruning.divide(*data.read(), seed=number), number)
    if number or method != "asked during training":  # trees of single trials are needed only for the chart
        del result["trained"]
    return result


def main() -> None:
    jobs = [delayed(one)(method, number) for method in pruning.METHODS for number in range(DIVISIONS)]
    results = Parallel(n_jobs=-2, verbose=5)(jobs)
    saved = {name: results[i * DIVISIONS : (i + 1) * DIVISIONS] for i, name in enumerate(pruning.METHODS)}
    report.save_rows(SAVED, saved)


if __name__ == "__main__":
    main()
