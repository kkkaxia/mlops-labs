# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow [SemVer](https://semver.org/).

## [1.0.0] - 2026-12-24

### Changed

- Separate scripts became one package, `mlopslab`, and one DVC pipeline: `prepare`, `train`, `evaluate`. It gives the numbers of the first version of lab 3,
  accuracy 0.9580 and F1 0.9547.
- Tuning is judged on 50 divisions of the data instead of one. The gain on new rows is -0.4 ± 1.1 points, within noise, so a small gain is not excluded. In the
  first version cross-validation went from 0.9538 to 0.9626, and the test gave 0.9561 both times.
- One list of packages in `pyproject.toml` replaces `requirements.txt` and `environment.yml`, which had different versions of pandas.

### Fixed

- Lab 1: `housing.csv` had a DVC storage on one computer. Now it is built from a public archive, with the same MD5 as in class.
- Lab 2: the search had no seed. With 20 seeds the best cross-validation score is between 0.960 and 0.969, and every seed has another winner.
- Lab 2: pruning asked whether to stop after all 300 trees had been trained. In 20 searches it trained 240 000 trees, as many as without pruning. Now it trains
  139 065 and finds the same winners.
- Lab 2: `pruning.py` ended with lines pasted from the instructions and did not start.
- Lab 3: the address of the MLflow server was in the code. Without the server the script stopped after about four minutes. Now runs go to a local folder, and
  `MLFLOW_TRACKING_URI` names a server.

### Added

- California Housing as a second table, where tuning gives a real gain of 0.9 ± 0.4 points of R2.
- Tables with random answers, where the right score is known: 50%.
- A check of which stages DVC runs in seven steps, compared with the graph of the pipeline.
- 60 runs in MLflow that show how much the division of the data changes a result.
- Tests with answers calculated by hand. The labs are run again and must give the saved numbers. The long searches are repeated only in part: one division of
  pruning and four winners of tuning.
- A CI job with the lowest versions from `pyproject.toml`.
- An animation of one search and the results of all 50, drawn from the saved trials.
- A notebook, README in English and Polish.

## [0.1.0] - 2026-12-11

- Files of labs 1 to 3 from the course.
