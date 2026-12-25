<a id="readme-top"></a>

<p align="right"><b>English</b> | <a href="README.pl.md">Polski</a></p>

<img src="docs/banner.png" alt="Banner with the title and a chart: tuning gains 0.6 points inside the search and loses 0.4 points on new rows, within noise" width="100%">

[![CI](https://img.shields.io/github/actions/workflow/status/kkkaxia/mlops-labs/ci.yml?style=for-the-badge&label=tests&color=1e2648)](https://github.com/kkkaxia/mlops-labs/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-1e2648?style=for-the-badge)
[![License: MIT](https://img.shields.io/badge/license-MIT-b5470f?style=for-the-badge)](LICENSE)

# MLOps labs

One command, `dvc repro --force`, prepares the data, trains a model, calculates its metrics and saves the run in MLflow. Anyone who runs it gets the same numbers.
The labs then measure what Optuna adds to this model: 50 trials raise the score inside the search by 0.6 points, but new data do not
confirm this gain. On a table 36 times larger they do.

[Labs](#labs) | [Tuning](#does-tuning-help) | [Mistakes found](#mistakes-found-while-rewriting) | [Run it](#run-it) | [Structure](#structure)

## Labs

<table>
<tr>
<td width="50%"><a href="labs/01_versions/README.md"><img src="docs/cards/01_versions.png" alt="Which of three stages run again after four kinds of changes" width="100%"></a><br><b><a href="labs/01_versions/README.md">1. Versions of data and stages</a></b><br>DVC repeats only the stages that a change can reach. Seven steps, checked against the graph of the pipeline.</td>
<td width="50%"><a href="labs/02_tuning/README.md"><img src="docs/cards/02_tuning.png" alt="Gain from tuning: +0.6 in the search, -0.4 on new rows" width="100%"></a><br><b><a href="labs/02_tuning/README.md">2. Tuning with Optuna</a></b><br>100 searches: 50 divisions of 569 tumours, 10 of 20 640 districts, 20 seeds, 20 tables of random answers.</td>
</tr>
<tr>
<td><a href="labs/02_pruning/README.md"><img src="docs/cards/02_pruning.png" alt="Trees trained: 100% without pruning, 100% in the first version, 58% now" width="100%"></a><br><b><a href="labs/02_pruning/README.md">2. Stopping weak trials</a></b><br>Pruning trains 42% fewer trees. In the first version it saved none, because it asked after the training.</td>
<td><a href="labs/03_tracking/README.md"><img src="docs/cards/03_tracking.png" alt="Wrong answers: always 6 with other seeds, from 1 to 10 with other divisions" width="100%"></a><br><b><a href="labs/03_tracking/README.md">3. Runs in MLflow</a></b><br>The same settings give 93.0% or 99.3%, depending on the division of the data.</td>
</tr>
</table>

## Does tuning help?

Optuna shows the best cross-validation score it has found. This is the highest of 50 numbers, so a part of it is luck. To see how much is left, every
division of the data (a train/test split) gets its own search, and the winner is compared with the default random forest on rows that the search did not use.

<img src="docs/tuning.gif" alt="Animation of 50 trials of Optuna on 569 tumours: the best score in the search rises to 0.7 points above the default forest, on new rows the same forests end at 0.0. In all 50 searches: +0.6 ± 0.5 in the search, -0.4 ± 1.1 on new rows" width="100%">

Left: the first of seven searches whose gains are equally close to the average. Both tables are in [lab 2](labs/02_tuning/README.md).

- **569 tumours:** the search gains 0.6 points of accuracy for itself. On new rows the difference is -0.4 ± 1.1 points, within noise. A small gain is
  not excluded.
- **20 640 districts of California:** the gain on new rows is 0.9 ± 0.4 points of R2, in all 10 divisions. The method can find a gain when there is one.
- **Random answers:** the right score is 50%, the search reports 54.5% on average.

"Within noise" means that the difference is smaller than half the width of its 95% interval. The [notebook](notebooks/tour.ipynb) shows this step by step.

## Mistakes found while rewriting

Every effect was repeated by running the first version or its settings. The numbers of lab 2 are from the table of 569 tumours.

| Lab | Mistake | Effect | Now |
|---|---|---|---|
| 1 | data under DVC with a storage on one computer | nobody else could get `housing.csv` | download script, MD5 the same as in class |
| 1 | two lists of packages | pandas 3.0.6 in one, 3.1.0 in the other | one list, its lowest versions tested |
| 2 | search without a seed, judged on one division | 20 seeds gave 20 different winners | fixed seeds, 50 divisions |
| 2 | question whether to stop asked after training | 377 of 800 trials "pruned", no tree saved | asked after every tree, 42% fewer trees |
| 2 | lines pasted from the instructions into `pruning.py` | `SyntaxError`, the file did not start | removed |
| 3 | address of a server in the code | without the server an error after about four minutes | local folder, server in a variable |

## Run it

```bash
git clone https://github.com/kkkaxia/mlops-labs.git
cd mlops-labs
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
dvc repro --force
```

This takes a few seconds and must give the metrics saved in [`metrics.json`](metrics.json). The results are kept in git, so without `--force` a fresh clone would
skip the last stage. After that, plain `dvc repro` runs only what has changed. Settings are in
[`params.yaml`](params.yaml). No server and no account is needed. Runs are visible after
`mlflow ui --port 5050 --backend-store-uri sqlite:///mlflow/mlflow.db`.

Every lab has its own script, for example `python labs/01_versions/run.py`, which writes `figure.png` and `results.json` next to itself. Labs 1 and 2 download
California Housing once (0.4 MB).

Tests: `pytest`, a few minutes. They run the labs again and compare the numbers with the saved ones. The searches of lab 2 take hours, so their results are
saved: the tests repeat one division of pruning, score four saved winners again and check that the other rows are possible. The notebook is checked with
`pytest --nbmake notebooks`.

## Structure

```text
dvc.yaml, params.yaml    stages of the pipeline and their settings
labs/                    one folder per lab: page, script, figure, numbers
notebooks/               one notebook, the tuning question step by step
src/mlopslab/
  stages/                prepare, train, evaluate
  tracking.py            metrics and MLflow
  tuning.py, pruning.py  searches with Optuna
  evaluate.py            difference of two scores with its interval
  versions.py            runs the pipeline in a copy and tells which stages started
  data.py, housing.py    the two tables
data/                    one open table, sources and licences
tests/                   small examples with known answers
```

## Limitations

- Everything runs on one computer. There is no shared storage, no model registry and no deployment.
- Only random forests were tuned, with the ranges from class. Another model could gain more on the small table.
- Neighbouring districts can be on both sides of a division, so R2 for a new region would probably be lower. The comparison of two forests is fair, because
  both get the same rows.

## About

Coursework from Cloud Infrastructure and MLOps at Lublin University of Technology, autumn 2026. The first versions are in the
[history](https://github.com/kkkaxia/mlops-labs/commits/main), the code was rewritten in December 2026.
Data and licences are listed in [`data/README.md`](data/README.md).

Contact: [mail@kkkaxia.com](mailto:mail@kkkaxia.com), [LinkedIn](https://www.linkedin.com/in/kateryna-zinchuk-951a0134a)

<p align="right">(<a href="#readme-top">back to top</a>)</p>
