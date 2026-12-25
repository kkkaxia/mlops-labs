# Lab 1: versions of data and stages

Data under DVC, and a pipeline that repeats only the stages touched by a change.

![Table of seven steps and three stages: a changed setting runs train and evaluate, a comment runs only train, a changed number runs everything](figure.png)

## What came out

The pipeline has three stages: `prepare` divides the table, `train` builds the forest, `evaluate` calculates the metrics and adds a run to MLflow. The
stages that should start after each change were written down in [`run.py`](run.py) from the graph in [`dvc.yaml`](../../dvc.yaml), and then compared with
what `dvc repro` really started. All seven steps agree.

- With no change nothing is calculated.
- A comment in `train.py` runs `train` again, because DVC compares files and does not know what a comment is. The new model is identical byte for byte,
  so `evaluate` is skipped.
- A deleted model comes back from the cache without training.
- When `max_depth` returns to its old value, the model also comes from the cache, but `evaluate` runs again. Its outputs are small and kept in git
  (`cache: false`), and DVC restores a stage from the cache only when all its outputs are there. This was missed
  at first and showed up in the comparison.
- One number changed in the data (17.99 to 17.98) runs all three stages. Accuracy stays the same, but the change is recorded.

## The data from class

In class `housing.csv` was put under DVC with a storage in the temporary folder of one computer. Nobody else could download it. Now
`python -m mlopslab.housing` builds the table from a public archive. Its MD5 is `ca5b757f0729c68d74d05bf9d9ca8486`, the same as in the `.dvc` file from
class, so all 20 640 rows are identical. The table is used in [lab 2](../02_tuning/README.md).

The first version also had two lists of packages, `requirements.txt` and `environment.yml`, with different versions of pandas (3.0.6 and 3.1.0). Now there
is one list, in [`pyproject.toml`](../../pyproject.toml).

## Code

[`src/mlopslab/versions.py`](../../src/mlopslab/versions.py), [`src/mlopslab/housing.py`](../../src/mlopslab/housing.py) and the stages in
[`src/mlopslab/stages`](../../src/mlopslab/stages), run with `python labs/01_versions/run.py`. The script works in a temporary copy, so the repository
does not change.
