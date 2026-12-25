# Lab 3: runs in MLflow

Every trained model leaves its parameters, metrics and version of data in MLflow. Then the runs are used to see what makes two results differ.

![Confusion matrix of the first model, and wrong answers of 60 runs: another division of the data gives from 1 to 10, another seed always 6](figure.png)

## What came out

The model of the first version is right for 137 of 143 tumours (95.8%). It misses 4 malignant ones and calls 2 benign ones malignant. With so few tumours the
95% interval of accuracy goes from 91.1% to 98.1%.

Sixty more runs change one thing each, 20 runs for every thing:

| What changes | Wrong answers out of 143 | Accuracy |
|---|---:|---:|
| seed of the forest | always 6 | 95.8% |
| `max_depth` from 1 to 20 | 6 to 12 | 91.6% to 95.8% |
| division of the data | 1 to 10 | 93.0% to 99.3% |

The same settings give 93.0% or 99.3%, depending on the division of the data. Every division trains its own forest. Two runs in the table of MLflow can be compared only when they
used the same rows. That is why the pipeline saves the MD5 of the training and the test part with every run.

![Table of runs in MLflow sorted by accuracy: 20 runs with the same settings and another division of the data](../../docs/mlflow.png)

## Checks

- All 60 runs read back from MLflow have the metrics that were calculated before saving.
- The model loaded from MLflow gives the same answers as the one in memory.
- Accuracy, F1 and the confusion matrix are calculated in this package and agree with scikit-learn.

## The first version

The address of a server was written in the code. Without that server the script waited about four minutes and stopped with an error. Now runs go to the local
folder `mlflow/`, and a server can be given in a variable:

```bash
mlflow ui --port 5050 --backend-store-uri sqlite:///mlflow/mlflow.db   # look at the local runs
MLFLOW_TRACKING_URI=http://127.0.0.1:5050 python labs/03_tracking/run.py   # or send them to a server
```

## Code

[`src/mlopslab/tracking.py`](../../src/mlopslab/tracking.py), run with `python labs/03_tracking/run.py`.
