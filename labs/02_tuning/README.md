# Lab 2: does tuning help?

Optuna looks for the parameters of a random forest. The question is how much of its best score is left on rows that had no part in the search.

![Gain from tuning on two tables: on 569 tumours it is 0.6 points in the search and within noise on new rows, on 20 640 districts it stays](figure.png)

## What came out

Every division of the data has its own search, and the test rows of a division are not used by it.

| | 569 tumours, accuracy | 20 640 districts, R2 |
|---|---:|---:|
| divisions of the data | 50 | 10 |
| trials in one search | 50 | 30 |
| default forest, new rows | 95.8% | 0.810 |
| tuned forest, new rows | 95.3% | 0.819 |
| gain in the cross-validation of the search | +0.6 ± 0.5 | +1.2 ± 0.1 |
| gain on new rows, percentage points | -0.4 ± 1.1, within noise | +0.9 ± 0.4 |
| tuned better, equal, worse | 8, 17, 25 | 10, 0, 0 |

- On the tumours the search improves its own score and nothing else. The tuned forest was worse in 25 divisions and better in 8.
- On the houses the same method finds a real gain. All ten winners use `max_features="log2"`, while the default forest looks at all eight columns in every
  split of a tree.
- The second table shows that the comparison is able to find a gain when there is one.

"Within noise" means that the difference is smaller than half the width of its 95% interval. The interval has the correction of Nadeau and Bengio, because
the training parts of repeated divisions overlap.

## Check on a known answer

Twenty tables of random numbers got random answers, half of them 1. On average no model can be right in more than 50% of new rows. The best score of the search was
54.5% on average and 57.8% at most. The winners had 50.1% on 2000 new rows. So 4.5 points of such a score come only from choosing the
highest of 50 numbers.

## The first version

It used one division: 455 tumours for the search and 114 for the test. Cross-validation went from 0.9538 to 0.9626, and the test gave 0.9561 both times. The
search had no seed, so its winner could not be repeated. With 20 seeds on the same division there were 20 different winners. Their cross-validation scores
were between 0.960 and 0.969. On the test 11 of them gave the same 0.9561 as the default forest, and 9 gave less.

## Code

[`src/mlopslab/tuning.py`](../../src/mlopslab/tuning.py) and [`src/mlopslab/evaluate.py`](../../src/mlopslab/evaluate.py).
`python labs/02_tuning/run.py` counts the results from the saved searches, `python labs/02_tuning/search.py` repeats all 100 searches. That took
about 20 minutes on nine cores.

`python labs/02_tuning/animation.py` draws the animation from the main README. It shows division 3 of the 50, because its two gains are the closest to the
average. `python labs/02_tuning/search.py trials` repeats that search trial by trial, about a minute.
