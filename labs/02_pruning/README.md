# Lab 2: stopping weak trials

A trial of Optuna is here a gradient boosting model with 300 trees. The median rule stops a trial when its best accuracy so far is lower than the median of
the finished trials at the same number of trees. The question is how much training this saves and whether the result changes.

![One search with stopped trials, and trees trained by three methods: 100% without pruning, 100% when asked after training, 58% when asked during training](figure.png)

## What came out

Twenty divisions of the tumour table, a search with 40 trials on each. The rows are divided into 60% for training, 20% for choosing the parameters and 20% for
the final score.

| | no pruning | asked after training | asked during training |
|---|---:|---:|---:|
| trials stopped, out of 800 | 0 | 377 | 377 |
| trees trained | 240 000 | 240 000 | 139 065 |
| processor time | 100% | 101% | 62% |
| accuracy on validation rows | 97.5% | 97.4% | 97.4% |
| accuracy on new rows | 95.2% | 95.7% | 95.7% |

- **The first version saved nothing.** It trained all 300 trees, and only then read the scores tree by tree and asked whether to stop. A trial was marked as
  pruned after all the work had been done.
- Now the question is asked after every tree, before the next one is trained. The decisions and the winners are the same in all 20 searches, with 42% fewer
  trees.
- Stopping changed the winner in 9 of 20 searches, because the next trials learn from the earlier ones. The change of accuracy on new rows is +0.5 ± 1.4
  points, within noise.
- Processor time depends on what else the computer does, so it changes from run to run. The number of trees does not.
- The rule is asked for the first time after 21 trees, as in the first version.
- The table was calculated on macOS with scikit-learn 1.10. On Linux or with scikit-learn 1.9 the scores of boosting differ a little, so a single search can
  stop other trials. The full set of searches was not repeated there.

## Checks

- A model asked during training is identical to one trained at once: the same scores after every tree and the same probabilities. Adding trees with
  `warm_start` did not pass this test, so `monitor` of scikit-learn is used.
- The median rule was written a second time without Optuna. On 40 made-up learning curves both stop the same trials at the same step.

The file from class also ended with lines pasted from the instructions, so Python refused to start it (`SyntaxError`). The searches above use its settings
without those lines.

## Code

[`src/mlopslab/pruning.py`](../../src/mlopslab/pruning.py). `python labs/02_pruning/run.py` calculates the results from the saved searches,
`python labs/02_pruning/search.py` repeats them in about three minutes on nine cores.
