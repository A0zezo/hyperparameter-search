# hyperparameter-search

Three ways to spend a hyper-parameter budget on the same objective: grid search, random search, and successive halving, with the budget (training rows) counted for each.

## What is here

- `hpo/search.py` - `grid_configs`, `random_configs` (seeded), `successive_halving` returning the best config, a per-rung history and the total budget spent, and `full_budget_search` as the reference.
- `tests/test_search.py` - grid covers every combination, random configs are reproducible and inside the space, the field halves by `eta` at each rung, the budget ladder and total spend are exact, the best config is found on a toy objective, and validation errors.
- `demo.py` - a real objective: logistic regression on a synthetic 20-feature problem, budget = number of training rows, scored on a fixed held-out set.

## Run it

```
pip install numpy scikit-learn pytest
python3 -m pytest -q
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
objective: logistic regression, 20 features, 3000 training rows available
space: C in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

method                configs  rows trained   best C  val acc  wall (s)
grid, full budget           6         18000      1.0   0.8700      0.02
successive halving         11          5500     0.01   0.8680      0.02

rung by rung:
  rung  budget  configs  best score  spent so far
     0     100        6      0.8580           600
     1     300        3      0.8570          1500
     2    1000        1      0.8650          2500
     3    3000        1      0.8680          5500

successive halving used 31% of the grid's training rows
note: both searched the same 6 values of C, so the comparison is about budget, not coverage
```

Tests: `9 passed in 0.04s`

## What the numbers say

- Grid search at the full budget trained on 18,000 rows (6 configs x 3,000) and found `C=1.0` at 0.8700 validation accuracy.
- Successive halving trained on 5,500 rows, 31% of that, and landed at 0.8680 with `C=0.01`. On this problem the two are indistinguishable, so the cheap search got the same result for a third of the budget.
- The rung table shows where the budget went: 6 configs at 100 rows, 3 at 300, then 1 at 1,000 and the survivor at 3,000. The score barely moves across rungs (0.858 to 0.868), which is why the cheap search works here at all.
- Successive halving made 11 objective calls against grid's 6, because survivors are retrained at every rung. Fewer rows trained, more calls: the two budgets are not the same currency.
- Both searched the same six values of `C`. The comparison is about how the budget is spent, not about which space is covered.

## Limits

- One data set, one model, one hyper-parameter. Accuracy differences of 0.002 here are inside noise and no repeated seeds or significance test are reported, so treat the ranking as illustrative.
- Successive halving can prune a config that would have won at the full budget; this run gives no evidence either way, and with a plateau this flat the risk is real.
- No parallelism, no pruning by learning-curve extrapolation, no Bayesian optimisation, no resumption of a partially scored rung.
- The objective is deterministic given the data slice; real training adds seed variance that changes the picture.
