import time

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from hpo import grid_configs, successive_halving
from hpo.search import full_budget_search

X, y = make_classification(n_samples=4000, n_features=20, n_informative=8,
                           n_redundant=0, class_sep=1.0, flip_y=0.05, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=1000, random_state=0)
SPACE = {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
FULL_BUDGET = len(ytr)

calls = {"n": 0}


def objective(config, budget):
    """Train logistic regression on `budget` rows; score on the same held-out set."""
    calls["n"] += 1
    clf = LogisticRegression(C=config["C"], max_iter=2000)
    clf.fit(Xtr[:budget], ytr[:budget])
    return float(clf.score(Xte, yte))


print(f"objective: logistic regression, 20 features, {FULL_BUDGET} training rows available")
print(f"space: C in {SPACE['C']}\n")

t0 = time.perf_counter()
grid_best, grid_cost = full_budget_search(objective, grid_configs(SPACE), FULL_BUDGET)
grid_s = time.perf_counter() - t0
grid_calls = calls["n"]

calls["n"] = 0
t0 = time.perf_counter()
halving_best, history, halving_cost = successive_halving(
    objective, SPACE, n_configs=6, budgets=(100, 300, 1000, FULL_BUDGET), eta=2, seed=0)
halving_s = time.perf_counter() - t0
halving_calls = calls["n"]

print(f"{'method':<20} {'configs':>8} {'rows trained':>13} {'best C':>8} {'val acc':>8} {'wall (s)':>9}")
print(f"{'grid, full budget':<20} {grid_calls:>8} {grid_cost:>13} "
      f"{grid_best['config']['C']:>8} {grid_best['score']:>8.4f} {grid_s:>9.2f}")
print(f"{'successive halving':<20} {halving_calls:>8} {halving_cost:>13} "
      f"{halving_best['config']['C']:>8} {halving_best['score']:>8.4f} {halving_s:>9.2f}")

print("\nrung by rung:")
print(f"  {'rung':>4} {'budget':>7} {'configs':>8} {'best score':>11} {'spent so far':>13}")
for row in history:
    print(f"  {row['rung']:>4} {row['budget']:>7} {row['n_configs']:>8} "
          f"{row['best_score']:>11.4f} {row['total_spent']:>13}")

print(f"\nsuccessive halving used {halving_cost / grid_cost:.0%} of the grid's training rows")
print("note: both searched the same 6 values of C, so the comparison is about budget, not coverage")
