"""Three ways to spend a hyper-parameter budget: grid, random and successive halving.

`objective(config, budget)` returns a score (higher is better) after training
with `budget` units of data. Successive halving trains many configs on a small
budget, keeps the best 1/eta, and repeats with a larger budget.
"""
from __future__ import annotations

import itertools

import numpy as np


def grid_configs(space: dict) -> list[dict]:
    """Every combination in the space, in a stable order."""
    keys = sorted(space)
    return [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]


def random_configs(space: dict, n: int, seed: int = 0) -> list[dict]:
    """`n` configs drawn independently (with replacement) from the space."""
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = np.random.default_rng(seed)
    keys = sorted(space)
    out = []
    for _ in range(n):
        out.append({k: space[k][int(rng.integers(len(space[k])))] for k in keys})
    return out


def successive_halving(objective, space: dict, n_configs: int = 12,
                       budgets=(100, 300, 1000, 3000), eta: int = 3, seed: int = 0):
    """Returns (best, history, total_budget_spent).

    best: {"config": ..., "score": ...} from the last rung.
    history: one row per rung with how many configs ran, at what budget, the best
    score seen and the running budget cost.
    """
    if eta < 2:
        raise ValueError("eta must be >= 2")
    if n_configs < 1:
        raise ValueError("n_configs must be >= 1")
    if not budgets:
        raise ValueError("budgets must not be empty")
    configs = random_configs(space, n_configs, seed)
    history = []
    spent = 0
    scored = []
    for rung, budget in enumerate(budgets):
        scored = []
        for cfg in configs:
            scored.append((float(objective(cfg, budget)), cfg))
            spent += budget
        scored.sort(key=lambda pair: -pair[0])
        history.append({
            "rung": rung,
            "budget": budget,
            "n_configs": len(configs),
            "best_score": scored[0][0],
            "total_spent": spent,
        })
        keep = max(1, len(scored) // eta)
        configs = [cfg for _, cfg in scored[:keep]]
    return {"config": scored[0][1], "score": scored[0][0]}, history, spent


def full_budget_search(objective, configs: list[dict], budget: int):
    """Reference: score every config once at the full budget."""
    scored = [(float(objective(cfg, budget)), cfg) for cfg in configs]
    scored.sort(key=lambda pair: -pair[0])
    return {"config": scored[0][1], "score": scored[0][0]}, len(configs) * budget
