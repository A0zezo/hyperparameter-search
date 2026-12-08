import pytest

from hpo import grid_configs, random_configs, successive_halving
from hpo.search import full_budget_search

SPACE = {"a": [1, 2], "b": [10, 20, 30]}
BEST = {"a": 2, "b": 20}


def toy_objective(config, budget):
    """Peaks at BEST, and needs budget to separate configs (like a learning curve)."""
    distance = abs(config["a"] - BEST["a"]) + abs(config["b"] - BEST["b"]) / 10.0
    return 1.0 - 0.2 * distance - 1.0 / budget


def test_grid_covers_every_combination():
    configs = grid_configs(SPACE)
    assert len(configs) == 6
    assert {(c["a"], c["b"]) for c in configs} == {(a, b) for a in (1, 2) for b in (10, 20, 30)}


def test_random_configs_are_deterministic_and_in_the_space():
    a = random_configs(SPACE, 10, seed=3)
    b = random_configs(SPACE, 10, seed=3)
    assert a == b
    assert all(c["a"] in SPACE["a"] and c["b"] in SPACE["b"] for c in a)
    assert random_configs(SPACE, 10, seed=4) != a


def test_random_configs_validation():
    with pytest.raises(ValueError):
        random_configs(SPACE, 0)


def test_successive_halving_halves_the_field():
    best, history, spent = successive_halving(toy_objective, SPACE, n_configs=9,
                                              budgets=(10, 30, 90), eta=3, seed=0)
    assert [row["n_configs"] for row in history] == [9, 3, 1]
    assert [row["budget"] for row in history] == [10, 30, 90]
    assert spent == 9 * 10 + 3 * 30 + 1 * 90
    assert history[-1]["total_spent"] == spent


def test_successive_halving_finds_the_best_config():
    best, _, _ = successive_halving(toy_objective, SPACE, n_configs=6,
                                    budgets=(10, 30, 90, 270), eta=2, seed=0)
    assert best["config"] == BEST


def test_successive_halving_spends_less_than_full_budget_search():
    _, _, halving_cost = successive_halving(toy_objective, SPACE, n_configs=6,
                                            budgets=(10, 30, 90), eta=2, seed=0)
    _, grid_cost = full_budget_search(toy_objective, grid_configs(SPACE), 90)
    assert halving_cost < grid_cost


def test_best_score_is_monotone_across_rungs():
    _, history, _ = successive_halving(toy_objective, SPACE, n_configs=6,
                                       budgets=(10, 30, 90), eta=2, seed=0)
    scores = [row["best_score"] for row in history]
    assert all(b >= a - 1e-12 for a, b in zip(scores, scores[1:]))


def test_validation_errors():
    with pytest.raises(ValueError):
        successive_halving(toy_objective, SPACE, eta=1)
    with pytest.raises(ValueError):
        successive_halving(toy_objective, SPACE, n_configs=0)
    with pytest.raises(ValueError):
        successive_halving(toy_objective, SPACE, budgets=())


def test_full_budget_search_reports_cost():
    best, cost = full_budget_search(toy_objective, grid_configs(SPACE), 100)
    assert cost == 6 * 100
    assert best["config"] == BEST
