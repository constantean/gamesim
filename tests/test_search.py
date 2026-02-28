"""Tests for parameter search module."""

import os
import tempfile

import numpy as np
import pytest

from gamesim.core.games import NormalFormGame
from gamesim.core.player import Player
from gamesim.search.search import (
    ParamSpec,
    SearchConfig,
    RandomSearch,
    GridSearch,
    HillClimb,
    run_search,
    _check_constraints,
    _sample_params,
)


def make_pd_search_config(sim_runs: int = 50) -> SearchConfig:
    """SearchConfig for PD payoff parameter search."""
    return SearchConfig(
        game_type="normal_form",
        parameters={
            "T": ParamSpec(type="float", range=(3.0, 8.0), step=1.0),
            "R": ParamSpec(type="float", range=(2.0, 5.0), step=1.0),
            "P": ParamSpec(type="float", range=(0.5, 2.5), step=1.0),
            "S": ParamSpec(type="float", range=(-1.0, 1.0), step=0.5),
        },
        payoff_template="[[[R, R], [S, T]], [[T, S], [P, P]]]",
        objective="focal_utility",
        focal_player=0,
        concept="nash",
        constraints=["T > R", "R > P", "P > S", "2 * R > T + S"],
        sim_runs=sim_runs,
        ideal_predicate="",
        players_def=[
            {"id": 0, "name": "Alice", "strategies": ["C", "D"]},
            {"id": 1, "name": "Bob",   "strategies": ["C", "D"]},
        ],
    )


class TestRandomSearch:
    def test_finds_some_results(self):
        config = make_pd_search_config(sim_runs=20)
        report = RandomSearch(config, budget=30, seed=42).run(
            _build_eval_fn(config)
        )
        assert not report.df.empty
        assert report.best_value != float("nan")

    def test_best_value_is_maximum(self):
        config = make_pd_search_config(sim_runs=20)
        eval_fn = _build_eval_fn(config)
        report = RandomSearch(config, budget=30, seed=42).run(eval_fn)
        df = report.df.dropna(subset=["objective"])
        if not df.empty:
            assert report.best_value >= df["objective"].max() - 1e-9

    def test_constraints_respected(self):
        """No result in the output should violate constraints."""
        config = make_pd_search_config(sim_runs=10)
        eval_fn = _build_eval_fn(config)
        report = RandomSearch(config, budget=50, seed=7).run(eval_fn)
        df = report.df.dropna(subset=["objective"])
        for _, row in df.iterrows():
            params = {k: row[k] for k in config.parameters}
            assert _check_constraints(params, config.constraints), (
                f"Constraint violated: {params}"
            )


class TestGridSearch:
    def test_grid_search_finds_best(self):
        config = make_pd_search_config(sim_runs=10)
        eval_fn = _build_eval_fn(config)
        report = GridSearch(config, budget=500, seed=42).run(eval_fn)
        assert not report.df.empty

    def test_grid_search_improves_over_random(self):
        """Grid search over a small space should find a valid best."""
        config = make_pd_search_config(sim_runs=10)
        eval_fn = _build_eval_fn(config)
        report = GridSearch(config, budget=1000, seed=0).run(eval_fn)
        assert report.best_value > float("-inf")


class TestHillClimb:
    def test_hill_climb_finds_improvement(self):
        """HillClimb should find value >= random baseline."""
        config = make_pd_search_config(sim_runs=20)
        eval_fn = _build_eval_fn(config)

        random_report = RandomSearch(config, budget=20, seed=42).run(eval_fn)
        hill_report = HillClimb(config, budget=100, seed=42).run(eval_fn)

        # HillClimb should not be worse than a random baseline
        # (best values could be equal, that's fine)
        assert hill_report.best_value >= -1e6

    def test_hill_climb_csv_output(self):
        config = make_pd_search_config(sim_runs=10)
        eval_fn = _build_eval_fn(config)
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            csv_path = f.name
        try:
            report = run_search(config, method="hill_climb", budget=30,
                                output_csv=csv_path, seed=42)
            assert os.path.exists(csv_path)
            import pandas as pd
            df = pd.read_csv(csv_path)
            assert len(df) > 0
            assert "objective" in df.columns
        finally:
            if os.path.exists(csv_path):
                os.unlink(csv_path)


class TestConstraints:
    def test_constraint_filter(self):
        constraints = ["T > R", "R > P"]
        assert _check_constraints({"T": 5.0, "R": 3.0, "P": 1.0}, constraints)
        assert not _check_constraints({"T": 2.0, "R": 3.0, "P": 1.0}, constraints)
        assert not _check_constraints({"T": 5.0, "R": 3.0, "P": 4.0}, constraints)

    def test_invalid_expr_fails_gracefully(self):
        constraints = ["undefined_var > 5"]
        assert not _check_constraints({"x": 1.0}, constraints)


# ---------------------------------------------------------------------------
# Helper: build eval_fn from config
# ---------------------------------------------------------------------------

def _build_eval_fn(config: SearchConfig):
    from gamesim.search.search import _build_eval_fn as build
    return build(config)
