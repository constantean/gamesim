"""Tests for Shapley value computation."""

import pytest
import numpy as np

from gamesim.core.games import CooperativeGame
from gamesim.core.player import Player
from gamesim.solvers.shapley import shapley_value, coalition_analysis


def make_glove_game():
    """Three-player glove game.

    Alice has left glove; Bob and Carol each have a right glove.
    Pair = 1. Shapley values: Alice=2/3, Bob=1/6, Carol=1/6.
    """
    players = [
        Player(id=0, name="Alice", strategy_set=["play"]),
        Player(id=1, name="Bob",   strategy_set=["play"]),
        Player(id=2, name="Carol", strategy_set=["play"]),
    ]
    cf = {
        frozenset(): 0,
        frozenset([0]): 0,
        frozenset([1]): 0,
        frozenset([2]): 0,
        frozenset([0, 1]): 1,
        frozenset([0, 2]): 1,
        frozenset([1, 2]): 0,
        frozenset([0, 1, 2]): 1,
    }
    return CooperativeGame(players=players, characteristic_function=cf, name="Glove Game")


def make_symmetric_game():
    """2-player symmetric game where v({0,1}) = 10, v({i}) = 0."""
    players = [
        Player(id=0, name="P0", strategy_set=["play"]),
        Player(id=1, name="P1", strategy_set=["play"]),
    ]
    cf = {
        frozenset(): 0,
        frozenset([0]): 0,
        frozenset([1]): 0,
        frozenset([0, 1]): 10,
    }
    return CooperativeGame(players=players, characteristic_function=cf)


def make_dummy_game():
    """3-player game where player 2 is a dummy (adds nothing to any coalition)."""
    players = [
        Player(id=0, name="P0", strategy_set=["play"]),
        Player(id=1, name="P1", strategy_set=["play"]),
        Player(id=2, name="Dummy", strategy_set=["play"]),
    ]
    cf = {
        frozenset(): 0,
        frozenset([0]): 3,
        frozenset([1]): 2,
        frozenset([2]): 0,   # dummy contributes 0
        frozenset([0, 1]): 7,
        frozenset([0, 2]): 3,  # adding dummy to {0} doesn't help
        frozenset([1, 2]): 2,  # adding dummy to {1} doesn't help
        frozenset([0, 1, 2]): 7,
    }
    return CooperativeGame(players=players, characteristic_function=cf)


class TestShapleyValue:
    def test_glove_game_known_solution(self):
        game = make_glove_game()
        result = shapley_value(3, game.v)
        # Known: Alice=2/3, Bob=1/6, Carol=1/6
        assert abs(result.values[0] - 2/3) < 1e-6, f"Alice Shapley = {result.values[0]}"
        assert abs(result.values[1] - 1/6) < 1e-6, f"Bob Shapley = {result.values[1]}"
        assert abs(result.values[2] - 1/6) < 1e-6, f"Carol Shapley = {result.values[2]}"

    def test_efficiency_axiom(self):
        """Shapley values sum to grand coalition value."""
        game = make_glove_game()
        result = shapley_value(3, game.v)
        grand = game.v(frozenset([0, 1, 2]))
        assert abs(sum(result.values) - grand) < 1e-6

    def test_symmetry_axiom(self):
        """Symmetric players receive equal Shapley values."""
        game = make_glove_game()
        result = shapley_value(3, game.v)
        # Bob and Carol are symmetric
        assert abs(result.values[1] - result.values[2]) < 1e-6

    def test_dummy_player_axiom(self):
        """Dummy player receives Shapley value equal to their singleton value."""
        game = make_dummy_game()
        result = shapley_value(3, game.v)
        # Dummy player contributes nothing extra, singleton value = 0
        assert abs(result.values[2] - 0.0) < 1e-6

    def test_symmetric_2player_game(self):
        """In v({0,1})=10, v({i})=0: both get Shapley value 5."""
        game = make_symmetric_game()
        result = shapley_value(2, game.v)
        assert abs(result.values[0] - 5.0) < 1e-6
        assert abs(result.values[1] - 5.0) < 1e-6


class TestCoalitionAnalysis:
    def test_glove_game_analysis(self):
        game = make_glove_game()
        report = coalition_analysis(game)

        assert abs(report.grand_coalition_value - 1.0) < 1e-6
        assert report.singleton_values == [0.0, 0.0, 0.0]
        assert report.is_efficient

    def test_dummy_player_detected(self):
        game = make_dummy_game()
        report = coalition_analysis(game)
        assert 2 in report.dummy_players

    def test_pair_values_computed(self):
        game = make_glove_game()
        report = coalition_analysis(game)
        assert (0, 1) in report.pair_values
        assert (0, 2) in report.pair_values
        assert (1, 2) in report.pair_values
        assert report.pair_values[(0, 1)] == 1.0
        assert report.pair_values[(1, 2)] == 0.0
