"""Tests for Nash equilibrium solvers."""

import numpy as np
import pytest

from gamesim.core.games import NormalFormGame
from gamesim.core.player import Player
from gamesim.solvers.nash import find_nash, find_pure_nash


def make_battle_of_sexes():
    """Battle of the Sexes: two pure NE + one mixed NE."""
    # Players: Row (Opera/Football), Col (Opera/Football)
    # (Opera, Opera) → (2,1); (Opera, Football) → (0,0)
    # (Football, Opera) → (0,0); (Football, Football) → (1,2)
    players = [
        Player(id=0, name="Row", strategy_set=["Opera", "Football"]),
        Player(id=1, name="Col", strategy_set=["Opera", "Football"]),
    ]
    payoffs = np.array([
        [[2, 1], [0, 0]],
        [[0, 0], [1, 2]],
    ], dtype=float)
    return NormalFormGame(players=players, payoffs=payoffs)


def make_matching_pennies():
    """Matching Pennies: unique mixed NE at (0.5, 0.5)."""
    players = [
        Player(id=0, name="Row", strategy_set=["H", "T"]),
        Player(id=1, name="Col", strategy_set=["H", "T"]),
    ]
    payoffs = np.array([
        [[1, -1], [-1, 1]],
        [[-1, 1], [1, -1]],
    ], dtype=float)
    return NormalFormGame(players=players, payoffs=payoffs, is_zero_sum=True)


def make_coordination_game():
    """Coordination game: two pure NE."""
    players = [
        Player(id=0, name="Row", strategy_set=["A", "B"]),
        Player(id=1, name="Col", strategy_set=["A", "B"]),
    ]
    payoffs = np.array([
        [[2, 2], [0, 0]],
        [[0, 0], [1, 1]],
    ], dtype=float)
    return NormalFormGame(players=players, payoffs=payoffs)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPureNash:
    def test_battle_of_sexes_pure_ne(self):
        game = make_battle_of_sexes()
        pure = find_pure_nash(game)
        assert len(pure) == 2, f"Expected 2 pure NE, got {len(pure)}"
        assert [0, 0] in pure  # (Opera, Opera)
        assert [1, 1] in pure  # (Football, Football)

    def test_matching_pennies_no_pure_ne(self):
        game = make_matching_pennies()
        pure = find_pure_nash(game)
        assert len(pure) == 0, f"Matching Pennies should have no pure NE, got {pure}"

    def test_coordination_game_pure_ne(self):
        game = make_coordination_game()
        pure = find_pure_nash(game)
        assert len(pure) == 2
        assert [0, 0] in pure
        assert [1, 1] in pure


class TestMixedNashZeroSum:
    def test_matching_pennies_mixed_ne(self):
        game = make_matching_pennies()
        result = find_nash(game)
        assert result.concept == "mixed_zero_sum"
        assert len(result.equilibria) >= 1
        eq = result.equilibria[0]
        # Both players should mix 50/50
        assert abs(eq[0][0] - 0.5) < 1e-4, f"Row H prob should be 0.5, got {eq[0][0]:.4f}"
        assert abs(eq[1][0] - 0.5) < 1e-4, f"Col H prob should be 0.5, got {eq[1][0]:.4f}"

    def test_matching_pennies_game_value_zero(self):
        game = make_matching_pennies()
        result = find_nash(game)
        eq = result.equilibria[0]
        welfare = result.welfare[0]
        # Zero-sum: social welfare should be 0
        assert abs(welfare["social_welfare"]) < 1e-4


class TestMixedNashSupportEnum:
    def test_battle_of_sexes_finds_mixed_ne(self):
        game = make_battle_of_sexes()
        result = find_nash(game)
        assert result.concept == "mixed_general"
        # Should find 2 pure + 1 mixed = 3 total
        assert len(result.equilibria) == 3

    def test_coordination_game_support_enum(self):
        game = make_coordination_game()
        result = find_nash(game)
        # Should find at least 2 pure NE
        assert len(result.equilibria) >= 2

    def test_welfare_computation(self):
        game = make_battle_of_sexes()
        result = find_nash(game)
        for welfare in result.welfare:
            assert "social_welfare" in welfare
            assert "utility_Row" in welfare
            assert "utility_Col" in welfare
