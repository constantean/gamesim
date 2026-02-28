"""Tests for simulation engine and policies."""

import numpy as np
import pytest

from gamesim.core.games import NormalFormGame, RepeatedGame
from gamesim.core.player import Player
from gamesim.simulation.engine import SimulationEngine
from gamesim.simulation.policies import TitForTat, GrimTrigger, PurePolicy, MixedPolicy


def make_pd_stage():
    """Prisoner's Dilemma stage game. C=cooperate, D=defect."""
    players = [
        Player(id=0, name="Alice", strategy_set=["C", "D"]),
        Player(id=1, name="Bob",   strategy_set=["C", "D"]),
    ]
    payoffs = np.array([
        [[3, 3], [0, 5]],
        [[5, 0], [1, 1]],
    ], dtype=float)
    return NormalFormGame(players=players, payoffs=payoffs)


def make_pd_repeated(horizon=20, discount=1.0):
    return RepeatedGame(
        stage_game=make_pd_stage(),
        horizon=horizon,
        discount_factor=discount,
        name="Repeated PD",
    )


class TestTitForTatCooperation:
    def test_mutual_tft_high_cooperation(self):
        """Two TitForTat players should achieve near-100% cooperation."""
        game = make_pd_repeated(horizon=20)
        engine = SimulationEngine()
        result = engine.run(
            game=game,
            profile_or_policies={0: "tit_for_tat", 1: "tit_for_tat"},
            n_runs=10,
            focal_player=0,
            seed=42,
        )
        # With mutual TFT, cooperation should be very high
        assert result.cooperation_rate >= 0.9, (
            f"Expected cooperation >= 0.9, got {result.cooperation_rate:.3f}"
        )

    def test_mutual_tft_mean_utility(self):
        """With TFT vs TFT, mean payoff should be close to 3 (mutual cooperation)."""
        game = make_pd_repeated(horizon=20, discount=1.0)
        engine = SimulationEngine()
        result = engine.run(
            game=game,
            profile_or_policies={0: "tit_for_tat", 1: "tit_for_tat"},
            n_runs=5,
            focal_player=0,
            seed=42,
        )
        # 20 rounds × 3 = 60 undiscounted; mean should be around 60
        assert result.mean_utility >= 50.0, (
            f"Expected mean utility ≥ 50, got {result.mean_utility:.2f}"
        )

    def test_tft_vs_always_defect(self):
        """TFT vs AlwaysDefect: cooperation drops after first round."""
        game = make_pd_repeated(horizon=10, discount=1.0)
        engine = SimulationEngine()
        result = engine.run(
            game=game,
            profile_or_policies={0: "tit_for_tat", 1: "always_D"},
            n_runs=10,
            focal_player=0,
            seed=42,
        )
        # After defection in round 1, TFT defects too → cooperation near 0
        assert result.cooperation_rate <= 0.2


class TestIdealPredicate:
    def test_ideal_predicate_accuracy(self):
        """Test that ideal predicate is correctly evaluated."""
        game = make_pd_stage()
        engine = SimulationEngine()

        # Both cooperate → payoffs (3, 3); predicate payoffs[0] >= 3 should be True
        profile = [np.array([1.0, 0.0]), np.array([1.0, 0.0])]  # always C
        result = engine.run(
            game=game,
            profile_or_policies=profile,
            n_runs=100,
            focal_player=0,
            ideal_predicate="payoffs[0] >= 3",
            seed=42,
        )
        assert result.prob_ideal >= 0.99, f"Expected prob_ideal ≈ 1.0, got {result.prob_ideal}"

    def test_impossible_predicate(self):
        """An always-false predicate should give prob_ideal = 0."""
        game = make_pd_stage()
        engine = SimulationEngine()
        profile = [np.array([1.0, 0.0]), np.array([1.0, 0.0])]
        result = engine.run(
            game=game,
            profile_or_policies=profile,
            n_runs=50,
            focal_player=0,
            ideal_predicate="payoffs[0] >= 999",
            seed=42,
        )
        assert result.prob_ideal == 0.0


class TestSeedingDeterminism:
    def test_same_seed_same_result(self):
        """Same seed must produce identical results."""
        game = make_pd_stage()
        engine = SimulationEngine()
        profile = [np.array([0.5, 0.5]), np.array([0.5, 0.5])]

        r1 = engine.run(game, profile, n_runs=50, focal_player=0, seed=123)
        r2 = engine.run(game, profile, n_runs=50, focal_player=0, seed=123)
        assert r1.mean_utility == r2.mean_utility

    def test_different_seed_different_result(self):
        """Different seeds should (almost surely) produce different results."""
        game = make_pd_stage()
        engine = SimulationEngine()
        profile = [np.array([0.5, 0.5]), np.array([0.5, 0.5])]

        r1 = engine.run(game, profile, n_runs=100, focal_player=0, seed=1)
        r2 = engine.run(game, profile, n_runs=100, focal_player=0, seed=9999)
        # With random strategies, exact match is astronomically unlikely
        assert r1.mean_utility != r2.mean_utility
