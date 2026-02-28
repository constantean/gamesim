"""Shapley value computation and coalition analysis."""

from __future__ import annotations

import itertools
import math
import random
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from gamesim.core.games import CooperativeGame


@dataclass
class ShapleyResult:
    values: List[float]
    method: str  # "exact" | "monte_carlo"
    n_players: int
    notes: str = ""


@dataclass
class CoalitionReport:
    shapley: ShapleyResult
    grand_coalition_value: float
    singleton_values: List[float]
    pair_values: Dict[Tuple[int, int], float]
    triple_values: Dict[Tuple[int, int, int], float]
    is_efficient: bool
    is_symmetric: bool
    dummy_players: List[int]
    notes: str = ""


def shapley_value(
    n: int,
    v: Callable[[FrozenSet[int]], float],
    method: str = "exact",
    n_samples: int = 10_000,
    seed: int = 42,
) -> ShapleyResult:
    """Compute Shapley values for n players with characteristic function v.

    For n <= 10: exact computation over all n! permutations.
    For n > 10: Monte Carlo approximation (warns user).
    """
    if n > 10 and method == "exact":
        warnings.warn(
            f"n={n} > 10: switching to Monte Carlo approximation with "
            f"{n_samples} samples. Pass method='monte_carlo' to suppress this.",
            UserWarning,
            stacklevel=2,
        )
        method = "monte_carlo"

    if method == "exact":
        values = _shapley_exact(n, v)
        notes = f"Exact computation over {math.factorial(n)} permutations."
    else:
        values = _shapley_monte_carlo(n, v, n_samples, seed)
        notes = f"Monte Carlo approximation with {n_samples} samples."

    return ShapleyResult(values=values, method=method, n_players=n, notes=notes)


def _shapley_exact(n: int, v: Callable[[FrozenSet[int]], float]) -> List[float]:
    """Exact Shapley value via all n! permutations."""
    players = list(range(n))
    phi = [0.0] * n

    for perm in itertools.permutations(players):
        coalition: Set[int] = set()
        for player in perm:
            old_val = v(frozenset(coalition))
            coalition.add(player)
            new_val = v(frozenset(coalition))
            phi[player] += new_val - old_val

    total_perms = math.factorial(n)
    return [x / total_perms for x in phi]


def _shapley_monte_carlo(
    n: int,
    v: Callable[[FrozenSet[int]], float],
    n_samples: int,
    seed: int,
) -> List[float]:
    """Monte Carlo Shapley value approximation."""
    rng = random.Random(seed)
    players = list(range(n))
    phi = [0.0] * n

    for _ in range(n_samples):
        perm = players[:]
        rng.shuffle(perm)
        coalition: Set[int] = set()
        for player in perm:
            old_val = v(frozenset(coalition))
            coalition.add(player)
            new_val = v(frozenset(coalition))
            phi[player] += new_val - old_val

    return [x / n_samples for x in phi]


def coalition_analysis(game: CooperativeGame) -> CoalitionReport:
    """Comprehensive coalition analysis for a cooperative game."""
    n = len(game.players)
    players = list(range(n))

    # Shapley values
    shapley = shapley_value(n, game.v)

    # Grand coalition value
    grand_val = game.v(frozenset(players))

    # Singleton values
    singleton_vals = [game.v(frozenset([i])) for i in players]

    # Pair values
    pair_vals: Dict[Tuple[int, int], float] = {}
    if n >= 2:
        for combo in itertools.combinations(players, 2):
            pair_vals[combo] = game.v(frozenset(combo))

    # Triple values
    triple_vals: Dict[Tuple[int, int, int], float] = {}
    if n >= 3:
        for combo in itertools.combinations(players, 3):
            triple_vals[combo] = game.v(frozenset(combo))

    # Efficiency: Shapley values sum to grand coalition value
    shapley_sum = sum(shapley.values)
    is_efficient = abs(shapley_sum - grand_val) < 1e-6

    # Symmetry check: if v(S ∪ {i}) = v(S ∪ {j}) for all S not containing i,j
    # then phi[i] = phi[j]. We check all pairs.
    is_symmetric = _check_symmetry(n, game.v, shapley.values)

    # Dummy players: i is dummy if v(S ∪ {i}) = v(S) + v({i}) for all S
    dummy_players = [i for i in players if _is_dummy(i, n, game.v, singleton_vals[i])]

    notes = []
    if not is_efficient:
        notes.append(
            f"Warning: Shapley values sum to {shapley_sum:.4f}, "
            f"but grand coalition value is {grand_val:.4f}."
        )

    return CoalitionReport(
        shapley=shapley,
        grand_coalition_value=grand_val,
        singleton_values=singleton_vals,
        pair_values=pair_vals,
        triple_values=triple_vals,
        is_efficient=is_efficient,
        is_symmetric=is_symmetric,
        dummy_players=dummy_players,
        notes="; ".join(notes),
    )


def _check_symmetry(
    n: int,
    v: Callable[[FrozenSet[int]], float],
    shapley_vals: List[float],
) -> bool:
    """Check if symmetric players receive equal Shapley values."""
    players = list(range(n))
    for i, j in itertools.combinations(players, 2):
        # Check all S not containing i or j
        others = [p for p in players if p != i and p != j]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                s_set = frozenset(S)
                vi = v(s_set | {i}) - v(s_set)
                vj = v(s_set | {j}) - v(s_set)
                if abs(vi - vj) > 1e-6:
                    # i and j are not symmetric, that's fine
                    # But if shapley values differ, symmetry axiom holds
                    break
            else:
                # i and j ARE symmetric — check Shapley values equal
                if abs(shapley_vals[i] - shapley_vals[j]) > 1e-6:
                    return False
    return True


def _is_dummy(
    i: int,
    n: int,
    v: Callable[[FrozenSet[int]], float],
    vi: float,
) -> bool:
    """Check if player i is a dummy player."""
    players = [p for p in range(n) if p != i]
    for r in range(len(players) + 1):
        for S in itertools.combinations(players, r):
            s_set = frozenset(S)
            if abs(v(s_set | {i}) - v(s_set) - vi) > 1e-6:
                return False
    return True
