"""Nash Equilibrium solvers: pure NE enumeration, mixed NE via LP and support enum."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog

from gamesim.core.games import NormalFormGame


@dataclass
class NashResult:
    concept: str  # "pure" | "mixed_zero_sum" | "mixed_general"
    equilibria: List[List[np.ndarray]]  # list of mixed-strategy profiles
    welfare: List[Dict[str, float]]     # per-equilibrium welfare metrics
    notes: str = ""


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def find_nash(game: NormalFormGame) -> NashResult:
    """Find Nash equilibria for a normal-form game.

    Strategy:
      - Always enumerate pure NE.
      - 2-player zero-sum: also solve mixed NE via LP.
      - 2-player general: also enumerate mixed NE via support enumeration.
    """
    pure_eqs = find_pure_nash(game)

    if len(game.players) == 2:
        if game.is_zero_sum:
            mixed_eqs, notes = _mixed_zero_sum_lp(game)
            concept = "mixed_zero_sum"
        else:
            mixed_eqs, notes = _mixed_support_enum(game)
            concept = "mixed_general"

        # Combine: convert pure to mixed representation
        all_eqs: List[List[np.ndarray]] = []
        for pure_profile in pure_eqs:
            mixed = [_pure_to_mixed(idx, len(p.strategy_set))
                     for idx, p in zip(pure_profile, game.players)]
            all_eqs.append(mixed)
        for eq in mixed_eqs:
            if not _is_duplicate(eq, all_eqs):
                all_eqs.append(eq)

        welfare = [compute_welfare(game, eq) for eq in all_eqs]
        return NashResult(concept=concept, equilibria=all_eqs,
                          welfare=welfare, notes=notes)
    else:
        # n-player: pure NE only
        all_eqs = []
        for pure_profile in pure_eqs:
            mixed = [_pure_to_mixed(idx, len(p.strategy_set))
                     for idx, p in zip(pure_profile, game.players)]
            all_eqs.append(mixed)
        welfare = [compute_welfare(game, eq) for eq in all_eqs]
        return NashResult(concept="pure", equilibria=all_eqs, welfare=welfare,
                          notes="n-player: pure NE only")


# ---------------------------------------------------------------------------
# Pure NE enumeration
# ---------------------------------------------------------------------------

def find_pure_nash(game: NormalFormGame) -> List[List[int]]:
    """Return list of pure strategy profiles that are Nash Equilibria.

    Each profile is a list of action indices, one per player.
    Time complexity: O(prod(|S_i|) * n).
    """
    n_players = len(game.players)
    strategy_ranges = [range(len(p.strategy_set)) for p in game.players]
    equilibria = []

    for profile in itertools.product(*strategy_ranges):
        if _is_pure_nash(game, list(profile)):
            equilibria.append(list(profile))

    return equilibria


def _is_pure_nash(game: NormalFormGame, profile: List[int]) -> bool:
    """Check if a pure strategy profile is a Nash Equilibrium."""
    n_players = len(game.players)
    current_payoffs = game.payoffs[tuple(profile)]

    for i in range(n_players):
        own_payoff = current_payoffs[i]
        # Check all deviations for player i
        for alt_action in range(len(game.players[i].strategy_set)):
            if alt_action == profile[i]:
                continue
            dev_profile = list(profile)
            dev_profile[i] = alt_action
            dev_payoff = game.payoffs[tuple(dev_profile)][i]
            if dev_payoff > own_payoff + 1e-9:
                return False
    return True


# ---------------------------------------------------------------------------
# Mixed NE — 2-player zero-sum LP
# ---------------------------------------------------------------------------

def _mixed_zero_sum_lp(
    game: NormalFormGame,
) -> Tuple[List[List[np.ndarray]], str]:
    """Solve 2-player zero-sum game via LP.

    Player 0 (Row) maximises; Player 1 (Col) minimises.
    Returns ([(p*, q*)], notes).
    """
    A = game.payoffs[:, :, 0]  # Row player payoffs
    m, n = A.shape

    # Row player LP: max v s.t. A^T p >= v·1, sum(p)=1, p>=0
    # Reformulate: min -v = min c·x where x = [p; v]
    # Constraints: A^T p - v·1 >= 0  →  -A^T p + v·1 <= 0
    # Written as: [-A^T | 1] [p; v] <= 0
    # Equality: [1...1 | 0] [p; v] = 1

    c_row = np.zeros(m + 1)
    c_row[-1] = -1.0  # minimize -v

    # Inequality: -A^T p + v <= 0
    A_ub = np.hstack([-A.T, np.ones((n, 1))])
    b_ub = np.zeros(n)

    # Equality: sum(p) = 1
    A_eq = np.zeros((1, m + 1))
    A_eq[0, :m] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0, None)] * m + [(None, None)]

    res_row = linprog(c_row, A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res_row.success:
        return [], f"Row player LP failed: {res_row.message}"

    p_star = res_row.x[:m]
    game_value = res_row.x[m]

    # Col player LP: min v s.t. Aq <= v·1, sum(q)=1, q>=0
    # Standard form: A·q - v·1 <= 0  →  [A | -1] [q;v] <= 0
    c_col = np.zeros(n + 1)
    c_col[-1] = 1.0  # minimize v

    A_ub2 = np.hstack([A, -np.ones((m, 1))])
    b_ub2 = np.zeros(m)

    A_eq2 = np.zeros((1, n + 1))
    A_eq2[0, :n] = 1.0
    b_eq2 = np.array([1.0])

    bounds2 = [(0, None)] * n + [(None, None)]

    res_col = linprog(c_col, A_ub=A_ub2, b_ub=b_ub2,
                      A_eq=A_eq2, b_eq=b_eq2, bounds=bounds2, method="highs")
    if not res_col.success:
        return [], f"Col player LP failed: {res_col.message}"

    q_star = res_col.x[:n]

    # Normalise (may have tiny numerical errors)
    p_star = np.clip(p_star, 0, None)
    q_star = np.clip(q_star, 0, None)
    p_star /= p_star.sum()
    q_star /= q_star.sum()

    return [[p_star, q_star]], f"Game value = {game_value:.6f}"


# ---------------------------------------------------------------------------
# Mixed NE — support enumeration (2-player general sum)
# ---------------------------------------------------------------------------

def _mixed_support_enum(
    game: NormalFormGame,
) -> Tuple[List[List[np.ndarray]], str]:
    """Enumerate mixed NE by support enumeration for 2-player general sum."""
    m = len(game.players[0].strategy_set)
    n = len(game.players[1].strategy_set)
    A = game.payoffs[:, :, 0]  # Row payoffs
    B = game.payoffs[:, :, 1]  # Col payoffs

    equilibria: List[List[np.ndarray]] = []

    for supp0_size in range(1, m + 1):
        for supp1_size in range(1, n + 1):
            for supp0 in itertools.combinations(range(m), supp0_size):
                for supp1 in itertools.combinations(range(n), supp1_size):
                    eq = _solve_support(A, B, list(supp0), list(supp1), m, n)
                    if eq is not None and not _is_duplicate(eq, equilibria):
                        equilibria.append(eq)

    notes = f"Found {len(equilibria)} equilibrium/equilibria via support enumeration"
    return equilibria, notes


def _solve_support(
    A: np.ndarray, B: np.ndarray,
    supp0: List[int], supp1: List[int],
    m: int, n: int,
) -> Optional[List[np.ndarray]]:
    """Try to find a mixed NE with given supports. Returns None if infeasible."""
    k0, k1 = len(supp0), len(supp1)

    # Col must be indifferent over supp0 actions (given q on supp1)
    # Row must be indifferent over supp1 actions (given p on supp0)

    # Find q: B[supp0[i], supp1] · q[supp1] = constant for all i in supp0
    # i.e., B_sub · q_sub = c·1, sum(q_sub)=1, q_sub>=0

    # Find p: A[supp0, supp1[j]] · p[supp0] = constant for all j in supp1
    # i.e., A_sub^T · p_sub = c·1, sum(p_sub)=1, p_sub>=0

    # Row indifferent over supp0 → find Col's mixing q using A (Row payoff matrix)
    q_sub = _solve_indifference(A[np.ix_(supp0, supp1)], k0)
    if q_sub is None:
        return None

    # Col indifferent over supp1 → find Row's mixing p using B.T (Col payoff matrix)
    p_sub = _solve_indifference(B[np.ix_(supp0, supp1)].T, k1)
    if p_sub is None:
        return None

    # Assemble full mixed strategies
    p = np.zeros(m)
    q = np.zeros(n)
    for i, idx in enumerate(supp0):
        p[idx] = p_sub[i]
    for j, idx in enumerate(supp1):
        q[idx] = q_sub[j]

    # Verify best-response conditions for off-support actions
    if not _check_br(A, B, p, q, supp0, supp1):
        return None

    return [p, q]


def _solve_indifference(M: np.ndarray, k: int) -> Optional[np.ndarray]:
    """Solve M·x = c·1, sum(x)=1, x>=0 for x.

    M has shape (k, k) — the payoff sub-matrix for one player's indifference.
    Returns None if no non-negative solution exists.
    """
    if k == 1:
        return np.array([1.0])

    # M·x = c·1 → (M - M[-1,:])·x = 0 (subtract last row to eliminate c)
    # Plus sum(x) = 1
    # Build system: rows 0..k-2: M[i,:] - M[k-1,:]; row k-1: sum=1
    if M.shape[0] < k:
        return None

    mat = np.zeros((k, k))
    mat[:k - 1, :] = M[:k - 1, :] - M[k - 1, :]
    mat[k - 1, :] = 1.0
    rhs = np.zeros(k)
    rhs[k - 1] = 1.0

    try:
        x = np.linalg.solve(mat, rhs)
    except np.linalg.LinAlgError:
        return None

    if np.any(x < -1e-9):
        return None

    x = np.clip(x, 0, None)
    if abs(x.sum() - 1.0) > 1e-6:
        return None

    x /= x.sum()
    return x


def _check_br(
    A: np.ndarray, B: np.ndarray,
    p: np.ndarray, q: np.ndarray,
    supp0: List[int], supp1: List[int],
) -> bool:
    """Verify best-response condition for off-support actions."""
    # Payoff of support actions
    supp0_payoff = A[supp0[0], :] @ q  # should all be equal
    supp1_payoff = B[:, supp1[0]] @ p

    # All support actions must give equal payoff
    for i in supp0:
        if abs(A[i, :] @ q - supp0_payoff) > 1e-6:
            return False
    for j in supp1:
        if abs(B[:, j] @ p - supp1_payoff) > 1e-6:
            return False

    # Off-support must not be better
    for i in range(len(p)):
        if i not in supp0:
            if A[i, :] @ q > supp0_payoff + 1e-6:
                return False
    for j in range(len(q)):
        if j not in supp1:
            if B[:, j] @ p > supp1_payoff + 1e-6:
                return False

    return True


# ---------------------------------------------------------------------------
# Welfare computation
# ---------------------------------------------------------------------------

def compute_welfare(
    game: NormalFormGame,
    profile: List[np.ndarray],
) -> Dict[str, float]:
    """Compute welfare metrics for a mixed strategy profile."""
    n = len(game.players)
    # Expected payoff for each player
    expected = _compute_expected_payoffs(game, profile)

    social_welfare = float(np.sum(expected))
    max_possible = float(np.max(np.sum(game.payoffs, axis=-1)))
    efficiency = social_welfare / max_possible if max_possible > 0 else 0.0

    result = {
        "social_welfare": social_welfare,
        "efficiency": efficiency,
    }
    for i, p in enumerate(game.players):
        result[f"utility_{p.name}"] = float(expected[i])
    return result


def _compute_expected_payoffs(
    game: NormalFormGame, profile: List[np.ndarray]
) -> np.ndarray:
    """Compute expected payoffs for a mixed strategy profile."""
    n = len(game.players)
    # Build joint probability distribution
    joint = profile[0].copy()
    for i in range(1, n):
        joint = np.outer(joint, profile[i])
    joint = joint.reshape([len(p.strategy_set) for p in game.players])

    expected = np.zeros(n)
    for k in range(n):
        expected[k] = np.sum(joint * game.payoffs[..., k])
    return expected


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _pure_to_mixed(action_idx: int, n_actions: int) -> np.ndarray:
    v = np.zeros(n_actions)
    v[action_idx] = 1.0
    return v


def _is_duplicate(
    eq: List[np.ndarray], existing: List[List[np.ndarray]], tol: float = 1e-6
) -> bool:
    for ex in existing:
        if len(ex) != len(eq):
            continue
        if all(np.max(np.abs(a - b)) < tol for a, b in zip(eq, ex)):
            return True
    return False
