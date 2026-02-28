"""Bayesian Nash Equilibrium solvers: agent-normal-form and IBR."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from gamesim.core.games import BayesianGame, NormalFormGame
from gamesim.core.player import Player
from gamesim.solvers.nash import find_nash, NashResult


@dataclass
class BayesianNEResult:
    concept: str  # "agent_normal_form" | "ibr"
    # strategy[player_idx][type] = probability vector over actions
    strategies: List[Dict[str, np.ndarray]]
    notes: str = ""


def bayesian_nash_agent_normal(game: BayesianGame) -> BayesianNEResult:
    """Solve Bayesian game via agent-normal-form expansion.

    Expands to a game where each (player, type) pair is a separate agent.
    Only practical for very small games.
    """
    # Build agent list: (player_idx, type_label)
    agents: List[Tuple[int, str]] = []
    for i, player in enumerate(game.players):
        if player.type_space:
            for t in player.type_space:
                agents.append((i, t))
        else:
            agents.append((i, "__default__"))

    n_agents = len(agents)
    agent_actions = []
    for (i, t) in agents:
        agent_actions.append(game.players[i].strategy_set)

    # Build payoff tensor for agent normal form
    # Shape: (*[|A_agent| for agent], n_agents)
    shape = tuple(len(aa) for aa in agent_actions) + (n_agents,)
    payoffs = np.zeros(shape)

    for profile_indices in itertools.product(*[range(len(aa)) for aa in agent_actions]):
        # profile_indices[k] = action index for agent k
        # Convert to (player -> action) per type
        for agent_k, (i_k, t_k) in enumerate(agents):
            # Expected payoff for agent k under this action profile
            eu = _compute_agent_eu(game, agents, agent_actions, profile_indices, agent_k)
            payoffs[profile_indices + (agent_k,)] = eu

    # Build agent players
    agent_players = [
        Player(
            id=k,
            name=f"P{i}_{t}",
            strategy_set=agent_actions[k],
        )
        for k, (i, t) in enumerate(agents)
    ]

    expanded = NormalFormGame(
        players=agent_players,
        payoffs=payoffs,
        name=f"{game.name} (agent normal form)",
    )
    nash_result = find_nash(expanded)

    # Convert back to BNE strategies
    strategies = _extract_bne_strategies(game, agents, agent_actions, nash_result)
    return BayesianNEResult(
        concept="agent_normal_form",
        strategies=strategies,
        notes=nash_result.notes,
    )


def _compute_agent_eu(
    game: BayesianGame,
    agents: List[Tuple[int, str]],
    agent_actions: List[List[str]],
    profile_indices: Tuple[int, ...],
    agent_k: int,
) -> float:
    """Compute expected utility for agent k under a pure action profile."""
    i_k, t_k = agents[agent_k]
    player_k = game.players[i_k]

    # Sum over type profiles consistent with agent k having type t_k
    # For simplicity, assume independent types
    eu = 0.0
    other_players = [j for j in range(len(game.players)) if j != i_k]

    # Collect type spaces for all players
    type_spaces = []
    for j, player in enumerate(game.players):
        if player.type_space:
            type_spaces.append(player.type_space)
        else:
            type_spaces.append(["__default__"])

    for other_type_combo in itertools.product(*[type_spaces[j] for j in range(len(game.players)) if j != i_k]):
        # Build full type profile
        type_profile_list = []
        other_idx = 0
        for j in range(len(game.players)):
            if j == i_k:
                type_profile_list.append(t_k)
            else:
                type_profile_list.append(other_type_combo[other_idx])
                other_idx += 1
        type_tuple = tuple(type_profile_list)

        # Probability of this type profile
        prob = 1.0
        for j, tj in enumerate(type_profile_list):
            if tj != t_k or j != i_k:
                beliefs = game.players[j].beliefs or {}
                prob *= beliefs.get(tj, 1.0 / len(type_spaces[j]))

        # Build action profile from agent indices
        action_profile_list = []
        for j in range(len(game.players)):
            # Find agent for player j with type type_profile_list[j]
            for k2, (i2, t2) in enumerate(agents):
                if i2 == j and t2 == type_profile_list[j]:
                    action_profile_list.append(agent_actions[k2][profile_indices[k2]])
                    break
            else:
                action_profile_list.append(game.players[j].strategy_set[0])

        action_tuple = tuple(action_profile_list)

        # Look up payoff
        type_payoffs = game.payoffs.get(type_tuple, {})
        pay = type_payoffs.get(action_tuple, [0.0] * len(game.players))
        eu += prob * pay[i_k]

    return eu


def _extract_bne_strategies(
    game: BayesianGame,
    agents: List[Tuple[int, str]],
    agent_actions: List[List[str]],
    nash_result: NashResult,
) -> List[Dict[str, np.ndarray]]:
    """Convert Nash equilibrium on expanded game back to BNE strategies."""
    strategies: List[Dict[str, np.ndarray]] = [
        {} for _ in game.players
    ]

    if not nash_result.equilibria:
        return strategies

    eq = nash_result.equilibria[0]
    for k, (i, t) in enumerate(agents):
        strategies[i][t] = eq[k]

    return strategies


def bayesian_nash_ibr(
    game: BayesianGame,
    n_iter: int = 500,
    tol: float = 1e-7,
    seed: int = 42,
) -> BayesianNEResult:
    """Iterated Best Response for Bayesian Nash Equilibrium.

    Caveat: may cycle; convergence not guaranteed in general.
    Each strategy[i][t] = probability vector over actions.
    """
    rng = np.random.default_rng(seed)
    n_players = len(game.players)

    # Initialize strategies randomly
    strategies: List[Dict[str, np.ndarray]] = []
    for i, player in enumerate(game.players):
        type_strats: Dict[str, np.ndarray] = {}
        ts = player.type_space or ["__default__"]
        for t in ts:
            n_actions = len(player.strategy_set)
            x = rng.dirichlet(np.ones(n_actions))
            type_strats[t] = x
        strategies.append(type_strats)

    for iteration in range(n_iter):
        max_change = 0.0
        new_strategies = [dict(s) for s in strategies]

        for i, player in enumerate(game.players):
            ts = player.type_space or ["__default__"]
            for t in ts:
                eu = _ibr_expected_utilities(game, strategies, i, t)
                best_action = int(np.argmax(eu))
                new_strat = np.zeros(len(player.strategy_set))
                new_strat[best_action] = 1.0
                change = float(np.max(np.abs(new_strat - strategies[i].get(t, new_strat))))
                max_change = max(max_change, change)
                new_strategies[i][t] = new_strat

        strategies = new_strategies
        if max_change < tol:
            break

    return BayesianNEResult(
        concept="ibr",
        strategies=strategies,
        notes=f"IBR ran {n_iter} iterations. Convergence not guaranteed in general.",
    )


def _ibr_expected_utilities(
    game: BayesianGame,
    strategies: List[Dict[str, np.ndarray]],
    player_i: int,
    type_ti: str,
) -> np.ndarray:
    """Compute expected utility for player i of type ti for each action."""
    player = game.players[player_i]
    n_actions = len(player.strategy_set)
    eu = np.zeros(n_actions)

    type_spaces = [
        (p.type_space or ["__default__"])
        for p in game.players
    ]

    for type_combo in itertools.product(*[type_spaces[j] for j in range(len(game.players)) if j != player_i]):
        # Build full type profile
        type_profile_list = []
        other_idx = 0
        for j in range(len(game.players)):
            if j == player_i:
                type_profile_list.append(type_ti)
            else:
                type_profile_list.append(type_combo[other_idx])
                other_idx += 1

        type_tuple = tuple(type_profile_list)

        # Probability of others' types (beliefs)
        prob = 1.0
        for j, tj in enumerate(type_profile_list):
            if j == player_i:
                continue
            beliefs = game.players[j].beliefs or {}
            denom = len(type_spaces[j])
            prob *= beliefs.get(tj, 1.0 / denom)

        if prob < 1e-12:
            continue

        type_payoffs = game.payoffs.get(type_tuple, {})

        # Sum over others' actions (mixed strategies)
        for action_combo in itertools.product(*[range(len(game.players[j].strategy_set))
                                                for j in range(len(game.players))
                                                if j != player_i]):
            # Probability of this action combo
            action_prob = 1.0
            other_idx2 = 0
            action_list = []
            for j in range(len(game.players)):
                if j == player_i:
                    pass  # will iterate over all actions for player i
                else:
                    tj = type_profile_list[j]
                    strat = strategies[j].get(tj, np.ones(len(game.players[j].strategy_set)) /
                                              len(game.players[j].strategy_set))
                    a_idx = action_combo[other_idx2]
                    action_prob *= strat[a_idx]
                    action_list.append((j, game.players[j].strategy_set[a_idx]))
                    other_idx2 += 1

            if action_prob < 1e-12:
                continue

            for ai, action_i in enumerate(player.strategy_set):
                # Build full action tuple
                full_action_list = []
                other_idx3 = 0
                for j in range(len(game.players)):
                    if j == player_i:
                        full_action_list.append(action_i)
                    else:
                        full_action_list.append(action_list[other_idx3][1])
                        other_idx3 += 1
                action_tuple = tuple(full_action_list)

                pay = type_payoffs.get(action_tuple, [0.0] * len(game.players))
                eu[ai] += prob * action_prob * pay[player_i]

    return eu
