"""Backward induction solver for extensive-form games (SPE)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from gamesim.core.games import EFGNode, ExtensiveFormGame, NormalFormGame
from gamesim.core.player import Player


class NotSupportedError(Exception):
    pass


@dataclass
class SPEResult:
    strategy_profile: Dict[str, str]       # node_id → chosen_action
    expected_payoffs: np.ndarray
    tree_values: Dict[str, np.ndarray]     # node_id → payoff vector at that node


def backward_induction(game: ExtensiveFormGame) -> SPEResult:
    """Compute Subgame Perfect Equilibrium via backward induction.

    Raises NotSupportedError for imperfect-information games.
    """
    if not game.has_perfect_information:
        raise NotSupportedError(
            "Backward induction requires perfect information. "
            "For imperfect-information EFGs, convert to normal form first "
            "using to_normal_form(game) and then apply a Nash solver."
        )

    strategy_profile: Dict[str, str] = {}
    tree_values: Dict[str, np.ndarray] = {}

    root_value = _recurse(game.root, strategy_profile, tree_values)
    tree_values[game.root.node_id] = root_value

    return SPEResult(
        strategy_profile=strategy_profile,
        expected_payoffs=root_value,
        tree_values=tree_values,
    )


def _recurse(
    node: EFGNode,
    strategy_profile: Dict[str, str],
    tree_values: Dict[str, np.ndarray],
) -> np.ndarray:
    """Recursively compute payoff vector for a node."""
    # Terminal node
    if node.is_terminal():
        return np.array(node.payoffs, dtype=float)

    # Compute child values first
    child_values: Dict[str, np.ndarray] = {}
    for action, child in node.actions.items():
        child_values[action] = _recurse(child, strategy_profile, tree_values)
        tree_values[child.node_id] = child_values[action]

    # Chance node
    if node.is_chance():
        probs = node.chance_probs or {}
        total_prob = sum(probs.get(a, 0.0) for a in node.actions)
        value = np.zeros_like(next(iter(child_values.values())))
        for action, cv in child_values.items():
            prob = probs.get(action, 1.0 / len(node.actions))
            value += prob * cv
        return value

    # Player node — choose action that maximises own payoff
    player_idx = node.player
    best_action = max(child_values, key=lambda a: child_values[a][player_idx])
    strategy_profile[node.node_id] = best_action
    node.spe_action = best_action
    return child_values[best_action]


# ---------------------------------------------------------------------------
# to_normal_form: convert small EFG to NormalFormGame
# ---------------------------------------------------------------------------

def to_normal_form(game: ExtensiveFormGame) -> NormalFormGame:
    """Convert an extensive-form game to normal form.

    Each pure strategy for a player is a mapping node_id → action for every
    information set (node) where that player acts.

    Only practical for small trees (exponential blowup).
    """
    n_players = len(game.players)

    # Collect all player nodes per player
    player_nodes: Dict[int, List[EFGNode]] = {i: [] for i in range(n_players)}
    _collect_player_nodes(game.root, player_nodes)

    # Generate all pure strategies for each player
    pure_strategies: List[List[Dict[str, str]]] = []
    for i in range(n_players):
        nodes = player_nodes[i]
        action_lists = [list(node.actions.keys()) for node in nodes]
        node_ids = [node.node_id for node in nodes]
        player_strats = []
        for combo in itertools.product(*action_lists):
            strat = {nid: act for nid, act in zip(node_ids, combo)}
            player_strats.append(strat)
        pure_strategies.append(player_strats)

    # Build payoff tensor
    sizes = [len(ps) for ps in pure_strategies]
    payoffs = np.zeros(sizes + [n_players])

    idx_tuples = list(itertools.product(*[range(s) for s in sizes]))
    for idx_tuple in idx_tuples:
        profile = [pure_strategies[i][idx_tuple[i]] for i in range(n_players)]
        outcome = _play_tree(game.root, profile)
        payoffs[idx_tuple] = outcome

    # Build strategy set labels
    new_players = []
    for i, p in enumerate(game.players):
        labels = [
            ",".join(f"{nid}:{act}" for nid, act in sorted(s.items()))
            for s in pure_strategies[i]
        ]
        new_players.append(Player(
            id=p.id,
            name=p.name,
            strategy_set=labels,
        ))

    return NormalFormGame(
        players=new_players,
        payoffs=payoffs,
        name=f"{game.name} (normal form)",
    )


def _collect_player_nodes(
    node: EFGNode, player_nodes: Dict[int, List[EFGNode]]
) -> None:
    if node.is_terminal():
        return
    if not node.is_chance() and node.player is not None:
        if node not in player_nodes[node.player]:
            player_nodes[node.player].append(node)
    for child in node.actions.values():
        _collect_player_nodes(child, player_nodes)


def _play_tree(
    node: EFGNode, profile: List[Dict[str, str]]
) -> np.ndarray:
    """Traverse the tree following the given strategy profile, return terminal payoffs."""
    if node.is_terminal():
        return np.array(node.payoffs, dtype=float)

    if node.is_chance():
        # For conversion purposes, pick uniformly or by probs
        probs = node.chance_probs or {}
        result = np.zeros(len(next(iter(profile[0].values())) if profile else []))
        children = list(node.actions.items())
        total = sum(probs.get(a, 1.0 / len(children)) for a, _ in children)
        # Recurse with expected value
        n_players = None
        child_results = []
        for action, child in children:
            prob = probs.get(action, 1.0 / len(children)) / total
            child_val = _play_tree(child, profile)
            child_results.append((prob, child_val))
        n = len(child_results[0][1])
        result = np.zeros(n)
        for prob, val in child_results:
            result += prob * val
        return result

    # Player node
    player_idx = node.player
    action = profile[player_idx].get(node.node_id)
    if action is None or action not in node.actions:
        # Fall back to first action
        action = next(iter(node.actions))
    return _play_tree(node.actions[action], profile)
