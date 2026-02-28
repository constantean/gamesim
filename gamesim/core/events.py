from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Event:
    """An event that modifies a game at a specific round.

    Supported kinds:
      - "payoff_shock"  : add delta to payoffs[player][action] entries
      - "action_ban"    : remove an action from a player's available set
      - "info_reveal"   : mark game as having perfect info from this round
      - "type_change"   : update a Bayesian player's beliefs
    """

    round: int
    kind: str
    target_player: Optional[int]
    params: Dict[str, Any] = field(default_factory=dict)

    SUPPORTED = {"payoff_shock", "action_ban", "info_reveal", "type_change"}

    def __post_init__(self) -> None:
        if self.kind not in self.SUPPORTED:
            raise ValueError(
                f"Unknown event kind {self.kind!r}. "
                f"Supported: {self.SUPPORTED}"
            )


def apply_events(game, round_num: int, events: List[Event]):
    """Return a (shallow) copy of game with applicable events applied.

    Only events with event.round == round_num are applied.
    """
    from gamesim.core.games import (
        NormalFormGame,
        RepeatedGame,
        ExtensiveFormGame,
        BayesianGame,
    )

    applicable = [e for e in events if e.round == round_num]
    if not applicable:
        return game

    game = copy.deepcopy(game)

    for event in applicable:
        if event.kind == "payoff_shock":
            _apply_payoff_shock(game, event)
        elif event.kind == "action_ban":
            _apply_action_ban(game, event)
        elif event.kind == "info_reveal":
            if isinstance(game, ExtensiveFormGame):
                game.has_perfect_information = True
        elif event.kind == "type_change":
            _apply_type_change(game, event)

    return game


def _apply_payoff_shock(game, event: Event) -> None:
    """Add delta to payoff entries for the target player."""
    from gamesim.core.games import NormalFormGame, RepeatedGame

    delta = event.params.get("delta", 0.0)
    if isinstance(game, NormalFormGame):
        if event.target_player is not None:
            game.payoffs[..., event.target_player] += delta
        else:
            game.payoffs += delta
    elif isinstance(game, RepeatedGame):
        if event.target_player is not None:
            game.stage_game.payoffs[..., event.target_player] += delta
        else:
            game.stage_game.payoffs += delta


def _apply_action_ban(game, event: Event) -> None:
    """Remove an action from a player's strategy set."""
    from gamesim.core.games import NormalFormGame

    action = event.params.get("action")
    player_idx = event.target_player
    if action is None or player_idx is None:
        return

    if isinstance(game, NormalFormGame):
        player = game.players[player_idx]
        if action in player.strategy_set:
            idx = player.strategy_set.index(action)
            player.strategy_set = [
                s for s in player.strategy_set if s != action
            ]
            # Slice payoffs to remove the banned action's dimension
            game.payoffs = _delete_axis(game.payoffs, player_idx, idx)


def _delete_axis(arr, axis: int, idx: int):
    import numpy as np
    return np.delete(arr, idx, axis=axis)


def _apply_type_change(game, event: Event) -> None:
    """Update beliefs of a Bayesian player."""
    from gamesim.core.games import BayesianGame

    player_idx = event.target_player
    new_beliefs = event.params.get("beliefs")
    if player_idx is None or new_beliefs is None:
        return

    if isinstance(game, BayesianGame):
        game.players[player_idx].beliefs = new_beliefs
