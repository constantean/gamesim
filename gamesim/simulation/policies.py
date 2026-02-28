"""Simulation policies for repeated/sequential games."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np


class Policy(ABC):
    """Abstract base class for all policies."""

    @abstractmethod
    def choose(self, player_idx: int, history: List[Dict], game: Any) -> str:
        """Choose an action given history and game state.

        Parameters
        ----------
        player_idx: index of the player this policy controls
        history: list of round records, each a dict with "actions" and "payoffs"
        game: the game object (for accessing strategy sets, etc.)

        Returns
        -------
        The chosen action string.
        """
        ...

    def reset(self) -> None:
        """Reset internal state at the start of a new run."""
        pass


class PurePolicy(Policy):
    """Always play a fixed action."""

    def __init__(self, action: str) -> None:
        self.action = action

    def choose(self, player_idx: int, history: List[Dict], game: Any) -> str:
        return self.action


class MixedPolicy(Policy):
    """Sample from a fixed mixed strategy (probability distribution)."""

    def __init__(self, probs: np.ndarray, actions: List[str], seed: Optional[int] = None) -> None:
        self.probs = np.array(probs, dtype=float)
        self.probs /= self.probs.sum()
        self.actions = actions
        self._rng = np.random.default_rng(seed)

    def choose(self, player_idx: int, history: List[Dict], game: Any) -> str:
        idx = self._rng.choice(len(self.actions), p=self.probs)
        return self.actions[idx]


class TitForTat(Policy):
    """Cooperate on first round; thereafter mirror the opponent's last action.

    Assumes 2-player game where opponent is (1 - player_idx).
    Default cooperative action: first strategy in set.
    Default defect action: last strategy in set.
    """

    def __init__(
        self,
        cooperate_action: Optional[str] = None,
        defect_action: Optional[str] = None,
    ) -> None:
        self.cooperate_action = cooperate_action
        self.defect_action = defect_action

    def choose(self, player_idx: int, history: List[Dict], game: Any) -> str:
        strategies = game.stage_game.players[player_idx].strategy_set \
            if hasattr(game, "stage_game") else game.players[player_idx].strategy_set

        cooperate = self.cooperate_action or strategies[0]
        defect = self.defect_action or (strategies[-1] if len(strategies) > 1 else strategies[0])

        if not history:
            return cooperate

        opponent_idx = 1 - player_idx
        last_round = history[-1]
        opponent_action = last_round["actions"][opponent_idx]

        # Mirror opponent: if they cooperated, cooperate; else defect
        opp_strategies = game.stage_game.players[opponent_idx].strategy_set \
            if hasattr(game, "stage_game") else game.players[opponent_idx].strategy_set
        opp_cooperate = opp_strategies[0]

        if opponent_action == opp_cooperate:
            return cooperate
        return defect


class GrimTrigger(Policy):
    """Cooperate until the first defection, then defect forever."""

    def __init__(
        self,
        cooperate_action: Optional[str] = None,
        defect_action: Optional[str] = None,
    ) -> None:
        self.cooperate_action = cooperate_action
        self.defect_action = defect_action
        self._triggered = False

    def reset(self) -> None:
        self._triggered = False

    def choose(self, player_idx: int, history: List[Dict], game: Any) -> str:
        strategies = game.stage_game.players[player_idx].strategy_set \
            if hasattr(game, "stage_game") else game.players[player_idx].strategy_set

        cooperate = self.cooperate_action or strategies[0]
        defect = self.defect_action or (strategies[-1] if len(strategies) > 1 else strategies[0])

        if self._triggered:
            return defect

        if history:
            opponent_idx = 1 - player_idx
            last_round = history[-1]
            opponent_action = last_round["actions"][opponent_idx]

            opp_strategies = game.stage_game.players[opponent_idx].strategy_set \
                if hasattr(game, "stage_game") else game.players[opponent_idx].strategy_set
            opp_cooperate = opp_strategies[0]

            if opponent_action != opp_cooperate:
                self._triggered = True
                return defect

        return cooperate


class AlternatingPolicy(Policy):
    """Cycles through actions in order. Useful for testing."""

    def __init__(self, actions: Optional[List[str]] = None) -> None:
        self._actions = actions
        self._idx = 0

    def reset(self) -> None:
        self._idx = 0

    def choose(self, player_idx: int, history: List[Dict], game: Any) -> str:
        actions = self._actions
        if actions is None:
            actions = game.stage_game.players[player_idx].strategy_set \
                if hasattr(game, "stage_game") else game.players[player_idx].strategy_set
        action = actions[self._idx % len(actions)]
        self._idx += 1
        return action


# ---------------------------------------------------------------------------
# Factory: build a Policy from a string description
# ---------------------------------------------------------------------------

def make_policy(desc: str, game: Any, player_idx: int) -> Policy:
    """Create a Policy from a string descriptor.

    Descriptors:
      "tit_for_tat"       → TitForTat
      "grim_trigger"      → GrimTrigger
      "always_X"          → PurePolicy("X")
      "mixed:0.5,0.5"     → MixedPolicy([0.5, 0.5], player's strategies)
      "alternating"       → AlternatingPolicy
    """
    desc = desc.strip()
    if desc == "tit_for_tat":
        return TitForTat()
    elif desc == "grim_trigger":
        return GrimTrigger()
    elif desc.startswith("always_"):
        action = desc[len("always_"):]
        return PurePolicy(action)
    elif desc.startswith("mixed:"):
        probs_str = desc[len("mixed:"):]
        probs = [float(x) for x in probs_str.split(",")]
        strategies = (
            game.stage_game.players[player_idx].strategy_set
            if hasattr(game, "stage_game")
            else game.players[player_idx].strategy_set
        )
        return MixedPolicy(np.array(probs), strategies)
    elif desc == "alternating":
        return AlternatingPolicy()
    else:
        # Assume it's an action name
        return PurePolicy(desc)
