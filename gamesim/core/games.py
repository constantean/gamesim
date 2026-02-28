from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Collection, Dict, FrozenSet, List, Optional, Tuple, Union

import numpy as np

from .player import Player


@dataclass
class NormalFormGame:
    """N-player normal-form (strategic-form) game.

    payoffs shape: (*[|S_i| for i in players], n_players)
    payoffs[i, j, k] = payoff to player k when p0 plays action i, p1 plays j, etc.
    """

    players: List[Player]
    payoffs: np.ndarray
    is_zero_sum: bool = False
    is_symmetric: bool = False
    name: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.players)
        expected_shape = tuple(len(p.strategy_set) for p in self.players) + (n,)
        if self.payoffs.shape != expected_shape:
            raise ValueError(
                f"payoffs shape {self.payoffs.shape} does not match "
                f"expected {expected_shape} for {n} players."
            )


@dataclass
class EFGNode:
    """A node in an extensive-form game tree."""

    node_id: str
    player: Optional[int]            # None = terminal, -1 = chance node
    actions: Dict[str, "EFGNode"] = field(default_factory=dict)
    payoffs: Optional[List[float]] = None       # terminal nodes only
    information_set: Optional[str] = None
    chance_probs: Optional[Dict[str, float]] = None  # chance node only
    spe_action: Optional[str] = None            # filled by backward induction

    def is_terminal(self) -> bool:
        return self.player is None

    def is_chance(self) -> bool:
        return self.player == -1


@dataclass
class ExtensiveFormGame:
    """Extensive-form (sequential) game represented as a tree."""

    players: List[Player]
    root: EFGNode
    has_perfect_information: bool = True
    name: str = ""


@dataclass
class RepeatedGame:
    """Repeated game: a stage game played for horizon rounds."""

    stage_game: NormalFormGame
    horizon: Union[int, float]   # float('inf') for infinite horizon
    discount_factor: float = 1.0
    name: str = ""

    def __post_init__(self) -> None:
        if not (0.0 < self.discount_factor <= 1.0):
            raise ValueError("discount_factor must be in (0, 1].")


@dataclass
class CooperativeGame:
    """Cooperative (characteristic function) game."""

    players: List[Player]
    characteristic_function: Dict[FrozenSet[int], float]
    name: str = ""

    def v(self, coalition: Collection[int]) -> float:
        """Return the value of the given coalition."""
        key = frozenset(coalition)
        if key not in self.characteristic_function:
            # If not explicitly listed, return 0 (empty coalition default)
            return 0.0
        return self.characteristic_function[key]


@dataclass
class BayesianGame:
    """Bayesian game with private type information.

    payoffs: Dict[type_tuple_str, Dict[action_tuple_str, List[float]]]
    where type_tuple_str is e.g. "low,high" and action_tuple_str is "bid_low,bid_high".
    """

    players: List[Player]
    payoffs: Dict[Tuple, Dict[Tuple, List[float]]]
    name: str = ""
