from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Player:
    """Represents a player in any game type."""

    id: int
    name: str
    strategy_set: List[str]
    type_space: Optional[List[str]] = None   # for Bayesian games
    beliefs: Optional[Dict[str, float]] = None  # type → prior probability

    def __post_init__(self) -> None:
        if not self.strategy_set:
            raise ValueError(f"Player {self.name!r} must have a non-empty strategy_set.")
        if self.beliefs is not None:
            total = sum(self.beliefs.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"Player {self.name!r} beliefs must sum to 1.0 (got {total})."
                )
