"""YAML / JSON loader for gamesim game definitions and search templates."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Union

import numpy as np
import yaml

from gamesim.core.games import (
    BayesianGame,
    CooperativeGame,
    EFGNode,
    ExtensiveFormGame,
    NormalFormGame,
    RepeatedGame,
)
from gamesim.core.player import Player
from gamesim.search.search import ParamSpec, SearchConfig


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_game(
    path: str,
) -> Union[NormalFormGame, ExtensiveFormGame, RepeatedGame, CooperativeGame, BayesianGame]:
    """Load a game definition from a YAML or JSON file."""
    data = _read_file(path)
    game_type = data.get("type", "").lower()

    if game_type == "normal_form":
        return _load_normal_form(data)
    elif game_type == "extensive_form":
        return _load_extensive_form(data)
    elif game_type == "repeated":
        return _load_repeated(data)
    elif game_type == "cooperative":
        return _load_cooperative(data)
    elif game_type == "bayesian":
        return _load_bayesian(data)
    else:
        raise ValueError(f"Unknown game type: {game_type!r}")


def load_search_config(path: str) -> SearchConfig:
    """Load a search template YAML/JSON file."""
    data = _read_file(path)
    return _load_search_config(data)


def eval_payoff_template(template: str, params: Dict[str, Any]) -> np.ndarray:
    """Evaluate a payoff template string with given parameters.

    Uses eval() with empty builtins — sandboxed enough for trusted YAML files.
    Security caveat: do NOT use with untrusted input.
    """
    import numpy as np  # available inside eval
    safe_globals = {"__builtins__": {}, "np": np}
    result = eval(template, safe_globals, params)  # noqa: S307
    return np.array(result, dtype=float)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _read_file(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Game file not found: {path}")
    text = p.read_text()
    if p.suffix in (".yaml", ".yml"):
        return yaml.safe_load(text)
    elif p.suffix == ".json":
        return json.loads(text)
    else:
        # Try YAML as fallback
        return yaml.safe_load(text)


def _load_players(player_defs: List[Dict]) -> List[Player]:
    players = []
    for pd in player_defs:
        type_space = pd.get("type_space")
        beliefs_raw = pd.get("beliefs")
        strategy_set = pd.get("strategies", pd.get("strategy_set", ["_"]))
        if not strategy_set:
            strategy_set = ["_"]
        players.append(
            Player(
                id=pd["id"],
                name=pd.get("name", f"Player {pd['id']}"),
                strategy_set=strategy_set,
                type_space=type_space,
                beliefs=beliefs_raw,
            )
        )
    return players


def _load_normal_form(data: Dict) -> NormalFormGame:
    players = _load_players(data["players"])
    raw = data["payoff_matrix"]["data"]
    payoffs = np.array(raw, dtype=float)
    return NormalFormGame(
        players=players,
        payoffs=payoffs,
        is_zero_sum=data.get("zero_sum", False),
        is_symmetric=data.get("symmetric", False),
        name=data.get("name", ""),
        metadata=data.get("metadata", {}),
    )


def _load_extensive_form(data: Dict) -> ExtensiveFormGame:
    players_def = data.get("players", [])
    players = _load_players(players_def) if players_def else []

    root = _parse_efg_node("root", data["tree"])
    return ExtensiveFormGame(
        players=players,
        root=root,
        has_perfect_information=data.get("perfect_information", True),
        name=data.get("name", ""),
    )


def _parse_efg_node(node_id: str, node_data: Dict) -> EFGNode:
    if node_data.get("terminal", False) or "payoffs" in node_data:
        return EFGNode(
            node_id=node_id,
            player=None,
            payoffs=node_data["payoffs"],
        )

    player = node_data.get("player")
    if player == "chance":
        player = -1

    actions_raw = node_data.get("actions", {})
    actions = {
        action: _parse_efg_node(f"{node_id}.{action}", child)
        for action, child in actions_raw.items()
    }

    return EFGNode(
        node_id=node_id,
        player=player,
        actions=actions,
        information_set=node_data.get("information_set"),
        chance_probs=node_data.get("chance_probs"),
    )


def _load_repeated(data: Dict) -> RepeatedGame:
    stage_data = data["stage_game"]
    stage_game = _load_normal_form(stage_data)
    horizon_raw = data.get("horizon", "inf")
    horizon: Union[int, float]
    if horizon_raw in ("inf", "infinity", float("inf")):
        horizon = float("inf")
    else:
        horizon = int(horizon_raw)
    return RepeatedGame(
        stage_game=stage_game,
        horizon=horizon,
        discount_factor=float(data.get("discount_factor", 1.0)),
        name=data.get("name", ""),
    )


def _load_cooperative(data: Dict) -> CooperativeGame:
    players = _load_players(data["players"])
    raw_cf = data.get("coalition_values", {})
    cf: Dict[FrozenSet[int], float] = {}
    for key_str, val in raw_cf.items():
        # Parse strings like "{}", "{0}", "{0,1}", "{0,1,2}"
        key_str = key_str.strip()
        if key_str in ("{}", "empty", "{}"):
            coalition: FrozenSet[int] = frozenset()
        else:
            # Remove braces and split
            inner = re.sub(r"[{}]", "", key_str)
            if inner.strip():
                coalition = frozenset(int(x.strip()) for x in inner.split(","))
            else:
                coalition = frozenset()
        cf[coalition] = float(val)
    return CooperativeGame(
        players=players,
        characteristic_function=cf,
        name=data.get("name", ""),
    )


def _load_bayesian(data: Dict) -> BayesianGame:
    players = _load_players(data["players"])
    raw_payoffs = data.get("payoffs_by_type_profile", {})

    payoffs: Dict[Tuple, Dict[Tuple, List[float]]] = {}
    for type_str, action_map in raw_payoffs.items():
        type_tuple = tuple(t.strip() for t in type_str.split(","))
        action_dict: Dict[Tuple, List[float]] = {}
        for action_str, pay_list in action_map.items():
            action_tuple = tuple(a.strip() for a in action_str.split(","))
            action_dict[action_tuple] = list(pay_list)
        payoffs[type_tuple] = action_dict

    return BayesianGame(
        players=players,
        payoffs=payoffs,
        name=data.get("name", ""),
    )


def _load_search_config(data: Dict) -> SearchConfig:
    params_raw = data.get("parameters", {})
    parameters: Dict[str, ParamSpec] = {}
    for name, spec in params_raw.items():
        parameters[name] = ParamSpec(
            type=spec.get("type", "float"),
            range=tuple(spec["range"]) if "range" in spec else None,
            choices=spec.get("choices"),
            step=spec.get("step"),
        )

    return SearchConfig(
        game_type=data.get("game_type", "normal_form"),
        parameters=parameters,
        payoff_template=data.get("payoff_template", ""),
        objective=data.get("objective", "focal_utility"),
        focal_player=int(data.get("focal_player", 0)),
        concept=data.get("concept", "nash"),
        constraints=data.get("constraints", []),
        sim_runs=int(data.get("sim_runs", 1000)),
        ideal_predicate=data.get("ideal_predicate", ""),
        players_def=data.get("players", []),
    )
