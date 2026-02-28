"""Parameter search for incentive design: RandomSearch, GridSearch, HillClimb."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class ParamSpec:
    type: str               # "float" | "int" | "choice"
    range: Optional[Tuple] = None   # (min, max)
    choices: Optional[List] = None
    step: Optional[float] = None    # for grid search


@dataclass
class SearchConfig:
    game_type: str          # "normal_form" | "repeated" | "bayesian" | "cooperative"
    parameters: Dict[str, ParamSpec]
    payoff_template: str
    objective: str          # "focal_utility" | "prob_ideal" | custom expr
    focal_player: int
    concept: str            # equilibrium concept for solve step
    constraints: List[str] = field(default_factory=list)
    sim_runs: int = 1000
    ideal_predicate: str = ""
    players_def: List[Dict] = field(default_factory=list)


@dataclass
class SearchReport:
    best_config: Dict[str, Any]
    best_value: float
    df: pd.DataFrame
    notes: str = ""


# ---------------------------------------------------------------------------
# Search algorithms
# ---------------------------------------------------------------------------

class RandomSearch:
    """Uniformly sample `budget` configurations and evaluate each."""

    def __init__(self, config: SearchConfig, budget: int, seed: int = 42) -> None:
        self.config = config
        self.budget = budget
        self.rng = np.random.default_rng(seed)

    def run(self, eval_fn: Callable[[Dict], float]) -> SearchReport:
        records = []
        for _ in range(self.budget):
            params = _sample_params(self.config.parameters, self.rng)
            if not _check_constraints(params, self.config.constraints):
                continue
            try:
                obj = eval_fn(params)
            except Exception as e:
                obj = float("nan")
            records.append({**params, "objective": obj})

        df = pd.DataFrame(records)
        if df.empty or df["objective"].isna().all():
            return SearchReport(best_config={}, best_value=float("nan"), df=df,
                                notes="No feasible configurations found.")
        best_idx = df["objective"].idxmax()
        best_row = df.loc[best_idx]
        param_names = list(self.config.parameters.keys())
        best_config = {k: best_row[k] for k in param_names if k in best_row}
        return SearchReport(
            best_config=best_config,
            best_value=float(best_row["objective"]),
            df=df,
        )


class GridSearch:
    """Enumerate Cartesian product of discretised parameter ranges."""

    def __init__(self, config: SearchConfig, budget: int, seed: int = 42) -> None:
        self.config = config
        self.budget = budget
        self.rng = np.random.default_rng(seed)

    def run(self, eval_fn: Callable[[Dict], float]) -> SearchReport:
        grids = _build_grids(self.config.parameters)
        param_names = list(grids.keys())
        grid_values = list(grids.values())

        total = 1
        for gv in grid_values:
            total *= len(gv)

        if total > self.budget * 10:
            warnings.warn(
                f"Grid search product ({total}) exceeds budget*10 ({self.budget * 10}). "
                "Consider reducing step sizes or using random search.",
                UserWarning,
                stacklevel=2,
            )

        records = []
        for combo in itertools.product(*grid_values):
            params = dict(zip(param_names, combo))
            if not _check_constraints(params, self.config.constraints):
                continue
            try:
                obj = eval_fn(params)
            except Exception:
                obj = float("nan")
            records.append({**params, "objective": obj})

        df = pd.DataFrame(records)
        if df.empty or df["objective"].isna().all():
            return SearchReport(best_config={}, best_value=float("nan"), df=df,
                                notes="No feasible configurations found.")
        best_idx = df["objective"].idxmax()
        best_row = df.loc[best_idx]
        best_config = {k: best_row[k] for k in param_names if k in best_row}
        return SearchReport(
            best_config=best_config,
            best_value=float(best_row["objective"]),
            df=df,
        )


class HillClimb:
    """Simple hill-climbing with restarts.

    At each step, perturb each parameter by ±step; accept if objective improves.
    Restart on plateau.
    """

    def __init__(
        self,
        config: SearchConfig,
        budget: int,
        seed: int = 42,
        n_restarts: int = 5,
    ) -> None:
        self.config = config
        self.budget = budget
        self.rng = np.random.default_rng(seed)
        self.n_restarts = n_restarts

    def run(self, eval_fn: Callable[[Dict], float]) -> SearchReport:
        records = []
        best_config: Dict[str, Any] = {}
        best_value = float("-inf")

        budget_per_restart = self.budget // max(self.n_restarts, 1)

        for restart in range(self.n_restarts):
            current = _sample_feasible(self.config.parameters, self.config.constraints,
                                       self.rng, max_tries=100)
            if current is None:
                continue

            try:
                current_val = eval_fn(current)
            except Exception:
                current_val = float("-inf")

            records.append({**current, "objective": current_val})
            plateau_count = 0

            for step in range(budget_per_restart):
                improved = False
                for name, spec in self.config.parameters.items():
                    for direction in (+1, -1):
                        neighbour = dict(current)
                        neighbour[name] = _perturb(current[name], spec, direction, self.rng)
                        if not _check_constraints(neighbour, self.config.constraints):
                            continue
                        try:
                            neighbour_val = eval_fn(neighbour)
                        except Exception:
                            neighbour_val = float("-inf")
                        records.append({**neighbour, "objective": neighbour_val})
                        if neighbour_val > current_val + 1e-9:
                            current = neighbour
                            current_val = neighbour_val
                            improved = True

                if current_val > best_value:
                    best_value = current_val
                    best_config = dict(current)

                if not improved:
                    plateau_count += 1
                    if plateau_count >= 3:
                        break  # restart
                else:
                    plateau_count = 0

        df = pd.DataFrame(records).drop_duplicates()
        return SearchReport(
            best_config=best_config,
            best_value=best_value,
            df=df,
            notes=f"HillClimb: {self.n_restarts} restarts, budget={self.budget}",
        )


# ---------------------------------------------------------------------------
# Evaluation pipeline
# ---------------------------------------------------------------------------

def run_search(
    config: SearchConfig,
    method: str = "random",
    budget: int = 500,
    output_csv: Optional[str] = None,
    seed: int = 42,
) -> SearchReport:
    """Run the full search pipeline with the given config and method."""
    eval_fn = _build_eval_fn(config)

    if method == "random":
        searcher = RandomSearch(config, budget, seed)
    elif method == "grid":
        searcher = GridSearch(config, budget, seed)
    elif method == "hill_climb":
        searcher = HillClimb(config, budget, seed)
    else:
        raise ValueError(f"Unknown search method: {method!r}")

    report = searcher.run(eval_fn)

    if output_csv:
        report.df.to_csv(output_csv, index=False)

    return report


def _build_eval_fn(config: SearchConfig) -> Callable[[Dict], float]:
    """Build the evaluation function for a SearchConfig."""
    from gamesim.io.loader import eval_payoff_template, _load_players
    from gamesim.core.games import NormalFormGame, RepeatedGame
    from gamesim.solvers.nash import find_nash, _compute_expected_payoffs
    from gamesim.simulation.engine import SimulationEngine

    engine = SimulationEngine()

    def eval_fn(params: Dict[str, Any]) -> float:
        # 1. Build game from template
        try:
            payoff_array = eval_payoff_template(config.payoff_template, params)
        except Exception as e:
            return float("nan")

        players = _load_players(config.players_def) if config.players_def else []
        if not players:
            # Infer from payoff shape
            n_players = payoff_array.shape[-1]
            n_actions = payoff_array.shape[0]
            from gamesim.core.player import Player
            players = [
                Player(id=i, name=f"P{i}", strategy_set=[f"a{j}" for j in range(
                    payoff_array.shape[i] if i < len(payoff_array.shape) - 1 else n_actions
                )])
                for i in range(n_players)
            ]

        game = NormalFormGame(players=players, payoffs=payoff_array)

        # 2. Solve
        try:
            if config.concept == "nash":
                result = find_nash(game)
                if not result.equilibria:
                    return float("nan")
                eq = result.equilibria[0]
            else:
                result = find_nash(game)
                eq = result.equilibria[0] if result.equilibria else None
                if eq is None:
                    return float("nan")
        except Exception:
            return float("nan")

        # 3. Simulate
        try:
            sim = engine.run(
                game=game,
                profile_or_policies=eq,
                n_runs=config.sim_runs,
                focal_player=config.focal_player,
                ideal_predicate=config.ideal_predicate,
                seed=42,
            )
        except Exception:
            return float("nan")

        # 4. Compute objective
        if config.objective == "focal_utility":
            return sim.mean_utility
        elif config.objective == "prob_ideal":
            return sim.prob_ideal
        else:
            # Custom expression over sim result
            try:
                ctx = {
                    "mean_utility": sim.mean_utility,
                    "prob_ideal": sim.prob_ideal,
                    "cooperation_rate": sim.cooperation_rate,
                    "__builtins__": {},
                }
                ctx.update(params)
                return float(eval(config.objective, {"__builtins__": {}}, ctx))  # noqa: S307
            except Exception:
                return float("nan")

    return eval_fn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_params(
    parameters: Dict[str, ParamSpec],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    params = {}
    for name, spec in parameters.items():
        if spec.type == "choice" and spec.choices:
            idx = int(rng.integers(0, len(spec.choices)))
            params[name] = spec.choices[idx]
        elif spec.type == "int" and spec.range:
            lo, hi = spec.range
            params[name] = int(rng.integers(int(lo), int(hi) + 1))
        else:  # float
            lo, hi = spec.range or (0.0, 1.0)
            params[name] = float(rng.uniform(lo, hi))
    return params


def _sample_feasible(
    parameters: Dict[str, ParamSpec],
    constraints: List[str],
    rng: np.random.Generator,
    max_tries: int = 100,
) -> Optional[Dict[str, Any]]:
    for _ in range(max_tries):
        params = _sample_params(parameters, rng)
        if _check_constraints(params, constraints):
            return params
    return None


def _check_constraints(params: Dict[str, Any], constraints: List[str]) -> bool:
    for expr in constraints:
        try:
            if not eval(expr, {"__builtins__": {}}, params):  # noqa: S307
                return False
        except Exception:
            return False
    return True


def _build_grids(parameters: Dict[str, ParamSpec]) -> Dict[str, List]:
    grids = {}
    for name, spec in parameters.items():
        if spec.type == "choice" and spec.choices:
            grids[name] = list(spec.choices)
        elif spec.type == "int" and spec.range:
            lo, hi = int(spec.range[0]), int(spec.range[1])
            step = int(spec.step or 1)
            grids[name] = list(range(lo, hi + 1, step))
        else:
            lo, hi = spec.range or (0.0, 1.0)
            step = spec.step or (hi - lo) / 10.0
            grids[name] = list(np.arange(lo, hi + step / 2, step))
    return grids


def _perturb(
    value: Any,
    spec: ParamSpec,
    direction: int,
    rng: np.random.Generator,
) -> Any:
    if spec.type == "choice" and spec.choices:
        idx = spec.choices.index(value)
        new_idx = (idx + direction) % len(spec.choices)
        return spec.choices[new_idx]
    elif spec.type == "int" and spec.range:
        step = int(spec.step or 1)
        lo, hi = int(spec.range[0]), int(spec.range[1])
        return max(lo, min(hi, int(value) + direction * step))
    else:
        lo, hi = spec.range or (0.0, 1.0)
        step = spec.step or (hi - lo) / 20.0
        new_val = float(value) + direction * step
        return max(lo, min(hi, new_val))
