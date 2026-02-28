"""Simulation engine for running game simulations."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np

from gamesim.core.events import Event, apply_events
from gamesim.core.games import (
    BayesianGame,
    CooperativeGame,
    EFGNode,
    ExtensiveFormGame,
    NormalFormGame,
    RepeatedGame,
)
from gamesim.simulation.policies import Policy, MixedPolicy, PurePolicy, make_policy


@dataclass
class SimResult:
    focal_player: int
    n_runs: int
    mean_utility: float
    prob_ideal: float           # fraction of runs meeting ideal_predicate
    cooperation_rate: float     # repeated games only
    deviation_gain: float       # max unilateral deviation improvement
    history: List[Dict]         # per-run summary (last N runs)


class SimulationEngine:
    """Run Monte Carlo simulations for various game types."""

    def run(
        self,
        game: Union[NormalFormGame, RepeatedGame, ExtensiveFormGame, BayesianGame],
        profile_or_policies: Any,
        n_runs: int = 1000,
        focal_player: int = 0,
        ideal_predicate: str = "",
        seed: int = 42,
        events: Optional[List[Event]] = None,
        keep_history: int = 100,
    ) -> SimResult:
        """Run n_runs simulations and return aggregated statistics.

        Parameters
        ----------
        profile_or_policies:
            For NormalFormGame: list of np.ndarray (mixed strategies) or
            dict {player_idx: action_string}.
            For RepeatedGame: list of Policy objects or dict of policy descriptors.
            For ExtensiveFormGame: dict {node_id: action}.
            For BayesianGame: list of dict {type: np.ndarray}.
        """
        rng = np.random.default_rng(seed)
        events = events or []

        run_fn = self._get_run_fn(game, profile_or_policies, events, rng)

        utilities = []
        ideal_count = 0
        histories = []
        coop_rounds = 0
        total_rounds = 0

        for run_idx in range(n_runs):
            result = run_fn(run_idx)
            u = result["payoffs"][focal_player]
            utilities.append(u)

            if ideal_predicate:
                try:
                    met = bool(eval(ideal_predicate, {"__builtins__": {}}, result))  # noqa: S307
                except Exception:
                    met = False
                if met:
                    ideal_count += 1
            else:
                ideal_count += 1  # trivially met

            if "cooperation_rounds" in result:
                coop_rounds += result["cooperation_rounds"]
                total_rounds += result["total_rounds"]

            if run_idx >= n_runs - keep_history:
                histories.append(result)

        mean_utility = float(np.mean(utilities))
        prob_ideal = ideal_count / n_runs if not ideal_predicate else ideal_count / n_runs
        coop_rate = coop_rounds / total_rounds if total_rounds > 0 else 0.0
        dev_gain = self._compute_deviation_gain(game, profile_or_policies, focal_player, rng)

        return SimResult(
            focal_player=focal_player,
            n_runs=n_runs,
            mean_utility=mean_utility,
            prob_ideal=prob_ideal if ideal_predicate else float("nan"),
            cooperation_rate=coop_rate,
            deviation_gain=dev_gain,
            history=histories,
        )

    def _get_run_fn(self, game, profile_or_policies, events, rng):
        if isinstance(game, NormalFormGame):
            return lambda run_idx: self._run_normal(game, profile_or_policies, rng)
        elif isinstance(game, RepeatedGame):
            return lambda run_idx: self._run_repeated(game, profile_or_policies, events, rng)
        elif isinstance(game, ExtensiveFormGame):
            return lambda run_idx: self._run_extensive(game, profile_or_policies, rng)
        elif isinstance(game, BayesianGame):
            return lambda run_idx: self._run_bayesian(game, profile_or_policies, rng)
        else:
            raise ValueError(f"Unsupported game type: {type(game)}")

    # ------------------------------------------------------------------
    # Normal form simulation
    # ------------------------------------------------------------------

    def _run_normal(
        self,
        game: NormalFormGame,
        profile: Any,
        rng: np.random.Generator,
    ) -> Dict:
        n = len(game.players)
        if isinstance(profile, list) and len(profile) > 0 and isinstance(profile[0], np.ndarray):
            # Mixed strategy profile
            actions = [
                int(rng.choice(len(game.players[i].strategy_set), p=profile[i]))
                for i in range(n)
            ]
        elif isinstance(profile, dict):
            actions = [
                game.players[i].strategy_set.index(str(profile[i]))
                if str(profile[i]) in game.players[i].strategy_set else 0
                for i in range(n)
            ]
        else:
            actions = [0] * n

        payoffs = game.payoffs[tuple(actions)]
        return {
            "actions": actions,
            "payoffs": list(payoffs),
        }

    # ------------------------------------------------------------------
    # Repeated game simulation
    # ------------------------------------------------------------------

    def _run_repeated(
        self,
        game: RepeatedGame,
        profile_or_policies: Any,
        events: List[Event],
        rng: np.random.Generator,
    ) -> Dict:
        n = len(game.stage_game.players)
        horizon = int(game.horizon) if game.horizon != float("inf") else 1000
        discount = game.discount_factor

        # Build policy objects
        policies = self._build_policies(game, profile_or_policies, n)
        for p in policies:
            p.reset()

        history: List[Dict] = []
        total_payoffs = np.zeros(n)
        coop_rounds = 0
        cooperate_action = game.stage_game.players[0].strategy_set[0]

        for t in range(horizon):
            current_game = apply_events(game, t, events)
            stage = current_game.stage_game if isinstance(current_game, RepeatedGame) else game.stage_game

            actions = [
                policies[i].choose(i, history, current_game)
                for i in range(n)
            ]

            action_indices = [
                stage.players[i].strategy_set.index(actions[i])
                if actions[i] in stage.players[i].strategy_set else 0
                for i in range(n)
            ]

            payoffs = stage.payoffs[tuple(action_indices)]
            disc = discount ** t
            total_payoffs += disc * payoffs

            round_record = {
                "round": t,
                "actions": actions,
                "payoffs": list(payoffs),
            }
            history.append(round_record)

            # Count cooperation (all players play cooperative = first strategy)
            if all(a == game.stage_game.players[i].strategy_set[0] for i, a in enumerate(actions)):
                coop_rounds += 1

        return {
            "payoffs": list(total_payoffs),
            "actions": [r["actions"] for r in history],
            "cooperation_rounds": coop_rounds,
            "total_rounds": horizon,
            "history": history,
        }

    def _build_policies(self, game, profile_or_policies, n) -> List[Policy]:
        if isinstance(profile_or_policies, list):
            result = []
            for i, p in enumerate(profile_or_policies):
                if isinstance(p, Policy):
                    result.append(p)
                elif isinstance(p, np.ndarray):
                    strategies = game.stage_game.players[i].strategy_set \
                        if hasattr(game, "stage_game") else game.players[i].strategy_set
                    result.append(MixedPolicy(p, strategies))
                elif isinstance(p, str):
                    result.append(make_policy(p, game, i))
                else:
                    result.append(PurePolicy(game.stage_game.players[i].strategy_set[0]))
            return result
        elif isinstance(profile_or_policies, dict):
            result = []
            for i in range(n):
                desc = profile_or_policies.get(i) or profile_or_policies.get(str(i), "")
                if isinstance(desc, Policy):
                    result.append(desc)
                elif isinstance(desc, str):
                    result.append(make_policy(desc, game, i))
                else:
                    result.append(PurePolicy(
                        game.stage_game.players[i].strategy_set[0]
                        if hasattr(game, "stage_game") else game.players[i].strategy_set[0]
                    ))
            return result
        else:
            # Fall back to all cooperate
            return [
                PurePolicy(
                    game.stage_game.players[i].strategy_set[0]
                    if hasattr(game, "stage_game") else game.players[i].strategy_set[0]
                )
                for i in range(n)
            ]

    # ------------------------------------------------------------------
    # Extensive form simulation
    # ------------------------------------------------------------------

    def _run_extensive(
        self,
        game: ExtensiveFormGame,
        profile: Dict[str, str],
        rng: np.random.Generator,
    ) -> Dict:
        """Traverse the tree following the strategy profile (with randomness at chance nodes)."""
        node = game.root
        path = []

        while not node.is_terminal():
            if node.is_chance():
                probs = node.chance_probs or {}
                actions = list(node.actions.keys())
                probs_list = [probs.get(a, 1.0 / len(actions)) for a in actions]
                total = sum(probs_list)
                probs_list = [p / total for p in probs_list]
                chosen = actions[int(rng.choice(len(actions), p=np.array(probs_list)))]
            else:
                chosen = profile.get(node.node_id)
                if chosen is None or chosen not in node.actions:
                    chosen = next(iter(node.actions))
            path.append((node.node_id, chosen))
            node = node.actions[chosen]

        return {
            "payoffs": list(node.payoffs) if node.payoffs else [],
            "path": path,
            "actions": [a for _, a in path],
        }

    # ------------------------------------------------------------------
    # Bayesian game simulation
    # ------------------------------------------------------------------

    def _run_bayesian(
        self,
        game: BayesianGame,
        strategies: Any,
        rng: np.random.Generator,
    ) -> Dict:
        """Sample types, apply type-contingent strategies, compute payoffs."""
        n = len(game.players)

        # Sample types
        types = []
        for i, player in enumerate(game.players):
            if player.type_space and player.beliefs:
                ts = player.type_space
                probs = [player.beliefs.get(t, 1.0 / len(ts)) for t in ts]
                total = sum(probs)
                probs = [p / total for p in probs]
                t_idx = int(rng.choice(len(ts), p=np.array(probs)))
                types.append(ts[t_idx])
            elif player.type_space:
                types.append(player.type_space[0])
            else:
                types.append("__default__")

        type_tuple = tuple(types)

        # Get actions from strategies
        actions = []
        for i in range(n):
            if isinstance(strategies, list) and i < len(strategies):
                strat = strategies[i]
                if isinstance(strat, dict):
                    mix = strat.get(types[i], np.array([1.0]))
                else:
                    mix = strat
            else:
                mix = np.ones(len(game.players[i].strategy_set))
            mix = np.array(mix)
            mix = mix / mix.sum()
            a_idx = int(rng.choice(len(game.players[i].strategy_set), p=mix))
            actions.append(game.players[i].strategy_set[a_idx])

        action_tuple = tuple(actions)
        type_payoffs = game.payoffs.get(type_tuple, {})
        payoffs = type_payoffs.get(action_tuple, [0.0] * n)

        return {
            "types": types,
            "actions": list(action_tuple),
            "payoffs": list(payoffs),
        }

    # ------------------------------------------------------------------
    # Deviation gain analysis
    # ------------------------------------------------------------------

    def _compute_deviation_gain(
        self,
        game: Any,
        profile_or_policies: Any,
        focal_player: int,
        rng: np.random.Generator,
    ) -> float:
        """Estimate max unilateral deviation gain for focal player (normal form only)."""
        if not isinstance(game, NormalFormGame):
            return 0.0
        if not (isinstance(profile_or_policies, list) and
                profile_or_policies and isinstance(profile_or_policies[0], np.ndarray)):
            return 0.0

        n = len(game.players)
        n_actions = len(game.players[focal_player].strategy_set)

        # Current expected payoff
        from gamesim.solvers.nash import _compute_expected_payoffs
        current = _compute_expected_payoffs(game, profile_or_policies)[focal_player]

        best_dev = 0.0
        for a in range(n_actions):
            dev_profile = list(profile_or_policies)
            dev_strat = np.zeros(n_actions)
            dev_strat[a] = 1.0
            dev_profile[focal_player] = dev_strat
            dev_payoff = _compute_expected_payoffs(game, dev_profile)[focal_player]
            gain = float(dev_payoff - current)
            best_dev = max(best_dev, gain)

        return best_dev
