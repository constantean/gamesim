"""Click CLI for gamesim: solve / simulate / search / explain."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

import click
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

console = Console()


@click.group()
def main():
    """gamesim — Game Theory Simulation & Equilibrium Search Engine."""
    pass


# ---------------------------------------------------------------------------
# solve
# ---------------------------------------------------------------------------

@main.command()
@click.option("--game", "game_path", required=True, type=click.Path(exists=True),
              help="Path to game YAML/JSON file.")
@click.option("--concept", default="nash",
              type=click.Choice(["nash", "spe", "bayes_nash", "shapley"]),
              help="Equilibrium concept to solve for.")
@click.option("--output", default="table",
              type=click.Choice(["table", "json"]),
              help="Output format.")
@click.option("--focal", default=0, type=int, help="Focal player index.")
def solve(game_path: str, concept: str, output: str, focal: int):
    """Solve a game for equilibria."""
    from gamesim.io.loader import load_game
    from gamesim.core.games import (
        NormalFormGame, ExtensiveFormGame, RepeatedGame,
        CooperativeGame, BayesianGame,
    )

    try:
        game = load_game(game_path)
    except Exception as e:
        console.print(f"[red]Error loading game:[/red] {e}")
        sys.exit(1)

    if concept == "nash":
        result = _solve_nash(game)
        _display_nash(result, game, output, focal)
    elif concept == "spe":
        result = _solve_spe(game)
        _display_spe(result, output)
    elif concept == "bayes_nash":
        result = _solve_bayes(game)
        _display_bayes(result, output)
    elif concept == "shapley":
        result = _solve_shapley(game)
        _display_shapley(result, game, output)


def _solve_nash(game):
    from gamesim.core.games import NormalFormGame, RepeatedGame
    from gamesim.solvers.nash import find_nash

    if isinstance(game, RepeatedGame):
        return find_nash(game.stage_game)
    elif isinstance(game, NormalFormGame):
        return find_nash(game)
    else:
        console.print("[yellow]Nash solver only supports NormalFormGame/RepeatedGame. "
                      "Trying to convert...[/yellow]")
        sys.exit(1)


def _solve_spe(game):
    from gamesim.core.games import ExtensiveFormGame
    from gamesim.solvers.backward import backward_induction, NotSupportedError

    if not isinstance(game, ExtensiveFormGame):
        console.print("[red]SPE requires an ExtensiveFormGame.[/red]")
        sys.exit(1)
    try:
        return backward_induction(game)
    except NotSupportedError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)


def _solve_bayes(game):
    from gamesim.core.games import BayesianGame
    from gamesim.solvers.bayesian import bayesian_nash_ibr

    if not isinstance(game, BayesianGame):
        console.print("[red]BNE requires a BayesianGame.[/red]")
        sys.exit(1)
    return bayesian_nash_ibr(game)


def _solve_shapley(game):
    from gamesim.core.games import CooperativeGame
    from gamesim.solvers.shapley import coalition_analysis

    if not isinstance(game, CooperativeGame):
        console.print("[red]Shapley requires a CooperativeGame.[/red]")
        sys.exit(1)
    return coalition_analysis(game)


def _display_nash(result, game, output, focal):
    from gamesim.core.games import NormalFormGame, RepeatedGame

    g = game.stage_game if isinstance(game, RepeatedGame) else game

    if output == "json":
        out = {
            "concept": result.concept,
            "equilibria": [
                [e.tolist() for e in eq] for eq in result.equilibria
            ],
            "welfare": result.welfare,
            "notes": result.notes,
        }
        click.echo(json.dumps(out, indent=2))
        return

    console.print(Panel(f"[bold cyan]Nash Equilibrium[/bold cyan]\nConcept: {result.concept}"))
    if not result.equilibria:
        console.print("[yellow]No equilibria found.[/yellow]")
        return

    for i, (eq, welfare) in enumerate(zip(result.equilibria, result.welfare)):
        table = Table(title=f"Equilibrium {i + 1}", show_header=True)
        table.add_column("Player")
        for p in g.players:
            table.add_column(p.name)
        table.add_row("Strategy", *[
            _fmt_mixed(eq[j], g.players[j].strategy_set) for j in range(len(g.players))
        ])
        console.print(table)

        w_table = Table(title="Welfare", show_header=True)
        w_table.add_column("Metric")
        w_table.add_column("Value")
        for k, v in welfare.items():
            w_table.add_row(k, f"{v:.4f}")
        console.print(w_table)

    if result.notes:
        console.print(f"[dim]{result.notes}[/dim]")


def _display_spe(result, output):
    if output == "json":
        click.echo(json.dumps({
            "strategy_profile": result.strategy_profile,
            "expected_payoffs": result.expected_payoffs.tolist(),
        }, indent=2))
        return

    console.print(Panel("[bold cyan]Subgame Perfect Equilibrium[/bold cyan]"))
    table = Table(show_header=True)
    table.add_column("Node")
    table.add_column("Action")
    for node_id, action in result.strategy_profile.items():
        table.add_row(node_id, action)
    console.print(table)
    console.print(f"Expected payoffs: {result.expected_payoffs.tolist()}")


def _display_bayes(result, output):
    if output == "json":
        out = {
            "concept": result.concept,
            "strategies": [
                {t: s.tolist() for t, s in player_strats.items()}
                for player_strats in result.strategies
            ],
            "notes": result.notes,
        }
        click.echo(json.dumps(out, indent=2))
        return

    console.print(Panel("[bold cyan]Bayesian Nash Equilibrium[/bold cyan]"))
    for i, player_strats in enumerate(result.strategies):
        table = Table(title=f"Player {i}", show_header=True)
        table.add_column("Type")
        table.add_column("Strategy")
        for t, s in player_strats.items():
            table.add_row(t, str(np.round(s, 4).tolist()))
        console.print(table)


def _display_shapley(result, game, output):
    if output == "json":
        click.echo(json.dumps({
            "shapley_values": result.shapley.values,
            "grand_coalition_value": result.grand_coalition_value,
            "is_efficient": result.is_efficient,
            "dummy_players": result.dummy_players,
        }, indent=2))
        return

    console.print(Panel("[bold cyan]Shapley Value & Coalition Analysis[/bold cyan]"))
    table = Table(show_header=True)
    table.add_column("Player")
    table.add_column("Shapley Value")
    table.add_column("Singleton Value")
    for i, p in enumerate(game.players):
        table.add_row(
            p.name,
            f"{result.shapley.values[i]:.4f}",
            f"{result.singleton_values[i]:.4f}",
        )
    console.print(table)
    console.print(f"Grand coalition value: {result.grand_coalition_value:.4f}")
    console.print(f"Efficient: {result.is_efficient}")
    console.print(f"Dummy players: {[game.players[i].name for i in result.dummy_players]}")
    if result.notes:
        console.print(f"[yellow]{result.notes}[/yellow]")


# ---------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------

@main.command()
@click.option("--game", "game_path", required=True, type=click.Path(exists=True))
@click.option("--profile", "profile_str", required=True,
              help='JSON string or dict of policies. E.g. \'{"0": "tit_for_tat", "1": "tit_for_tat"}\'')
@click.option("--runs", default=1000, type=int)
@click.option("--focal", default=0, type=int)
@click.option("--ideal", default="", help='Python predicate string, e.g. "payoffs[0] >= 3"')
@click.option("--seed", default=42, type=int)
@click.option("--events", "events_path", default=None, type=click.Path(exists=True))
@click.option("--output", default="table", type=click.Choice(["table", "json"]))
def simulate(
    game_path, profile_str, runs, focal, ideal, seed, events_path, output
):
    """Run Monte Carlo simulations with a given strategy profile."""
    from gamesim.io.loader import load_game
    from gamesim.simulation.engine import SimulationEngine
    from gamesim.core.events import Event

    game = load_game(game_path)
    profile = json.loads(profile_str)
    # Convert string keys to int
    profile = {int(k): v for k, v in profile.items()}

    events = []
    if events_path:
        import yaml
        with open(events_path) as f:
            ev_data = yaml.safe_load(f)
        for ed in ev_data.get("events", []):
            events.append(Event(
                round=ed["round"],
                kind=ed["kind"],
                target_player=ed.get("target_player"),
                params=ed.get("params", {}),
            ))

    engine = SimulationEngine()
    result = engine.run(
        game=game,
        profile_or_policies=profile,
        n_runs=runs,
        focal_player=focal,
        ideal_predicate=ideal,
        seed=seed,
        events=events,
    )

    if output == "json":
        click.echo(json.dumps({
            "mean_utility": result.mean_utility,
            "prob_ideal": result.prob_ideal,
            "cooperation_rate": result.cooperation_rate,
            "deviation_gain": result.deviation_gain,
            "n_runs": result.n_runs,
        }, indent=2))
        return

    console.print(Panel("[bold cyan]Simulation Results[/bold cyan]"))
    table = Table(show_header=True)
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Focal Player", str(focal))
    table.add_row("Runs", str(runs))
    table.add_row("Mean Utility", f"{result.mean_utility:.4f}")
    if ideal:
        table.add_row("Prob (Ideal)", f"{result.prob_ideal:.4f}")
    table.add_row("Cooperation Rate", f"{result.cooperation_rate:.4f}")
    table.add_row("Max Deviation Gain", f"{result.deviation_gain:.4f}")
    console.print(table)


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

@main.command()
@click.option("--template", "template_path", required=True, type=click.Path(exists=True))
@click.option("--objective", default="focal_utility")
@click.option("--budget", default=500, type=int)
@click.option("--method", default="random",
              type=click.Choice(["random", "grid", "hill_climb"]))
@click.option("--output-csv", default=None, help="Save results to CSV.")
@click.option("--seed", default=42, type=int)
@click.option("--output", default="table", type=click.Choice(["table", "json"]))
def search(template_path, objective, budget, method, output_csv, seed, output):
    """Search payoff parameters to maximise an objective."""
    from gamesim.io.loader import load_search_config
    from gamesim.search.search import run_search

    config = load_search_config(template_path)
    config.objective = objective

    report = run_search(config, method=method, budget=budget,
                        output_csv=output_csv, seed=seed)

    if output == "json":
        click.echo(json.dumps({
            "best_config": {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                           for k, v in report.best_config.items()},
            "best_value": report.best_value,
            "notes": report.notes,
        }, indent=2))
        return

    console.print(Panel("[bold cyan]Search Results[/bold cyan]"))
    console.print(f"Method: {method}, Budget: {budget}")
    console.print(f"Best objective value: [green]{report.best_value:.4f}[/green]")
    if report.best_config:
        table = Table(title="Best Configuration", show_header=True)
        table.add_column("Parameter")
        table.add_column("Value")
        for k, v in report.best_config.items():
            table.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
        console.print(table)

    if output_csv:
        console.print(f"Results saved to [blue]{output_csv}[/blue]")
    if report.notes:
        console.print(f"[dim]{report.notes}[/dim]")


# ---------------------------------------------------------------------------
# explain
# ---------------------------------------------------------------------------

@main.command()
@click.option("--game", "game_path", required=True, type=click.Path(exists=True))
@click.option("--equilibrium", default=0, type=int,
              help="Index of equilibrium to explain (for games with multiple NE).")
@click.option("--output", default="table", type=click.Choice(["table", "json"]))
def explain(game_path, equilibrium, output):
    """Explain a game and its equilibrium in natural language."""
    from gamesim.io.loader import load_game
    from gamesim.core.games import (
        NormalFormGame, RepeatedGame, ExtensiveFormGame,
        CooperativeGame, BayesianGame,
    )

    try:
        game = load_game(game_path)
    except Exception as e:
        console.print(f"[red]Error loading game:[/red] {e}")
        sys.exit(1)

    explanation = _build_explanation(game, equilibrium)

    if output == "json":
        click.echo(json.dumps(explanation, indent=2))
        return

    console.print(Panel(f"[bold cyan]Game Explanation: {game.name or game_path}[/bold cyan]"))

    for section, content in explanation.items():
        if isinstance(content, dict):
            table = Table(title=section.replace("_", " ").title(), show_header=True)
            table.add_column("Key")
            table.add_column("Value")
            for k, v in content.items():
                table.add_row(str(k), str(v))
            console.print(table)
        elif isinstance(content, list):
            console.print(f"\n[bold]{section.replace('_', ' ').title()}[/bold]")
            for item in content:
                console.print(f"  • {item}")
        else:
            console.print(f"\n[bold]{section.replace('_', ' ').title()}:[/bold] {content}")


def _build_explanation(game, eq_idx: int) -> Dict[str, Any]:
    from gamesim.core.games import (
        NormalFormGame, RepeatedGame, ExtensiveFormGame,
        CooperativeGame, BayesianGame,
    )
    from gamesim.solvers.nash import find_nash

    explanation: Dict[str, Any] = {}

    # Game type summary
    if isinstance(game, NormalFormGame):
        explanation["game_type"] = "Normal Form Game (simultaneous, strategic)"
        explanation["properties"] = {
            "zero_sum": game.is_zero_sum,
            "symmetric": game.is_symmetric,
            "n_players": len(game.players),
            "strategy_sets": {p.name: p.strategy_set for p in game.players},
        }
        g = game
    elif isinstance(game, RepeatedGame):
        explanation["game_type"] = f"Repeated Game (horizon={game.horizon}, δ={game.discount_factor})"
        explanation["properties"] = {
            "horizon": game.horizon,
            "discount_factor": game.discount_factor,
        }
        g = game.stage_game
    elif isinstance(game, ExtensiveFormGame):
        explanation["game_type"] = "Extensive Form Game (sequential)"
        explanation["properties"] = {
            "perfect_information": game.has_perfect_information,
        }
        return explanation
    elif isinstance(game, CooperativeGame):
        explanation["game_type"] = "Cooperative (Characteristic Function) Game"
        explanation["properties"] = {
            "n_players": len(game.players),
        }
        return explanation
    elif isinstance(game, BayesianGame):
        explanation["game_type"] = "Bayesian Game (incomplete information)"
        return explanation
    else:
        return {"game_type": str(type(game))}

    # Dominant strategy analysis
    dominant = _find_dominant_strategies(g)
    if dominant:
        explanation["dominant_strategies"] = dominant
    else:
        explanation["dominant_strategies"] = ["No dominant strategies found."]

    # Equilibrium
    try:
        result = find_nash(g)
        if result.equilibria and eq_idx < len(result.equilibria):
            eq = result.equilibria[eq_idx]
            welfare = result.welfare[eq_idx] if eq_idx < len(result.welfare) else {}
            explanation["equilibrium"] = {
                "index": eq_idx,
                "profile": {
                    p.name: _fmt_mixed(eq[i], p.strategy_set)
                    for i, p in enumerate(g.players)
                },
                "welfare": {k: round(v, 4) for k, v in welfare.items()},
            }
            explanation["why_text"] = _explain_why(g, eq, result.concept)
            explanation["stability"] = _stability_summary(g, eq)
        else:
            explanation["equilibrium"] = "No equilibria found."
    except Exception as e:
        explanation["equilibrium"] = f"Could not solve: {e}"

    return explanation


def _find_dominant_strategies(game: NormalFormGame) -> List[str]:
    from gamesim.solvers.nash import find_pure_nash
    dominant = []
    for i, player in enumerate(game.players):
        for ai, action in enumerate(player.strategy_set):
            # Check if action strictly dominates all others
            dominated_count = 0
            for aj in range(len(player.strategy_set)):
                if aj == ai:
                    continue
                # Check if action ai strictly dominates aj
                dominates = True
                import itertools
                others = [range(len(p.strategy_set)) for j, p in enumerate(game.players) if j != i]
                for combo in itertools.product(*others):
                    profile_ai = list(combo[:i]) + [ai] + list(combo[i:])
                    profile_aj = list(combo[:i]) + [aj] + list(combo[i:])
                    if game.payoffs[tuple(profile_ai)][i] <= game.payoffs[tuple(profile_aj)][i]:
                        dominates = False
                        break
                if dominates:
                    dominated_count += 1
            if dominated_count == len(player.strategy_set) - 1:
                dominant.append(f"{player.name}: {action} is a dominant strategy")
    return dominant


def _explain_why(game: NormalFormGame, eq, concept: str) -> List[str]:
    reasons = []
    if concept in ("pure",):
        reasons.append("This is a pure strategy Nash equilibrium: "
                       "no player can gain by unilaterally deviating.")
    elif concept == "mixed_zero_sum":
        reasons.append("Mixed NE solved via LP. Each player is indifferent "
                       "between all actions in their support.")
        reasons.append("In zero-sum games, the mixed NE is unique and saddle-point optimal.")
    elif concept == "mixed_general":
        for i, player in enumerate(game.players):
            support = [j for j, p in enumerate(eq[i]) if p > 1e-6]
            if len(support) > 1:
                reasons.append(
                    f"{player.name} mixes over [{', '.join(player.strategy_set[j] for j in support)}] "
                    "because they are indifferent between those actions given the opponent's strategy."
                )
    return reasons


def _stability_summary(game: NormalFormGame, eq) -> Dict[str, Any]:
    from gamesim.solvers.nash import _compute_expected_payoffs
    expected = _compute_expected_payoffs(game, eq)
    return {
        "expected_payoffs": {
            p.name: round(float(expected[i]), 4)
            for i, p in enumerate(game.players)
        },
        "is_nash": True,  # by construction
        "pareto_dominated": _check_pareto_dominated(game, eq),
    }


def _check_pareto_dominated(game: NormalFormGame, eq) -> bool:
    """Check if equilibrium payoffs are Pareto dominated by some other outcome."""
    import itertools
    from gamesim.solvers.nash import _compute_expected_payoffs
    eq_payoffs = _compute_expected_payoffs(game, eq)
    n = len(game.players)
    for profile in itertools.product(*[range(len(p.strategy_set)) for p in game.players]):
        other = game.payoffs[profile]
        if all(other[i] >= eq_payoffs[i] for i in range(n)) and \
           any(other[i] > eq_payoffs[i] for i in range(n)):
            return True
    return False


def _fmt_mixed(probs: np.ndarray, strategies: List[str]) -> str:
    parts = []
    for s, p in zip(strategies, probs):
        if p > 1e-6:
            parts.append(f"{s}:{p:.3f}")
    return ", ".join(parts) if parts else "none"
