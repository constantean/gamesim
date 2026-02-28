# gamesim — Game Theory Simulation & Equilibrium Search Engine

A self-contained Python 3 package for defining games across five dimensions,
computing equilibria, simulating outcomes, and searching payoff parameters that
maximise a focal player's chance of reaching an ideal outcome.

---

## 1. Installation & Quickstart

```bash
pip install -e ".[dev]"

# Solve matching pennies for its unique mixed NE
gamesim solve --game examples/matching_pennies.yaml --concept nash

# Simulate repeated PD with tit-for-tat
gamesim simulate --game examples/prisoners_dilemma_repeated.yaml \
  --profile '{"0": "tit_for_tat", "1": "tit_for_tat"}' --runs 1000 \
  --focal 0 --ideal "payoffs[0] >= 3"

# Shapley value on a coalition game
gamesim solve --game examples/coalition_shapley.yaml --concept shapley

# Search for PD payoff parameters that maximise focal utility
gamesim search --template examples/search_template_pd.yaml \
  --objective focal_utility --budget 500 --method hill_climb

# Explain a game
gamesim explain --game examples/matching_pennies.yaml
```

---

## 2. Game Dimensions → Solver Choices

| Dimension              | Options                          | Recommended Solver          |
|------------------------|----------------------------------|-----------------------------|
| Zero-sum?              | Yes / No                         | Mixed LP / Support enum     |
| Symmetric?             | Yes / No                         | Nash (any)                  |
| Simultaneous/Sequential| Simultaneous / Sequential        | Nash / Backward induction   |
| Cooperative?           | Non-coop / Cooperative           | Nash / Shapley value        |
| Information            | Perfect / Imperfect              | SPE / IBR (Bayesian Nash)   |

---

## 3. Defining Each Game Type

### Normal Form (Simultaneous)

```yaml
type: normal_form
name: "Matching Pennies"
zero_sum: true
players:
  - {id: 0, name: "Row", strategies: [H, T]}
  - {id: 1, name: "Col", strategies: [H, T]}
payoff_matrix:
  data:
    - [[1,-1], [-1, 1]]   # Row plays H
    - [[-1, 1], [1, -1]]  # Row plays T
```

`data[i][j]` = `[u_player0, u_player1]` when player 0 plays action `i` and
player 1 plays action `j`.

### Extensive Form (Sequential)

```yaml
type: extensive_form
name: "Entry Game"
perfect_information: true
players:
  - {id: 0, name: "Entrant", strategies: [Enter, Stay]}
  - {id: 1, name: "Incumbent", strategies: [Fight, Accommodate]}
tree:
  player: 0
  actions:
    Enter:
      player: 1
      actions:
        Fight:        {terminal: true, payoffs: [-1, -1]}
        Accommodate:  {terminal: true, payoffs: [1, 1]}
    Stay:             {terminal: true, payoffs: [0, 3]}
```

Chance nodes: set `player: chance` and provide `chance_probs`.

### Repeated Game

```yaml
type: repeated
horizon: 50
discount_factor: 0.9
stage_game:
  type: normal_form
  ...
```

Use `horizon: inf` for infinite-horizon games (simulation truncates at 1000 rounds).

### Cooperative Game

```yaml
type: cooperative
players:
  - {id: 0, name: "Alice"}
  - {id: 1, name: "Bob"}
  - {id: 2, name: "Carol"}
coalition_values:
  "{}": 0
  "{0}": 0
  "{0,1}": 1
  "{0,1,2}": 1
```

### Bayesian Game

```yaml
type: bayesian
players:
  - id: 0
    type_space: [low, high]
    beliefs: {low: 0.5, high: 0.5}
    strategies: [bid_low, bid_high]
payoffs_by_type_profile:
  "low,low":
    "bid_low,bid_low": [5, 5]
    ...
```

---

## 4. Solver Reference

### Nash Equilibrium (`--concept nash`)

- **Pure NE enumeration**: O(∏|Sᵢ|·n). Works for any n-player game.
- **Mixed NE via LP** (2-player zero-sum): uses `scipy.optimize.linprog` (HiGHS).
- **Mixed NE via support enumeration** (2-player general): iterates support pairs.

```python
from gamesim.solvers.nash import find_nash
result = find_nash(game)       # NashResult
result.equilibria              # list of mixed-strategy profiles
result.welfare                 # welfare metrics per equilibrium
```

### Subgame Perfect Equilibrium (`--concept spe`)

Backward induction on extensive-form games (perfect information only).

```python
from gamesim.solvers.backward import backward_induction
result = backward_induction(efg)   # SPEResult
result.strategy_profile            # {node_id: action}
result.expected_payoffs            # np.ndarray
```

### Bayesian Nash Equilibrium (`--concept bayes_nash`)

IBR (Iterated Best Response) for Bayesian games.

```python
from gamesim.solvers.bayesian import bayesian_nash_ibr
result = bayesian_nash_ibr(game, n_iter=500)
result.strategies              # [Dict[type, np.ndarray]] per player
```

### Shapley Value (`--concept shapley`)

```python
from gamesim.solvers.shapley import shapley_value, coalition_analysis
sv = shapley_value(n=3, v=game.v)
report = coalition_analysis(game)
```

---

## 5. Simulation Reference

```python
from gamesim.simulation.engine import SimulationEngine
engine = SimulationEngine()
result = engine.run(
    game=game,
    profile_or_policies={0: "tit_for_tat", 1: "tit_for_tat"},
    n_runs=1000,
    focal_player=0,
    ideal_predicate="payoffs[0] >= 3",
    seed=42,
)
```

**Policies** (for repeated games):

| Policy         | Descriptor string      |
|----------------|------------------------|
| `PurePolicy`   | `"always_X"` (action)  |
| `MixedPolicy`  | `"mixed:0.5,0.5"`      |
| `TitForTat`    | `"tit_for_tat"`        |
| `GrimTrigger`  | `"grim_trigger"`       |
| `AlternatingPolicy` | `"alternating"`   |

**SimResult fields**:

| Field             | Description                                      |
|-------------------|--------------------------------------------------|
| `mean_utility`    | Mean payoff to focal player across runs          |
| `prob_ideal`      | Fraction of runs satisfying `ideal_predicate`    |
| `cooperation_rate`| Fraction of rounds with mutual cooperation      |
| `deviation_gain`  | Max unilateral deviation improvement (NF only)  |

---

## 6. Incentive Design — Using Search

The search module lets you find payoff parameters that maximise a design objective:

```bash
gamesim search --template examples/search_template_pd.yaml \
  --objective focal_utility --budget 500 --method hill_climb \
  --output-csv results.csv
```

Template structure:

```yaml
game_type: normal_form
focal_player: 0
concept: nash
objective: focal_utility   # or "prob_ideal" or a custom Python expr
sim_runs: 200
ideal_predicate: "payoffs[0] >= R"

players: ...

payoff_template: |
  [[[R, R], [S, T]], [[T, S], [P, P]]]

parameters:
  T: {type: float, range: [3.0, 8.0], step: 0.5}
  R: {type: float, range: [2.0, 5.0], step: 0.5}
  P: {type: float, range: [0.5, 2.5], step: 0.5}
  S: {type: float, range: [-1.0, 1.0], step: 0.5}

constraints:
  - "T > R"
  - "R > P"
```

**Evaluation pipeline** per candidate:
1. Validate constraints → skip if violated.
2. Build game from `payoff_template` + params.
3. Solve with chosen equilibrium concept.
4. Simulate with equilibrium strategies.
5. Compute objective → store in results DataFrame.

---

## 7. Limitations

- **Scalability**: Pure NE enumeration and support enum are exponential in the
  number of strategies/players. Practical limit: ~6 players / ~10 strategies each.
- **Equilibrium multiplicity**: The solver returns all equilibria it finds, but
  coordination on a specific one requires additional refinements (focal point theory).
- **IBR convergence**: Iterated Best Response may cycle in games with no pure NE.
  Not guaranteed to converge to a mixed NE in general.
- **NE ↔ SPE gaps**: A Nash equilibrium of the normal form may not be an SPE of the
  extensive form. Always use `backward_induction` for sequential games.
- **Shapley at n > 10**: Exact computation requires n! permutations (3.6M for n=10).
  Monte Carlo is used automatically with a warning.
- **Imperfect-information EFG**: Backward induction is not valid. The solver raises
  `NotSupportedError` and suggests converting to normal form.
- **Infinite horizon**: Simulation truncates infinite horizon at 1000 rounds. For
  theoretical analysis of infinite-horizon folk theorems, use analytical methods.

---

## 8. Contributing / Extending

To add a new solver:
1. Create `gamesim/solvers/my_solver.py` with a result dataclass and solver function.
2. Export from `gamesim/solvers/__init__.py`.
3. Add a `--concept` choice in `gamesim/cli.py`.

To add a new policy:
1. Subclass `Policy` in `gamesim/simulation/policies.py`.
2. Add a descriptor string to `make_policy()`.

Run tests:
```bash
pytest tests/ -v --tb=short
pytest tests/ --cov=gamesim --cov-report=term-missing
```
