"""Tests for backward induction (SPE) solver."""

import numpy as np
import pytest

from gamesim.core.games import EFGNode, ExtensiveFormGame
from gamesim.core.player import Player
from gamesim.solvers.backward import backward_induction, to_normal_form, NotSupportedError


def make_three_node_game():
    """Simple 2-player extensive form game.

    Root: Player 0 chooses L or R.
      L → Player 1 node: chooses l or r
           l → terminal (3, 2)
           r → terminal (1, 1)
      R → terminal (2, 3)

    SPE: Player 1 at L-node prefers l (2 > 1), so Player 0 compares:
         L → payoff 3 vs R → payoff 2. Player 0 chooses L.
    Expected payoffs: (3, 2)
    """
    term_ll = EFGNode("root.L.l", player=None, payoffs=[3, 2])
    term_lr = EFGNode("root.L.r", player=None, payoffs=[1, 1])
    p1_node = EFGNode("root.L", player=1, actions={"l": term_ll, "r": term_lr})
    term_R = EFGNode("root.R", player=None, payoffs=[2, 3])
    root = EFGNode("root", player=0, actions={"L": p1_node, "R": term_R})

    players = [
        Player(id=0, name="P0", strategy_set=["L", "R"]),
        Player(id=1, name="P1", strategy_set=["l", "r"]),
    ]
    return ExtensiveFormGame(players=players, root=root, has_perfect_information=True)


def make_chance_node_game():
    """Game with a chance node.

    Root: chance node with 50/50 split → A or B
      A → Player 0 node: L or R
          L → terminal (4, 0)
          R → terminal (2, 2)
      B → terminal (1, 1)

    Backward induction:
      At Player 0 node (after A): chooses L (4 > 2)
      Chance node: 0.5 * [4,0] + 0.5 * [1,1] = [2.5, 0.5]
    """
    term_AL = EFGNode("c.A.L", player=None, payoffs=[4, 0])
    term_AR = EFGNode("c.A.R", player=None, payoffs=[2, 2])
    p0_node = EFGNode("c.A", player=0, actions={"L": term_AL, "R": term_AR})
    term_B = EFGNode("c.B", player=None, payoffs=[1, 1])
    root = EFGNode(
        "root", player=-1,
        actions={"A": p0_node, "B": term_B},
        chance_probs={"A": 0.5, "B": 0.5},
    )
    players = [
        Player(id=0, name="P0", strategy_set=["L", "R"]),
    ]
    return ExtensiveFormGame(players=players, root=root, has_perfect_information=True)


class TestBackwardInduction:
    def test_three_node_spe_strategy(self):
        game = make_three_node_game()
        result = backward_induction(game)
        # P1 at root.L should choose l
        assert result.strategy_profile.get("root.L") == "l"
        # P0 at root should choose L
        assert result.strategy_profile.get("root") == "L"

    def test_three_node_expected_payoffs(self):
        game = make_three_node_game()
        result = backward_induction(game)
        np.testing.assert_allclose(result.expected_payoffs, [3.0, 2.0])

    def test_tree_values_populated(self):
        game = make_three_node_game()
        result = backward_induction(game)
        assert "root.L" in result.tree_values
        assert "root.R" in result.tree_values

    def test_chance_node_weighting(self):
        game = make_chance_node_game()
        result = backward_induction(game)
        # P0 should choose L (payoff 4 > 2)
        assert result.strategy_profile.get("c.A") == "L"
        # Root expected: 0.5*(4,0) + 0.5*(1,1) = (2.5, 0.5)
        np.testing.assert_allclose(result.expected_payoffs, [2.5, 0.5])

    def test_imperfect_info_raises(self):
        game = make_three_node_game()
        game.has_perfect_information = False
        with pytest.raises(NotSupportedError):
            backward_induction(game)


class TestToNormalForm:
    def test_conversion_shape(self):
        game = make_three_node_game()
        nfg = to_normal_form(game)
        # P0 has 2 info sets × 2 actions... actually P0 has 1 node (root), P1 has 1 node (root.L)
        # P0 strategies: {root: L}, {root: R} = 2
        # P1 strategies: {root.L: l}, {root.L: r} = 2
        assert nfg.payoffs.shape == (2, 2, 2)

    def test_conversion_payoffs_match_spe(self):
        game = make_three_node_game()
        nfg = to_normal_form(game)
        result = backward_induction(game)
        # SPE is L, l → payoffs (3, 2)
        # In normal form, P0 strategy 0 = {root: L}, P1 strategy 0 = {root.L: l}
        # This should give (3, 2)
        # Find which indices correspond to L and l
        p0_labels = nfg.players[0].strategy_set
        p1_labels = nfg.players[1].strategy_set
        l_idx = next(i for i, s in enumerate(p0_labels) if "L" in s)
        l1_idx = next(i for i, s in enumerate(p1_labels) if "l" in s)
        np.testing.assert_allclose(nfg.payoffs[l_idx, l1_idx], [3.0, 2.0])
