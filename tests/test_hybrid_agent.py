"""Pure-policy and real game-state regression tests; no GPU required."""
import unittest

from drl.framework import GameState
from drl.hybrid_agent import HybridAgent, normalize_scores, select_hybrid_action
from layout import Layout
from searchAgents import HeuristicAgent


class FakePolicy:
    def score_actions(self, state):
        # Deliberately prefers East, even when moving towards a ghost.
        return {a: 100.0 if a == "East" else 0.0 for a in state.getLegalActions(0)}


class HybridAgentTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize_scores({"A": -10., "B": 10.}), {"A": 0., "B": 1.})
        self.assertEqual(normalize_scores({"A": 5., "B": 5.}), {"A": 0., "B": 0.})

    def test_survival_filter(self):
        h = {"North": (5, 0.), "East": (0, 100.), "West": (5, 2.)}
        q = {"North": 9., "East": 999., "West": 0.}
        self.assertEqual(select_hybrid_action(h, q, 1.0), "North")
        self.assertEqual(select_hybrid_action(h, q, 0.0), "West")

    def test_alpha_and_safety(self):
        h = {"A": (5, 10.), "B": (4, 0.), "C": (5, 0.)}
        q = {"A": 0., "B": 100., "C": 10.}
        self.assertEqual(select_hybrid_action(h, q, 0.25), "A")
        self.assertEqual(select_hybrid_action(h, q, 0.75), "C")
        self.assertEqual(select_hybrid_action(h, q, 1., "immediate"), "B")
        self.assertEqual(select_hybrid_action({"A": (0, 1.), "B": (0, 1.)},
                                              {"A": 0., "B": 1.}, 1., "immediate"), "B")

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            select_hybrid_action({"A": (5, 1.)}, {"B": 1.})
        with self.assertRaises(ValueError):
            select_hybrid_action({"A": (5, 1.)}, {"A": float("nan")})
        with self.assertRaises(ValueError):
            select_hybrid_action({"A": (5, 1.)}, {"A": 1.}, 1.5)

    def make_state(self):
        state = GameState()
        state.initialize(Layout(["%%%%%%%%%", "%. P.G  %", "%%%%%%%%%"]))
        state.getGhostState(1).configuration.direction = "West"
        return state

    def test_real_heuristic_and_reset(self):
        state = self.make_state()
        old = HeuristicAgent()
        old.registerInitialState(state)
        expected = old.getAction(state)
        hybrid = HybridAgent(FakePolicy(), alpha=0.0)
        hybrid.registerInitialState(state)
        self.assertEqual(hybrid.getAction(state), expected)
        self.assertEqual(len(hybrid.heuristic.history), 1)
        hybrid.registerInitialState(state)
        self.assertEqual(len(hybrid.heuristic.history), 0)

    def test_real_incoming_ghost(self):
        state = self.make_state()
        hybrid = HybridAgent(FakePolicy(), alpha=1.0)
        hybrid.registerInitialState(state)
        action = hybrid.getAction(state)
        self.assertIn(action, state.getLegalActions(0))
        self.assertNotEqual(action, "East")


if __name__ == "__main__":
    unittest.main()
