"""Integration checks for the uploaded CS188 search project."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class HeuristicTests(unittest.TestCase):
    def run_agent(self, layout, agent, args=""):
        cmd = [sys.executable, "tools/run.py", "p1", "--", "-l", layout,
               "-p", agent, "-q", "-f"]
        if args:
            cmd += ["-a", args]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                              timeout=30, check=True)
        return proc.stdout

    def test_greedy(self):
        self.assertIn("Pacman emerges victorious!", self.run_agent(
            "bigMaze", "SearchAgent", "fn=greedy,heuristic=manhattanHeuristic"))

    def test_food_cost(self):
        for name in ("foodHeuristic", "extremePairHeuristic"):
            result = self.run_agent("trickySearch", "SearchAgent",
                                    "fn=astar,prob=FoodSearchProblem,heuristic=" + name)
            self.assertIn("total cost of 60 ", result)
            self.assertIn("Pacman emerges victorious!", result)

    def test_game_finishes(self):
        self.assertIn("Average Score:", self.run_agent("mediumClassic", "HeuristicAgent"))


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "p1_search"))
        import layout, pacman, search, searchAgents, mazeDistances
        cls.layout, cls.pacman, cls.search = layout, pacman, search
        cls.agents, cls.distances = searchAgents, mazeDistances

    def board(self, rows):
        state = self.pacman.GameState()
        state.initialize(self.layout.Layout(rows))
        return state

    def test_corner_cache(self):
        self.distances.clearCache()
        rows = (ROOT / 'p1_search/layouts/mediumCorners.lay').read_text().splitlines()
        problem = self.agents.CornersProblem(self.board(rows))
        path = self.search.astar(problem, self.agents.cornersHeuristic)
        self.assertEqual(problem.getCostOfActions(path), 106)
        self.assertLessEqual(len(problem.tours), 32)
        self.assertEqual(self.distances.getMazeDistances(problem.walls).bfsRuns, 4)
        self.assertLess(problem._expanded, 1200)

    def test_last_food_wins(self):
        state = self.board(['%%%%%%', '% P.G%', '%%%%%%'])
        agent = self.agents.HeuristicAgent()
        agent.registerInitialState(state)
        self.assertEqual(agent.getAction(state), 'East')

    def test_alley_depth(self):
        state = self.board(['%%%%%%%', '%%% %%%', '%P   .%', '%%% %%%', '%%%%%%%'])
        agent = self.agents.HeuristicAgent()
        agent.registerInitialState(state)
        self.assertEqual(agent.deadEnds[(1, 2)], ((3, 2), 2))
        self.assertNotIn((3, 2), agent.deadEnds)

    def test_ghost_direction_and_timer(self):
        state = self.board(['%%%%%%%%', '%P G  .%', '%%%%%%%%'])
        agent = self.agents.HeuristicAgent()
        agent.registerInitialState(state)
        ghost = state.getGhostState(1)
        ghost.configuration.direction = 'East'
        def threats():
            return agent._threats([ghost], state.getPacmanPosition())
        self.assertEqual(threats()[0], {(3, 1), (4, 1)})
        ghost.scaredTimer = 1
        self.assertEqual(threats()[0], {(4, 1)})
        ghost.scaredTimer = 20
        self.assertFalse(any(threats()))

    def test_avoid_incoming_ghost(self):
        state = self.board(['%%%%%%%%%', '%. P.G  %', '%%%%%%%%%'])
        agent = self.agents.HeuristicAgent()
        agent.registerInitialState(state)
        state.getGhostState(1).configuration.direction = 'West'
        self.assertNotEqual(agent.getAction(state), 'East')

    def test_capsule_before_collision(self):
        state = self.board(['%%%%%%%%', '%. PoG.%', '%%%%%%%%'])
        agent = self.agents.HeuristicAgent()
        agent.registerInitialState(state)
        self.assertEqual(agent.getAction(state), 'East')
