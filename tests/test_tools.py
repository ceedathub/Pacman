import os
import sys
import tempfile
import types
import unittest

from helpers import MAZE, FakeGrid, GridPositionProblem

import telemetry
from telemetry import MoveTimer, instrumentProblem, positionOf
import benchmark
import heuristic_check
import heatmap


class TelemetryTest(unittest.TestCase):
    def test_position_of(self):
        self.assertEqual(positionOf((3, 4)), (3, 4))
        self.assertEqual(positionOf(((3, 4), (True, False))), (3, 4))
        self.assertEqual(positionOf(((3, 4), 'foodGrid')), (3, 4))
        self.assertIsNone(positionOf('abc'))
        self.assertIsNone(positionOf((True, False)))

    def test_instrument_counts(self):
        p = GridPositionProblem(FakeGrid(MAZE), (1, 1), (5, 1))
        stats = instrumentProblem(p)
        p.getSuccessors((1, 1))
        p.getSuccessors((1, 1))
        p.getSuccessors((2, 1))
        self.assertEqual(stats.expanded, 3)
        self.assertEqual(stats.expandedByCell[(1, 1)], 2)

    def test_move_timer(self):
        t = MoveTimer()
        self.assertEqual(t.summary()['moves'], 0)
        for _ in range(5):
            t.time(lambda x: x, 1)
        s = t.summary()
        self.assertEqual(s['moves'], 5)
        self.assertLessEqual(s['avg_ms'], s['max_ms'])

    def test_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'sub', 'log.jsonl')
            telemetry.appendJsonl(path, {'a': 1})
            telemetry.appendJsonl(path, {'a': 2})
            self.assertEqual([r['a'] for r in telemetry.readJsonl(path)], [1, 2])


class TelemetryAgentTest(unittest.TestCase):
    def test_wraps_inner_agent_and_logs(self):
        fakeGame = types.ModuleType('game')

        class Agent:
            def __init__(self, index=0):
                self.index = index
        fakeGame.Agent = Agent
        sys.modules['game'] = fakeGame
        try:
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, 'dummyTestAgents.py'), 'w') as f:
                    f.write('class EchoAgent:\n'
                            '    def __init__(self, move="North"):\n'
                            '        self.move = move\n'
                            '    def getAction(self, state):\n'
                            '        return self.move\n')
                sys.path.insert(0, d)
                os.environ['PACPILOT_TELEMETRY'] = os.path.join(d, 'log.jsonl')
                import pacpilotAgents
                agent = pacpilotAgents.TelemetryAgent(inner='EchoAgent', move='West')
                state = types.SimpleNamespace(isWin=lambda: True, getScore=lambda: 512.0)
                agent.registerInitialState(state)
                self.assertEqual(agent.getAction(state), 'West')
                self.assertEqual(agent.getAction(state), 'West')
                agent.final(state)
                rec = telemetry.readJsonl(os.environ['PACPILOT_TELEMETRY'])
                self.assertEqual(len(rec), 1)
                self.assertEqual(rec[0]['moves'], 2)
                self.assertTrue(rec[0]['win'])
                self.assertEqual(rec[0]['score'], 512.0)
                sys.path.remove(d)
        finally:
            del sys.modules['game']
            os.environ.pop('PACPILOT_TELEMETRY', None)
            sys.modules.pop('dummyTestAgents', None)


class BenchmarkParseTest(unittest.TestCase):
    def test_parse_search_output(self):
        text = ('[SearchAgent] using function astar\n'
                'Path found with total cost of 210 in 0.3 seconds\n'
                'Search nodes expanded: 549\n'
                'Pacman emerges victorious! Score: 300\n'
                'Average Score: 300.0\n'
                'Win Rate:      1/1 (1.00)\n')
        out = benchmark.parseOutput(text)
        self.assertEqual(out['path_cost'], 210)
        self.assertEqual(out['expanded'], 549)
        self.assertEqual(out['search_seconds'], 0.3)
        self.assertEqual(out['wins'], 1)

    def test_parse_closest_dot_and_games(self):
        out = benchmark.parseOutput('Path found with cost 350.\nAverage Score: -12.5\n'
                                    'Win Rate:      83/100 (0.83)\n')
        self.assertEqual(out['path_cost'], 350)
        self.assertEqual(out['avg_score'], -12.5)
        self.assertEqual((out['wins'], out['games'], out['win_rate']), (83, 100, 0.83))

    def test_build_commands(self):
        cmd = benchmark.buildCommand({'kind': 'game', 'layout': 'mediumClassic',
                                      'agent': 'ExpectimaxAgent', 'args': 'depth=2', 'n': 5})
        self.assertIn('TelemetryAgent', cmd)
        self.assertIn('inner=ExpectimaxAgent,depth=2', cmd)
        self.assertIn('-f', cmd)
        cmd = benchmark.buildCommand({'kind': 'search', 'layout': 'tinyMaze', 'agent': 'SearchAgent', 'args': ''})
        self.assertNotIn('-a', cmd)

    def test_config_is_valid(self):
        runs = benchmark.loadRuns()
        self.assertTrue(runs)
        self.assertEqual(len({r['name'] for r in runs}), len(runs))
        for r in runs:
            self.assertIn(r['kind'], ('search', 'game'))
            self.assertIn(r['project'], ('p1', 'p2'))

    def test_summarize_telemetry(self):
        s = benchmark.summarizeTelemetry([
            {'moves': 10, 'avg_ms': 2.0, 'p95_ms': 3.0, 'max_ms': 4.0},
            {'moves': 30, 'avg_ms': 6.0, 'p95_ms': 9.0, 'max_ms': 20.0}])
        self.assertEqual(s, {'avg_move_ms': 5.0, 'p95_move_ms': 9.0, 'max_move_ms': 20.0})


class HeuristicCheckTest(unittest.TestCase):
    def setUp(self):
        self.problem = GridPositionProblem(FakeGrid(MAZE), (1, 1), (3, 3))

    def test_manhattan_passes(self):
        manhattan = lambda s, p: abs(s[0] - p.goal[0]) + abs(s[1] - p.goal[1])
        report = heuristic_check.checkHeuristic(self.problem, manhattan, samples=50)
        self.assertTrue(report['ok'])
        self.assertGreater(report['edges_checked'], 0)

    def test_overestimate_is_caught(self):
        inflated = lambda s, p: 3 * (abs(s[0] - p.goal[0]) + abs(s[1] - p.goal[1]))
        report = heuristic_check.checkHeuristic(self.problem, inflated, samples=50)
        self.assertFalse(report['ok'])
        self.assertTrue(report['inadmissible'])
        self.assertTrue(report['inconsistent'])

    def test_goal_nonzero_is_caught(self):
        report = heuristic_check.checkHeuristic(self.problem, lambda s, p: 1, samples=5)
        self.assertTrue(report['goal_nonzero'])

    def test_true_cost(self):
        self.assertEqual(heuristic_check.trueCost(self.problem, (1, 1), 10000), 12)


class HeatmapAsciiTest(unittest.TestCase):
    def test_render(self):
        walls = FakeGrid(MAZE)
        art = heatmap.renderAscii(walls, {(1, 1): 1, (2, 1): 5}, path=[(5, 1)])
        lines = art.splitlines()
        self.assertEqual(len(lines), walls.height)
        self.assertEqual(lines[0], '█' * walls.width)
        self.assertEqual(lines[-2][5], 'o')        # hàng y=1 nằm sát dưới cùng
        self.assertEqual(lines[-2][2], '@')        # ô được mở rộng nhiều nhất


if __name__ == '__main__':
    unittest.main()


class RunArgsTest(unittest.TestCase):
    def test_flags_before_double_dash_are_parsed(self):
        import subprocess as sp
        import run
        calls = []
        orig = sp.call
        sp.call = lambda cmd, **kw: calls.append(cmd) or 0
        try:
            run.subprocess.call = sp.call
            run.requireFramework = lambda project: '.'
            run.main(['p1', '--autograder', '--', '-q', 'q1'])
            run.main(['p2', '--', '-l', 'smallClassic', '--autograder-like'])
        finally:
            sp.call = orig
            run.subprocess.call = orig
        self.assertEqual(calls[0][1:], ['autograder.py', '-q', 'q1'])
        self.assertEqual(calls[1][1:], ['pacman.py', '-l', 'smallClassic', '--autograder-like'])
