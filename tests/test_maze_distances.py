import math
import unittest

from helpers import MAZE, FakeGrid

import mazeDistances
from mazeDistances import MazeDistances, getMazeDistances, mazeDistance


class MazeDistancesTest(unittest.TestCase):
    def setUp(self):
        mazeDistances.clearCache()
        self.walls = FakeGrid(MAZE)

    def test_basic_distances(self):
        md = MazeDistances(self.walls)
        self.assertEqual(md.distance((1, 1), (1, 1)), 0)
        self.assertEqual(md.distance((1, 1), (5, 1)), 4)
        # Phải vòng qua cột trái: (1,1) -> (1,5) -> (5,5) -> (5,4) -> (5,3) -> (3,3)
        self.assertEqual(md.distance((1, 1), (3, 3)), 4 + 4 + 2 + 2)

    def test_symmetric(self):
        md = MazeDistances(self.walls)
        for a in md.openCells():
            for b in md.openCells():
                self.assertEqual(md.distance(a, b), md.distance(b, a))

    def test_bfs_runs_once_per_source(self):
        md = MazeDistances(self.walls)
        md.distance((1, 1), (5, 5))
        md.distance((1, 1), (3, 3))
        md.distance((5, 5), (1, 1))   # dùng lại cache của (1,1) nhờ tính đối xứng
        self.assertEqual(md.bfsRuns, 1)

    def test_maze_distance_at_least_manhattan(self):
        md = MazeDistances(self.walls).precomputeAll()
        for a in md.openCells():
            for b in md.openCells():
                self.assertGreaterEqual(md.distance(a, b), abs(a[0] - b[0]) + abs(a[1] - b[1]))

    def test_unreachable_is_inf(self):
        walls = FakeGrid(['%%%%%', '%.%.%', '%%%%%'])
        self.assertEqual(MazeDistances(walls).distance((1, 1), (3, 1)), math.inf)

    def test_wall_raises(self):
        with self.assertRaises(ValueError):
            MazeDistances(self.walls).distance((0, 0), (1, 1))

    def test_registry_shared_by_layout(self):
        a = getMazeDistances(self.walls)
        b = getMazeDistances(FakeGrid(MAZE))
        self.assertIs(a, b)
        self.assertEqual(mazeDistance((1, 1), (5, 1), self.walls), 4)
        self.assertIsNot(a, getMazeDistances(FakeGrid(['%%%', '%.%', '%%%'])))


if __name__ == '__main__':
    unittest.main()
