"""Lưới giả lập (không cần framework CS188) để kiểm thử các công cụ."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for p in (os.path.join(ROOT, 'pacpilot'), os.path.join(ROOT, 'tools')):
    if p not in sys.path:
        sys.path.insert(0, p)


class FakeGrid:
    """Giống Grid của framework: grid[x][y], y = 0 ở hàng DƯỚI cùng. '%' là tường."""

    def __init__(self, rows):
        self.height = len(rows)
        self.width = len(rows[0])
        self.data = [[rows[self.height - 1 - y][x] == '%' for y in range(self.height)]
                     for x in range(self.width)]

    def __getitem__(self, x):
        return self.data[x]


MAZE = [
    '%%%%%%%',
    '%.....%',
    '%.%%%.%',
    '%.%...%',
    '%.%%%%%',
    '%.....%',
    '%%%%%%%',
]


class GridPositionProblem:
    """Bài toán tìm đường tới `goal` trên FakeGrid (giống PositionSearchProblem)."""

    def __init__(self, walls, start, goal):
        self.walls, self.start, self.goal = walls, start, goal

    def getStartState(self):
        return self.start

    def isGoalState(self, s):
        return s == self.goal

    def getSuccessors(self, s):
        out = []
        for (dx, dy), a in (((0, 1), 'North'), ((0, -1), 'South'), ((1, 0), 'East'), ((-1, 0), 'West')):
            nx, ny = s[0] + dx, s[1] + dy
            if not self.walls[nx][ny]:
                out.append(((nx, ny), a, 1))
        return out
