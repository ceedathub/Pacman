"""Khoảng cách mê cung (maze distance) có bộ nhớ đệm, dùng chung cho cả nhóm.

Hàm `mazeDistance` gốc của CS188 chạy lại một lần BFS cho MỖI lần gọi, nên
heuristic nào gọi nó trong vòng lặp sẽ rất chậm. Module này chạy BFS từ mỗi ô
nguồn đúng một lần, lưu toàn bộ khoảng cách từ ô đó, và dùng lại cho mọi lần
gọi sau (kể cả giữa các bài toán khác nhau trên cùng một bản đồ).

Cách dùng trong searchAgents.py / multiAgents.py:

    from mazeDistances import getMazeDistances

    def foodHeuristic(state, problem):
        md = getMazeDistances(problem.walls)
        d = md.distance(position, food)          # int, hoặc math.inf nếu không tới được

`walls` là đối tượng Grid của framework (gameState.getWalls() / problem.walls).
Chỉ cần nó có `.width`, `.height` và truy cập được `walls[x][y]`.
"""

from collections import deque
import math

_MOVES = ((0, 1), (0, -1), (1, 0), (-1, 0))


def _wallsKey(walls):
    """Khóa bất biến mô tả bản đồ tường, dùng để tra registry."""
    return (walls.width, walls.height,
            tuple(tuple(bool(walls[x][y]) for y in range(walls.height))
                  for x in range(walls.width)))


class MazeDistances:
    """Khoảng cách ngắn nhất (số bước) giữa hai ô trống bất kỳ trên mê cung."""

    def __init__(self, walls):
        self.width = walls.width
        self.height = walls.height
        self._open = frozenset(
            (x, y) for x in range(self.width) for y in range(self.height)
            if not walls[x][y])
        self._fromSource = {}     # nguồn -> {ô: khoảng cách}
        self.bfsRuns = 0          # số lần đã chạy BFS (để đo hiệu quả cache)

    def isOpen(self, pos):
        return (int(pos[0]), int(pos[1])) in self._open

    def openCells(self):
        return sorted(self._open)

    def distancesFrom(self, source):
        """Dict {ô: khoảng cách} từ `source` tới mọi ô tới được (chạy BFS tối đa 1 lần)."""
        source = (int(source[0]), int(source[1]))
        cached = self._fromSource.get(source)
        if cached is not None:
            return cached
        if source not in self._open:
            raise ValueError('Ô %s là tường hoặc nằm ngoài bản đồ' % (source,))
        dist = {source: 0}
        queue = deque([source])
        while queue:
            x, y = queue.popleft()
            nd = dist[(x, y)] + 1
            for dx, dy in _MOVES:
                nxt = (x + dx, y + dy)
                if nxt in self._open and nxt not in dist:
                    dist[nxt] = nd
                    queue.append(nxt)
        self._fromSource[source] = dist
        self.bfsRuns += 1
        return dist

    def distance(self, a, b):
        """Khoảng cách mê cung giữa a và b; math.inf nếu không có đường đi."""
        a = (int(a[0]), int(a[1]))
        b = (int(b[0]), int(b[1]))
        if a == b:
            if a not in self._open:
                raise ValueError('Ô %s là tường hoặc nằm ngoài bản đồ' % (a,))
            return 0
        # Khoảng cách đối xứng: ưu tiên nguồn đã có sẵn trong cache.
        if b in self._fromSource and a not in self._fromSource:
            a, b = b, a
        return self.distancesFrom(a).get(b, math.inf)

    def precomputeAll(self):
        """Tính trước toàn bộ cặp ô (O(V^2) bộ nhớ) — hợp với bản đồ vừa và nhỏ."""
        for cell in self._open:
            self.distancesFrom(cell)
        return self


_REGISTRY = {}


def getMazeDistances(walls):
    """Trả về MazeDistances dùng chung cho bản đồ `walls` (tạo mới nếu chưa có)."""
    key = _wallsKey(walls)
    md = _REGISTRY.get(key)
    if md is None:
        md = MazeDistances(walls)
        _REGISTRY[key] = md
    return md


def mazeDistance(a, b, walls):
    """Hàm tiện lợi: khoảng cách mê cung giữa a và b trên bản đồ `walls`."""
    return getMazeDistances(walls).distance(a, b)


def clearCache():
    _REGISTRY.clear()
