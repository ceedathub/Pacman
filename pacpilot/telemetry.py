"""Đo đạc (telemetry) cho bài toán tìm kiếm và cho agent chơi game.

- `instrumentProblem(problem)`: bọc `problem.getSuccessors` để đếm số nút mở
  rộng và số lần mở rộng tại từng ô (dùng cho heatmap). Không cần sửa code
  search.py / searchAgents.py.
- `MoveTimer`: đo thời gian ra quyết định của từng nước đi.
- `appendJsonl(path, record)`: ghi một dòng kết quả JSON.
"""

import json
import math
import os
import time
from collections import Counter


def positionOf(state):
    """Lấy tọa độ (x, y) của Pac-Man từ một search state bất kỳ.

    Hỗ trợ các dạng state phổ biến:
      (x, y)                      — PositionSearchProblem
      ((x, y), ...)               — CornersProblem, FoodSearchProblem, ...
    Trả về None nếu không nhận ra.
    """
    if _isXY(state):
        return (int(state[0]), int(state[1]))
    if isinstance(state, tuple) and state and _isXY(state[0]):
        return (int(state[0][0]), int(state[0][1]))
    return None


def _isXY(value):
    return (isinstance(value, tuple) and len(value) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value))


class SearchStats:
    def __init__(self):
        self.expanded = 0
        self.expandedByCell = Counter()
        self.startTime = time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.startTime

    def asDict(self):
        return {'expanded': self.expanded,
                'distinct_cells': len(self.expandedByCell),
                'seconds': round(self.elapsed(), 4)}


def instrumentProblem(problem):
    """Gắn bộ đếm vào `problem` (sửa tại chỗ) và trả về đối tượng SearchStats."""
    stats = SearchStats()
    original = problem.getSuccessors

    def countingGetSuccessors(state):
        stats.expanded += 1
        pos = positionOf(state)
        if pos is not None:
            stats.expandedByCell[pos] += 1
        return original(state)

    problem.getSuccessors = countingGetSuccessors
    problem.pacpilotStats = stats
    return stats


class MoveTimer:
    """Ghi lại thời gian (ms) cho từng nước đi."""

    def __init__(self):
        self.samples = []

    def time(self, fn, *args, **kwargs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        self.samples.append((time.perf_counter() - t0) * 1000.0)
        return result

    def reset(self):
        self.samples = []

    def summary(self):
        s = sorted(self.samples)
        if not s:
            return {'moves': 0, 'avg_ms': 0.0, 'p95_ms': 0.0, 'max_ms': 0.0}
        p95 = s[min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)]
        return {'moves': len(s),
                'avg_ms': round(sum(s) / len(s), 3),
                'p95_ms': round(p95, 3),
                'max_ms': round(s[-1], 3)}


def appendJsonl(path, record):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def readJsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]
