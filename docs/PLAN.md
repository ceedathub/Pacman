# Kế hoạch dự án PacPilot

## 1. Phân công

| Người | Phụ trách | File chính | Tiêu chí hoàn thành |
|---|---|---|---|
| **Setup / PM** | Hạ tầng, tích hợp, đo đạc, benchmark, báo cáo số liệu | `pacpilot/`, `tools/`, `docs/` | Benchmark chạy được toàn bộ, có CSV + biểu đồ |
| **A** | Thuật toán tìm kiếm tổng quát: DFS, BFS, UCS, Greedy, A* | `p1_search/search.py` | Autograder q1–q4 đạt; A* trên bigMaze cho cost = UCS |
| **B** | Corners Problem + `cornersHeuristic` | `p1_search/searchAgents.py` | q5–q6 đạt; mediumCorners < 1.200 nút; `heuristic_check` sạch |
| **C** | Food Search: heuristic x + y và MST, ClosestDot | `p1_search/searchAgents.py` | q7–q8 đạt; trickySearch < 700 nút (mục tiêu ~376); `heuristic_check` sạch |
| **D** | Minimax, Alpha-Beta, Expectimax, `betterEvaluationFunction` | `p2_multiagent/multiAgents.py` | Autograder P2 đạt; mediumClassic thắng ≥ 85%, < 100 ms/nước |

B và C cùng sửa `searchAgents.py` → mỗi người chỉ sửa phần của mình (B: `CornersProblem`,
`cornersHeuristic`; C: `foodHeuristic`, `findPathToClosestDot`, `AnyFoodSearchProblem`)
để tránh xung đột khi merge.

## 2. Mốc thời gian (điều chỉnh theo hạn nộp)

| Tuần | Việc | Ai |
|---|---|---|
| 1 | ✅ Framework + công cụ đã sẵn sàng. Cả nhóm đọc PLAN, chạy được `tools/run.py` và autograder | Tất cả |
| 1 | A xong BFS/UCS/A* (B, C, D cần dùng) | A |
| 2–3 | Corners, Food heuristic, Multi-agent | B, C, D |
| 2–3 | Chạy `heuristic_check`, heatmap, benchmark từng phần; báo lỗi sớm | Setup |
| 4 | Tích hợp, chạy `tools/benchmark.py` đầy đủ, đối chiếu tiêu chí mục 10 báo cáo | Tất cả |
| 5 | Cập nhật báo cáo bằng số liệu thật + biểu đồ, slide, demo | Tất cả |

## 3. Giao ước giữa các module (không tự ý đổi)

### Bài toán tìm kiếm (framework, `search.SearchProblem`)
```python
problem.getStartState()         -> state (hashable)
problem.isGoalState(state)      -> bool
problem.getSuccessors(state)    -> [(nextState, action, stepCost), ...]
problem.getCostOfActions(acts)  -> int
```

### Hàm tìm kiếm (A, trong `search.py`)
```python
breadthFirstSearch(problem)                   -> [action, ...]
uniformCostSearch(problem)                    -> [action, ...]
aStarSearch(problem, heuristic=nullHeuristic) -> [action, ...]
```
- Graph search: tập đã duyệt là `set` (không dùng list — tra cứu O(n) rất chậm).
- Dùng `util.PriorityQueue`; nên lưu đường đi bằng con trỏ cha thay vì copy cả list.
- **Không đếm nút thủ công** — framework và `tools/` tự đếm qua `getSuccessors`.

### Heuristic (B, C)
```python
heuristic(state, problem) -> số >= 0, bằng 0 tại trạng thái đích
```
- Phải **admissible và consistent** → kiểm bằng `tools/heuristic_check.py` trước khi tạo PR.
- Khoảng cách mê cung: **dùng module chung**, không gọi `mazeDistance()` gốc (mỗi lần gọi chạy lại BFS):
  ```python
  import os, sys
  sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pacpilot'))
  from mazeDistances import getMazeDistances

  def foodHeuristic(state, problem):
      position, foodGrid = state
      md = getMazeDistances(problem.walls)
      ...  md.distance(a, b)  ...
  ```
- Thông tin tính 1 lần (vd. khoảng cách giữa các cặp hạt) lưu trong `problem.heuristicInfo`.
- Lưu ý cho B: "nối tham lam góc gần nhất" **không đảm bảo admissible**. Nên dùng
  min trên mọi thứ tự đi qua các góc còn lại (chỉ tối đa 4! = 24 hoán vị).

### Agent đối kháng (D, trong `multiAgents.py`)
```python
agent.getAction(gameState) -> Directions.X
betterEvaluationFunction(gameState) -> float   # càng cao càng tốt
```
- Ghost dùng khoảng cách mê cung từ `getMazeDistances(gameState.getWalls())`, không dùng Manhattan.
- Thời gian mỗi nước < 100 ms: kiểm bằng `TelemetryAgent` (cột `avg_move_ms`, `p95_move_ms`).

## 4. Quy trình Git

- Nhánh chính `main` luôn chạy được. Mỗi người làm trên nhánh riêng: `feat/search-astar`, `feat/corners`, `feat/food-heuristic`, `feat/multiagent`, ...
- Mở Pull Request vào `main`, có ít nhất 1 người review. CI chạy `tests/` tự động.
- Trước khi tạo PR: autograder phần mình đạt, `heuristic_check` sạch (B, C), không commit file `.pyc`.
- Commit nhỏ, message rõ ràng: `search: A* dùng set cho closed list`.

## 5. Đối chiếu tiêu chí đánh giá (mục 10 báo cáo)

| Tiêu chí | Cách đo | Mục tiêu |
|---|---|---|
| Tối ưu lời giải | `benchmark.py`: `path_cost` A* = UCS/BFS | bằng nhau trên mediumMaze, bigMaze, mediumCorners, trickySearch |
| Số nút mediumCorners | `expanded` của `mediumCorners-astar` | < 1.200 |
| Số nút trickySearch | `expanded` của `trickySearch-astar` | < 700 (hướng tới ~376) |
| Thời gian mỗi nước | `avg_move_ms`, `p95_move_ms` | < 100 ms |
| Admissible / consistent | `heuristic_check.py` | không vi phạm |
| Tỷ lệ thắng | `mediumClassic-expectimax-d2`, 100 ván, seed cố định | 85–95% |
| Điểm trung bình | `avg_score` | 1.200–1.500 |
| Trực quan hóa | `heatmap.py` BFS vs A* | có hình trong báo cáo |
| Tái lập | `benchmark.py` dùng `-f` (fixRandomSeed) | chạy lại ra cùng số liệu |
