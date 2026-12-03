# PacPilot – Bot chơi Pac-Man dùng Heuristic Search

Dự án môn học: xây dựng tác tử Pac-Man dùng A*, các heuristic (Manhattan, Corners,
x + y Extreme-Pair, MST) và tìm kiếm đối kháng (Minimax, Alpha-Beta, Expectimax)
trên framework **UC Berkeley CS188**.

> Kế hoạch, phân công và quy ước giao tiếp giữa các module: **[docs/PLAN.md](docs/PLAN.md)**

## Cấu trúc repo

```
p1_search/        Framework CS188 Project 1 (search.zip)     – A, B, C làm việc ở đây
p2_multiagent/    Framework CS188 Project 2 (multiagent.zip) – D làm việc ở đây
pacpilot/         Code dùng chung của nhóm
  mazeDistances.py   khoảng cách mê cung có cache (BFS mỗi ô nguồn đúng 1 lần)
  telemetry.py       đếm nút mở rộng, đo thời gian mỗi nước đi
  pacpilotAgents.py  TelemetryAgent: bọc agent bất kỳ để ghi điểm/thắng/thời gian
tools/
  run.py             chạy pacman.py / autograder.py với PYTHONPATH đã cấu hình
  benchmark.py       chạy hàng loạt thí nghiệm (benchmarks.json) → CSV
  plot_results.py    CSV → biểu đồ cho báo cáo
  heatmap.py         bản đồ nhiệt các ô được mở rộng
  heuristic_check.py kiểm tra admissible / consistent bằng thực nghiệm
tests/            unit test cho pacpilot/ và tools/ (không cần framework)
results/          kết quả benchmark, biểu đồ
docs/PLAN.md      kế hoạch dự án
```

## Cài đặt

1. Python **3.10+** (kèm `tkinter` để xem đồ họa).
2. Tải framework gốc từ trang CS188 (https://inst.eecs.berkeley.edu/~cs188/ → Projects):
   giải nén `search.zip` vào `p1_search/` và `multiagent.zip` vào `p2_multiagent/`
   (các file `pacman.py`, `game.py`, ... nằm trực tiếp trong thư mục đó).
3. Tùy chọn, để vẽ biểu đồ: `pip install -r requirements.txt`

Kiểm tra:

```bash
python tools/run.py p1 -- -l tinyMaze -p GoWestAgent
python -m unittest discover -s tests
```

## Các lệnh thường dùng

```bash
# Chạy một agent (tham số sau -- chuyển nguyên cho pacman.py)
python tools/run.py p1 -- -l mediumMaze -p SearchAgent -a fn=astar,heuristic=manhattanHeuristic
python tools/run.py p1 -- -l mediumCorners -p AStarCornersAgent -z 0.5
python tools/run.py p2 -- -l mediumClassic -p ExpectimaxAgent -a evalFn=better,depth=2

# Autograder
python tools/run.py p1 --autograder -- -q q4
python tools/run.py p2 --autograder

# Kiểm tra heuristic có admissible / consistent không
python tools/heuristic_check.py -l mediumCorners -p CornersProblem -H cornersHeuristic
python tools/heuristic_check.py -l trickySearch -p FoodSearchProblem -H foodHeuristic --samples 30

# Bản đồ nhiệt vùng tìm kiếm (so sánh tìm kiếm mù và heuristic)
python tools/heatmap.py -l bigMaze -f bfs
python tools/heatmap.py -l bigMaze -f astar -H manhattanHeuristic

# Benchmark toàn bộ + vẽ biểu đồ
python tools/benchmark.py
python tools/benchmark.py --only Corners trickySearch
python tools/plot_results.py results/benchmark_<thời gian>.csv
```

## Bản quyền

Framework Pac-Man thuộc UC Berkeley (http://ai.berkeley.edu). Theo license của
CS188: chỉ dùng cho mục đích học tập, **giữ nguyên ghi chú bản quyền** trong các
file của Berkeley và **không công khai lời giải** — vì vậy repo này để **private**.
