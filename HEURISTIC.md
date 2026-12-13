# PacPilot • Heuristic v2

Bản này dựa trên Pacman-main.zip. Giữ riêng trong nhóm theo điều khoản học tập của CS188. Phần Game và DRL do nhóm khác phụ trách. Kế hoạch cũ trong docs/PLAN.md được giữ nguyên để tham khảo.

## Chạy từ thư mục chứa README.md

Dùng Python 3.10 trở lên, đã kiểm thử với Python 3.12.14. Trên Windows có thể thay python bằng py. Thêm -q sau tên agent nếu chạy không có cửa sổ. Để mở giao diện cần Tkinter.

```bash
python tools/run.py p1 -- -l mediumClassic -p HeuristicAgent
python tools/run.py p1 -- -l bigMaze -p SearchAgent -a fn=astar,heuristic=manhattanHeuristic
python tools/run.py p1 -- -l mediumCorners -p AStarCornersAgent
python tools/run.py p1 -- -l trickySearch -p AStarFoodSearchAgent
python tools/run.py p1 -- -l bigSearch -p ClosestDotSearchAgent
```

## Cách giải thích khi demo

- p1_search/search.py dùng liên kết cha để dựng đường đi. DFS dùng ngăn xếp, BFS dùng deque và đánh dấu ngay lúc xếp hàng để mỗi trạng thái chỉ vào hàng một lần. UCS ưu tiên g, Greedy ưu tiên h và A* ưu tiên g+h. UCS và A* cho phép mở lại trạng thái khi tìm được chi phí thấp hơn. Greedy và DFS không bảo đảm tối ưu.
- p1_search/searchAgents.py giữ Manhattan và Euclidean có sẵn. Corners lưu vị trí và tập góc còn lại, chạy BFS từ bốn góc rồi dùng quy hoạch động. Mỗi cặp (góc vừa đến, tập góc còn lại) được tính một lần, tối đa 32 trường hợp. Mọi hành trình có một thứ tự thăm góc và mỗi chặng dài ít nhất bằng khoảng cách ngắn nhất. Ghép các chặng ngắn nhất theo thứ tự tốt nhất cho chi phí tối ưu.
- extremePairHeuristic chiếu các hạt lên trục x+y. Mỗi bước đổi tổng đúng một đơn vị. Chi phí để chạm cả hai cực trên trục là cận dưới, có thể yếu khi nhiều hạt có cùng tổng.
- foodHeuristic cộng khoảng cách đến hạt gần nhất với trọng số cây khung nhỏ nhất (Prim) nối những hạt còn lại. Sau khi ăn hạt đầu tiên, hành trình phải nối tất cả các hạt, nên chi phí còn lại ít nhất bằng MST. Khi ăn một hạt, có thể nối hạt đó vào cây mới bằng cạnh ngắn nhất. Đây là lý do ước lượng giảm không quá một đơn vị mỗi bước. Cây được lưu theo tập thức ăn. Khoảng cách dùng lại BFS trong pacpilot/mazeDistances.py.
- ClosestDot chạy BFS tới hạt gần nhất sau mỗi chặng. HeuristicAgent dành cho bản đồ có ma. Nó xét những ô ma có thể tới trong 5 lượt, tính cả hướng đi, tốc độ khi sợ và thời điểm hết sợ. Với từng hành động, agent tìm chuỗi di chuyển tránh vùng nguy hiểm lâu nhất rồi xét điểm thức ăn, viên sức mạnh, ngõ cụt và lịch sử 12 vị trí. Agent tính lại mỗi lượt. Đây là dự đoán ngắn hạn, có thể quá thận trọng hoặc bỏ sót nguy hiểm sau khi ma hồi sinh.

## So sánh với heuristic.patch ban đầu

Mỗi phiên bản chơi 150 ván trên mỗi bản đồ với RandomGhost, seed 0–149 và giới hạn 1.000 lượt Pacman. Không ván nào chạm giới hạn. Dùng cùng seed đầu ván giúp tái lập thí nghiệm. Khi hai agent đi khác đường, ma vẫn có thể đi khác nhau.

| Bản đồ | V1 thắng | V2 thắng | Điểm TB V1 | Điểm TB V2 |
|---|---:|---:|---:|---:|
| smallClassic | 135/150 | 138/150 | 1.337,08 | 1.402,92 |
| mediumClassic | 138/150 | 147/150 | 1.734,26 | 1.848,95 |
| trickyClassic | 117/150 | 132/150 | 2.427,09 | 2.658,83 |
| Tổng | 390/450 | 417/450 | 1.832,81 | 1.970,23 |

Dùng seed 0–99 để chọn độ sâu dự đoán giữa 3 và 5 lượt. Trên nhóm kiểm tra riêng gồm seed 100–149, V2 thắng 136/150 và V1 thắng 126/150. Riêng smallClassic trong nhóm này, V2 thắng 43/50 so với 47/50 của V1. Kết quả có thể khác trên bản đồ hoặc loại ma khác.

Thời gian trung bình mỗi quyết định tăng từ 0,056 lên 0,127 ms, tính theo từng lượt, chưa kể khởi tạo. Một phép đo riêng dùng benchmark.py với tùy chọn -f cố định seed một lần cho cả chuỗi 100 ván mediumClassic. V2 thắng 96/100 trong phép đo riêng này.

| Tìm kiếm | Chi phí V1 và V2 | Nút mở rộng V1 và V2 | V1 (ms) | V2 (ms) |
|---|---:|---:|---:|---:|
| BFS bigMaze | 210 | 620 | 1,323 | 1,172 |
| BFS mediumCorners | 106 | 1.966 | 5,843 | 5,107 |
| A* mediumCorners | 106 | 189 | 18,607 | 1,658 |
| A* bigCorners | 162 | 195 | 81,837 | 2,890 |
| A* MST trickySearch | 60 | 255 | 17,953 | 16,745 |

Thời gian tìm kiếm là trung vị 21 lần, tính cả khởi tạo bài toán, xóa cache khoảng cách trước mỗi lần. Trên mediumCorners, số lần BFS để tính khoảng cách giảm từ 112 xuống 4. Thời gian phụ thuộc phần cứng và tải hệ thống.

Bản ZIP có kết quả trong results/ gồm seeds_v1.csv, seeds_v2.csv, search_times.csv, các báo cáo kiểm thử và hình minh họa. Patch Git chỉ chứa mã nguồn, cấu hình, kiểm thử và hướng dẫn. Autograder P1 cho 26/25 (q7 có một điểm thưởng). Kiểm tra thực nghiệm heuristic không phát hiện vi phạm trong mẫu.

## Chạy lại

Chạy từ thư mục gốc. Bài đo với nhiều seed có thể mất một vài phút. Để so sánh V1, dùng cùng tools/evaluate_heuristic.py trong bản V1 và đặt tên file kết quả khác.

```bash
python -m unittest discover -s tests
python tools/run.py p1 --autograder -- --no-graphics
python tools/heuristic_check.py -l mediumCorners -p CornersProblem -H cornersHeuristic --max-states 10000 --samples 100
python tools/heuristic_check.py -l trickySearch -p FoodSearchProblem -H foodHeuristic --samples 10
python tools/heuristic_check.py -l trickySearch -p FoodSearchProblem -H extremePairHeuristic --samples 10
python tools/evaluate_heuristic.py --games 150 -o results/replay.csv
python tools/benchmark.py --config tools/heuristic_runs.json -o results/benchmark_v2.csv
```

Để tạo biểu đồ và bản đồ nhiệt, chạy thêm các lệnh sau.

```bash
python -m pip install -r requirements.txt
python tools/plot_results.py results/benchmark_v2.csv
python tools/heatmap.py -l bigMaze -f bfs
python tools/heatmap.py -l bigMaze -f astar -H manhattanHeuristic
```
