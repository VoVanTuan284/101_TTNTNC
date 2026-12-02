# Tài Liệu Nâng Cấp Phiên Bản 2 (Version 2 Upgrades)

**Phạm vi:** Ghi nhận toàn bộ các tính năng, cải tiến kiến trúc và bản sửa lỗi được phát triển tiếp nối sau bản chốt Version 1 (commit `bdc50b8`).  
**Trọng tâm Version 2:** Nâng cấp toàn diện giao diện Desktop Pygame ([`chess_ai/ui/desktop_pygame.py`](../chess_ai/ui/desktop_pygame.py)), bổ sung **Tab Analysis (Phân tích ván đấu đa Agent)**, **Chế độ Mô phỏng tư duy AI (Explainable AI Visualizer)** theo kiến trúc **Single Source of Truth**, và bộ notebook chuyên biệt trả lời 4 câu hỏi nghiên cứu (`RQ1`–`RQ4`).

---

## 1. Nâng Cấp Tab `Play` — Lịch Sử Nước Đi Dạng Thanh Cuộn (`MOVE HISTORY`)

- Chuyển khung `MOVE HISTORY (SAN)` từ hiển thị cố định 7 dòng cuối sang **danh sách có thanh cuộn dọc (Scrollbar)** cho phép xem lại toàn bộ nước đi từ đầu đến cuối ván đấu.
- Hỗ trợ đầy đủ thao tác:
  - Cuộn bằng **con lăn chuột (Mouse Wheel)** khi di chuột vào khung lịch sử.
  - **Click hoặc giữ kéo thanh cuộn dọc** bên cạnh phải khung.
  - **Click trực tiếp vào từng nước đi** của bên Trắng hoặc bên Đen để nhảy ngay bàn cờ về đúng thế cờ đó (ô nước đi đang xem được tô sáng viền).
  - Tự động cuộn đồng bộ khi có nước đi mới hoặc khi bấm các nút điều hướng Replay (`|<`, `<`, `>`, `>|` và phím mũi tên).

---

## 2. Tab Mới: `Analysis` — Phân Tích Ván Đấu Bằng Đa AI Agent

Thanh điều hướng trên cùng được nâng cấp thành **3 tab chính**: `Play` | `Analysis` | `Experiment`.

### 2.1. Nguồn Ván Đấu & Import / Export Chuẩn
- **Nguồn 1 — Ván đấu vừa chơi ở Tab `Play` (mặc định):** Tự động đồng bộ toàn bộ biên bản ván đấu và vị trí nước đi hiện tại ngay khi mở Tab `Analysis`.
- **Nguồn 2 — Tải tệp ván đấu chuẩn từ máy:** Hỗ trợ đa định dạng:
  - `.pgn` (Portable Game Notation — hỗ trợ tệp chứa nhiều ván đấu kèm dropdown chọn ván).
  - `.fen` / `.epd` (thế cờ đơn lẻ hoặc tập nhiều thế cờ chiến thuật).
  - `.jsonl` (tệp nhật ký thi đấu giải của hệ thống Arena trong `results/`).
- **Tiện ích nhanh:**
  - `Dán FEN/PGN`: Nạp trực tiếp biên bản PGN hoặc chuỗi FEN từ Clipboard.
  - `WAC-50`: Nạp nhanh bộ 50 thế cờ chiến thuật chuẩn [`resources/benchmark_positions.epd`](../resources/benchmark_positions.epd).
  - `Xuất file`: Mở **hộp thoại Save As của hệ điều hành** cho phép người dùng tự chọn thư mục, tên tệp và định dạng lưu (`.pgn`, `.fen`, hoặc `.jsonl` kèm đường cong Eval & phân loại chất lượng nước đi) thay vì lưu cố định vào `results/`.

### 2.2. Phân Tích Thế Cờ, Đánh Giá Chất Lượng & Nhánh Giả Định (`What-If`)
- **Lựa chọn linh hoạt 7 Agent full-board (`L1` → `L8`)** cùng hai thanh trượt điều chỉnh ngân sách (`Thời gian / nước` hoặc `Số Nodes / Sims`).
- **Trực quan hóa trên bàn cờ phân tích:**
  - **Mũi tên Xanh lá (`AI Best`):** Hiển thị nước đi tối ưu mà Agent đề xuất cho thế cờ đang xem.
  - **Mũi tên Cam (`Nước trong ván`):** Hiển thị nước đi thực tế tiếp theo trong biên bản để đối chiếu trực tiếp.
  - **Thanh Eval Bar dọc** bên trái bàn cờ và **Biểu đồ biến thiên lượng giá (Mini Eval Graph)** bên dưới bàn cờ (cho phép click trực tiếp vào đỉnh/đáy trên đồ thị để nhảy tới bước ngoặt/Blunder của ván đấu).
- **Nhánh thử nghiệm `What-If`:** Cho phép click đi thử các nước mới trực tiếp trên bàn cờ phân tích (hoặc bấm `Đi thử nước đề xuất của AI`) để kiểm tra diễn biến giả định, và bấm `Khôi phục mạch ván gốc` để quay về biên bản ban đầu bất cứ lúc nào.
- **Đánh giá chất lượng nước đi tức thì & Tách biệt Trắng / Đen:**
  - Ngay khi mở Tab `Analysis` (hoặc nạp ván đấu mới), hệ thống tự động đánh giá toàn bộ các nước đi (`1..N`) và hiển thị bảng **`CHẤT LƯỢNG`** tách riêng **2 cột Trắng | Hạng nước đi | Đen** kèm tỷ lệ **Accuracy %** riêng cho từng bên.
  - Sử dụng bộ ký hiệu cờ vua chuẩn ASCII sắc nét trên mọi font Windows: `!!` (`Best Move`), `!` (`Excellent`), `+` (`Good`), `?!` (`Inaccuracy`), `?` (`Mistake`), `??` (`Blunder`).
  - Khung nhận xét trong thẻ `AI ENGINE` hiển thị đánh giá của **chính nước $k$ vừa chọn** kèm gợi ý nước thay thế tốt hơn (`| Nên: ...`), hoạt động đầy đủ ngay cả ở nước cuối cùng của ván đấu.
  - Nút **`Quét đánh giá toàn ván đấu`** chạy chính Agent đang chọn qua toàn bộ thế cờ `0..N` và tính `pawns_lost` trực tiếp từ chênh lệch `Eval` của chính Agent đó (thay vì chỉ dựa vào hàm tĩnh 1-ply).

### 2.3. So Sánh Đa Agent — `Hội đồng AI` (`[C]`)
- Chạy song song 6 cấp độ Agent (`L2`, `L3`, `L4`, `L5`, `L7`, `L8`) trên cùng một thế cờ để đối chiếu nước đi đề xuất, điểm Eval và chỉ số đặc thù của từng họ thuật toán (`d=... · ...n` cho L3, `... sims · d=...` cho L4/L7/L8, `P=...% · 1-pass` cho L5, `6-Tier` cho L2).
- Click trực tiếp vào bất kỳ dòng Agent nào trong bảng để chuyển nhanh sang phân tích chi tiết bằng Agent đó.

---

## 3. Chế Độ `Mô Phỏng Tư Duy AI` (Explainable AI Visualizer)

Được tích hợp dưới dạng **Sub-mode chuyên biệt ngay bên trong Tab `Analysis`** (mở bằng nút **`Mô phỏng tư duy AI [T]`** hoặc phím `T`), giúp giải phóng toàn bộ khung hình `1280 × 716` cho bàn cờ trực quan và khung giải phẫu thuật toán rộng `798px`.

### 3.1. Kiến Trúc `Single Source of Truth` (Đồng Nhất 100% Kết Quả)
Để loại bỏ hoàn toàn tình trạng chạy lại mô phỏng ra nước đi khác với kết quả ở Tab `Analysis`, Version 2 xây dựng luồng chạy hợp nhất tại [`chess_ai/ui/reasoning_tracer.py`](../chess_ai/ui/reasoning_tracer.py) (`run_agent_analysis_with_trace`):

- **Phân tích 1 lần — ghi vết ngay trong lượt chạy thật:** Tab `Analysis` chạy đúng động cơ tìm kiếm thật của Agent theo ngân sách trên thanh trượt, lưu đồng thời `best_move`, `top_candidates` (đúng hệ đơn vị của chính Agent) và `reasoning_trace` vào `analysis_cache`.
- **Mở mô phỏng tức thì (`0ms`):** Khi chuyển sang `Mô phỏng tư duy AI [T]`, hệ thống nạp thẳng `reasoning_trace` từ bộ đệm chung → đảm bảo **100% trùng khớp tuyệt đối** về nước đi, điểm Eval, độ sâu và số simulations.
- **Không ảnh hưởng thí nghiệm cũ / Arena / Play:** Các hook ghi vết mới bổ sung vào động cơ lõi đều là tham số tùy chọn mặc định tắt (`collect_trace=False` ở [`level2_heuristic.py`](../chess_ai/agents/level2_heuristic.py), `trace_data=None` ở [`alphabeta.py`](../chess_ai/search/alphabeta.py), `on_trace_step=None` ở [`mcts_uct.py`](../chess_ai/search/mcts_uct.py) và [`mcts_puct.py`](../chess_ai/search/mcts_puct.py)), giữ nguyên 100% logic quyết định và kết quả tái lập.

### 3.2. Năm Khung Trực Quan Hóa Chuyên Biệt Theo Họ Thuật Toán
- **Level 1 (`Random`):** Biểu đồ phân phối xác suất đồng đều $1/N$ trên tập nước hợp lệ và bước rút thăm ngẫu nhiên.
- **Level 2 (`Heuristic 6-Tier`):** Phễu 6 tầng ưu tiên (`T1 Mate-1` $\to$ `T6 Avoid Mate`), bảng phân rã điểm thành phần (`Static + Center − SEE Threat = Score`) và khung phát hiện **Xung đột luật (Rule Conflicts)**.
- **Level 3 (`Alpha-Beta + ID + TT + Quiescence`):** Sơ đồ cây tìm kiếm 2 tầng phân màu nhánh **PV** (xanh lá) vs nhánh bị **Beta Cutoff** (đỏ gạch ngang `CUT`), dải KPI (`Depth`, `Nodes`, `Cutoffs`, `TT Hits`) và lịch sử **Iterative Deepening** qua từng độ sâu thật.
- **Level 5 (`Supervised Dual-Head ResNet`):** Đường ống 3 bước (`Tensor 18×8×8` $\to$ `Policy Head + Legal Mask` $\to$ `Value Head`), **Bản đồ nhiệt (Policy Heatmap)** + Top 5 mũi tên xác suất trực tiếp trên bàn cờ, biểu đồ Top 8 xác suất và đồng hồ đo `Value V(s)` + `Policy Entropy`.
- **Level 4 (`MCTS UCT`), Level 7 (`Guided PUCT`), Level 8 (`AlphaZero`):** Thanh 4 pha (`Selection` $\to$ `Expansion` $\to$ `Evaluation` $\to$ `Backprop`), cây MCTS trực tiếp cập nhật `N`, `Q`, `P` theo tiến độ mô phỏng thật và biểu đồ **Đối chiếu trực giác mạng (`Prior P`) vs Tìm kiếm cây (`Visit Share N/ΣN`)**.

### 3.3. Trình Phát Lại (Playback Controls)
- Hỗ trợ đầy đủ `|<`, `<`, `▶ / ||` (`Space`), `>`, `>|`, cuộn chuột để chuyển bước, chọn tốc độ (`0.5x`, `1x`, `2x`, `4x`), click trực tiếp lên **Timeline Scrubber**, và bấm chọn các nút **PV Pills** (`Bàn gốc | 1. ... | 2. ...`) để xem trước thế cờ AI đang tưởng tượng trên bàn cờ.

---

## 4. Củng Cố Độ Ổn Định, Đa Luồng & Notebook Nghiên Cứu

- **An toàn đa luồng (Thread-Safety) & Quản lý bộ nhớ:**
  - Tách riêng `analysis_executor` khỏi `executor` của Tab `Play` để thao tác phân tích không bao giờ làm nghẽn AI đang thi đấu.
  - Thêm khóa riêng theo từng `agent_id` (`_get_analysis_agent_lock`) tránh race condition khi chạy đồng thời phân tích đơn, `Hội đồng AI`, `Quét toàn ván` và `Mô phỏng tư duy`.
  - Giới hạn dung lượng `analysis_cache` theo chính sách **LRU (`max = 256`)** và thêm `req_id` chống ghi đè trạng thái khi người dùng click tua nhanh nhiều nước.
- **Bộ 4 Notebook chuyên đề trả lời Câu hỏi Nghiên cứu (`RQ1`–`RQ4`):**
  - [`notebooks/rq1_policy_value_puct.ipynb`](../notebooks/rq1_policy_value_puct.ipynb)
  - [`notebooks/rq2_classical_pruning_horizon.ipynb`](../notebooks/rq2_classical_pruning_horizon.ipynb)
  - [`notebooks/rq3_mcts_diminishing_returns.ipynb`](../notebooks/rq3_mcts_diminishing_returns.ipynb)
  - [`notebooks/rq4_heuristic_vs_dl_style.ipynb`](../notebooks/rq4_heuristic_vs_dl_style.ipynb)

---

## 5. Tổng Hợp Các Tệp Trọng Tâm & Kiểm Thử Xác Minh

| Tệp | Vai trò nâng cấp trong Version 2 |
| :--- | :--- |
| [`chess_ai/ui/desktop_pygame.py`](../chess_ai/ui/desktop_pygame.py) | Thanh cuộn Move History (Tab Play), toàn bộ Tab Analysis, Save As đa định dạng, bảng Trắng/Đen + Accuracy %, Hội đồng AI, giao diện Mô phỏng tư duy AI & đồng bộ đa luồng LRU. |
| [`chess_ai/ui/reasoning_tracer.py`](../chess_ai/ui/reasoning_tracer.py) | Module mới cài đặt `run_agent_analysis_with_trace` (Single Source of Truth) và sinh `ReasoningTrace` cho đủ 7 Agent (`L1`–`L8`). |
| [`chess_ai/search/alphabeta.py`](../chess_ai/search/alphabeta.py) | Hook tùy chọn `trace_data=None` ghi nhận vòng Iterative Deepening, PV từ TT và Beta Cutoffs thật. |
| [`chess_ai/search/mcts_uct.py`](../chess_ai/search/mcts_uct.py) | Hook tùy chọn `on_trace_step=None` ghi nhận các khung hình mô phỏng UCT thật và shortcut Mate-in-1 / Forced Move. |
| [`chess_ai/search/mcts_puct.py`](../chess_ai/search/mcts_puct.py) | Hook tùy chọn `on_trace_step=None` ghi nhận tiến độ mô phỏng PUCT thật (cả chế độ đơn và batched GPU). |
| [`chess_ai/agents/level2_heuristic.py`](../chess_ai/agents/level2_heuristic.py) | Tham số tùy chọn `collect_trace=False` lưu phân rã điểm 6 Tiers và xung đột luật ngay trong lượt chọn nước thật. |
| [`tests/test_ui_logic.py`](../tests/test_ui_logic.py) | Mở rộng lên **8 kiểm thử tự động** bao phủ cuộn lịch sử, Tab Analysis, Save As tùy chọn, đồng nhất Single-Source-of-Truth cho cả 7 Agent, tách Trắng/Đen, hitbox Hội đồng AI và LRU cache. |

### Kết quả kiểm thử hồi quy xác nhận
- `pytest tests/test_ui_logic.py` → **8 passed**
- `pytest tests/test_tv1_core_classical.py tests/test_agents_sanity.py tests/test_level7_puct.py` → **20 passed**
- `pytest tests/test_experiments_phase1_2.py tests/test_experiments_phase3_4.py tests/test_arena_metrics.py` → **10 passed**
