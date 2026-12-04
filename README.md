# 101_TTNTNC — Hệ Thống Game AI Cờ Vua Đa Cấp Độ ($8 \times 8$ FIDE)

**Môn học:** Trí tuệ Nhân tạo Nâng cao  
**Chủ đề:** Xây dựng và Đánh giá Game AI Đa Cấp Độ  
**Trò chơi:** Cờ vua chuẩn FIDE $8 \times 8$ _(Đề tài và phạm vi 8 cấp độ đã được giảng viên phê duyệt chính thức)_  
**Phiên bản Python chuẩn:** Python $\ge 3.11$ (ghim tại [`.python-version`](.python-version) và [`pyproject.toml`](pyproject.toml))  
**Quy mô nhóm:** 3 Thành viên (`TV1: Tuấn`, `TV2: Đức`, `TV3: Vinh`) | Phân công đóng góp: $33.3\% - 33.3\% - 33.4\%$ (chi tiết tại [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md))

---

## 1. Tổng Quan Dự Án & Kiến Trúc 8 Cấp Độ Tác Tử

Dự án hiện thực hóa một hệ thống Game AI Cờ vua chuẩn FIDE $8 \times 8$ đóng gói trong package trung tâm `chess_ai/` theo kiến trúc sạch (Clean / Hexagonal Architecture), bao gồm đầy đủ 8 cấp độ tác tử:

|  Cấp độ   | Tên Tác Tử          | Phân loại | Phương pháp & Đặc trưng Kỹ thuật Chính                                                                                                                   |
| :-------: | :------------------ | :-------: | :------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Cấp 1** | `Level1_Random`     | Bắt buộc  | Chọn ngẫu nhiên đồng đều từ `legal_actions()`, làm mốc đối chứng sàn (Baseline).                                                                         |
| **Cấp 2** | `Level2_Heuristic`  | Bắt buộc  | Luật ưu tiên **6 Tiers** (Mate-in-1 $\to$ Phong Hậu/SEE $\to$ Vị trí & 4 ô trung tâm + Safe Check $\to$ Chống lặp/Pat/Mate) + ghi nhận xung đột luật. |
| **Cấp 3** | `Level3_AlphaBeta`  | Bắt buộc  | Iterative Deepening Negamax $\alpha$-$\beta$ + PVS + Aspiration Windows + Move Ordering + Zobrist TT + Quiescence/SEE. |
| **Cấp 4** | `Level4_MCTS_UCT`   | Bắt buộc  | Vanilla MCTS (UCB1/UCT) với mô phỏng cắt ngưỡng (`max_rollout_depth: 60`, rollout ưu tiên `see_capture >= 0`), phát hiện lặp 3 lần và định giá tĩnh. |
| **Cấp 5** | `Level5_Supervised` | Bắt buộc  | Mạng Dual-Head ResNet (6 blocks, 64 filters) đầu vào Tensor `(18, 8, 8)` góc nhìn bên đi, huấn luyện từ **1.000.000 mẫu Lichess Elite** (Top-1 `34.41%`, Top-3 `60.74%`). |
| **Cấp 6** | `Level6_RL_KRK`     |  Mở rộng  | Học tăng cường **Afterstate TD($\lambda$) + đối xứng D4** chuyên biệt trên các cờ tàn ít quân **KQK (`100%`), KRK (`98%`), KPK (`75%`)**, đối chứng Batch REINFORCE. |
| **Cấp 7** | `Level7_GuidedMCTS` |  Mở rộng  | AlphaGo-inspired Guided MCTS (PUCT + FPU + Tree Reuse + Batched GPU) tích hợp Policy Prior $P(s, a)$ và Value Head $V(s)$ của Cấp 5. |
| **Cấp 8** | `Level8_AlphaZero`  |  Mở rộng  | Vòng lặp Self-Play PUCT + Circular Replay Buffer + Checkpoint Arena Gating (ngưỡng thắng $\ge 55\%$, bảo toàn Champion chống suy thoái). |

---

## 2. Cấu Trúc Thư Mục & Tài Liệu Đặc Tả (`configs/`, `chess_ai/`, `resources/`, `results/`, `docs/`)

- **Cấu hình trung tâm (`configs/` — Single Source of Truth):**
  - [`configs/default_config.yaml`](configs/default_config.yaml): Đường dẫn, 10 Random Seeds chuẩn, cấu hình ETL Lichess Elite, Arena 50 khai cuộc & Logging.
  - [`configs/model_resnet.yaml`](configs/model_resnet.yaml): Đặc tả Tensor `(18, 8, 8)` lật bàn cờ theo bên đi, kiến trúc Dual-Head ResNet & Schema Checkpoint.
  - [`configs/search_params.yaml`](configs/search_params.yaml): Bảng điểm PST Michniewski, MVV-LVA, siêu tham số Alpha-Beta, UCT, PUCT, RL (Cấp 6) & Self-Play (Cấp 8).
- **Tài nguyên thế cờ chuẩn (`resources/` — được commit):**
  - [`resources/benchmark_positions.epd`](resources/benchmark_positions.epd): Bộ 50 thế cờ chiến thuật chuẩn Win At Chess (`WAC.001` – `WAC.050`).
  - [`resources/openings_50.epd`](resources/openings_50.epd): Bộ 50 thế cờ khai cuộc cân bằng (6–8 plies) phục vụ giải đấu Arena.
- **Kết quả thực nghiệm & Trọng số nộp bài (`results/`, `checkpoints/`, `report/` — được commit):**
  - `checkpoints/`: Lưu trữ trực tiếp `best_model.pt` (Level 5 v2), `l6_krk_qtable.pkl` (Level 6 Afterstate TD($\lambda$)+D4) và `l8_alphazero_best.pt` (Level 8 Champion v0).
  - `results/`: Lưu trữ log thi đấu chuẩn hóa 200 ván/cặp (`round_robin_200/`, `dual_mode_200/`), kết quả `ablation1/`, `ablation2/`, `training/` và biểu đồ `figures/`.
  - `notebooks/`: Bộ 6 notebook chuyên đề (`01`–`06`), `train_level5_colab.ipynb`, `train_level8_colab.ipynb` và `analysis.ipynb` tổng hợp (chi tiết tại [`docs/NOTEBOOKS_GUIDE.md`](docs/NOTEBOOKS_GUIDE.md)).
  - `report/`: Chứa báo cáo 5 chương, slide thuyết trình, poster A0 và link video demo.
- **Tài liệu kỹ thuật (`docs/`):**
  - [`docs/TTNTNC_De_tai_cuoi_ky_Game_AI.pdf`](docs/TTNTNC_De_tai_cuoi_ky_Game_AI.pdf): Đề bài gốc và Rubric chấm điểm môn Trí tuệ Nhân tạo Nâng cao.
  - [`docs/DECISIONS.md`](docs/DECISIONS.md): Hồ sơ các quyết định kiến trúc & kỹ thuật đã đóng băng (`ADR-01` $\to$ `ADR-09`).
  - [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md): Bảng phân công nhiệm vụ, nhánh Git và tỷ lệ đóng góp (`33.3% / 33.3% / 33.4%`) của 3 thành viên.
  - [`docs/PROMPT_AND_FILE_SPEC.md`](docs/PROMPT_AND_FILE_SPEC.md): Đặc tả kiến trúc Clean Architecture, 8 cấp độ tác tử và hợp đồng giao diện `GameEnv` / `ChessEnv` / `BaseAgent`.
  - [`docs/DATASET_SPEC.md`](docs/DATASET_SPEC.md): Quy trình ETL dữ liệu Lichess Elite Database, bộ lọc 5 tiêu chí, khử trùng Zobrist 64-bit, lưu trữ `np.memmap` và schema checkpoint.
  - [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md): Giao thức giải đấu Round-Robin 200 ván/cặp trên 50 khai cuộc, kiểm định Wilson/Bootstrap 95% và thiết kế 2 bài Ablation Studies.
  - [`docs/VERSION_2_UPGRADES.md`](docs/VERSION_2_UPGRADES.md): Tài liệu tổng hợp toàn bộ nâng cấp **Version 2** (Tab `Analysis` phân tích ván đấu đa Agent, chế độ `Mô phỏng tư duy AI` theo kiến trúc Single Source of Truth, 2 chế độ hiệu ứng `Cơ bản / Nâng cao` trong `Cài đặt → Mô phỏng AI`, đồng bộ 8/8 biểu đồ Dark Theme Tab `Experiment`, lịch sử nước đi có thanh cuộn & kiểm định độ trung thực dấu góc nhìn).
  - [`docs/GITFLOW.md`](docs/GITFLOW.md): Quy trình chia nhánh, chuẩn Conventional Commits, quy định Pull Request và quản lý dữ liệu lớn.
  - [`docs/HANDOFF_AND_QA.md`](docs/HANDOFF_AND_QA.md): Quy ước bàn giao giữa các thành viên và danh mục kịch bản kiểm thử tự động (hiện thực hóa thành 54 hàm `pytest` trên 9 tệp kiểm thử đang hoạt động).
  - [`docs/SPRINT_PLAN_15DAYS.md`](docs/SPRINT_PLAN_15DAYS.md): Ma trận trách nhiệm RACI và lộ trình triển khai chi tiết 15 ngày theo 5 pha.
  - [`docs/REPORT_OUTLINE.md`](docs/REPORT_OUTLINE.md): 4 câu hỏi nghiên cứu (`RQ1`–`RQ4`) và dàn ý chi tiết Báo cáo khoa học 5 chương chuẩn IEEE.
  - [`docs/101_TTNTNC_Architecture_Guide.pdf`](docs/101_TTNTNC_Architecture_Guide.pdf): Tài liệu PDF kỹ thuật 8 trang trình bày trọn vẹn thiết kế dự án `101_TTNTNC` (Clean Architecture, 8 cấp độ tác tử `L1`–`L8`, ETL Lichess Elite, Desktop UI V2.0 & Kết quả thực nghiệm `RQ1`–`RQ4`), kèm sơ đồ kiến trúc vector SVG phong cách cheat-sheet (tái tạo bằng [`scripts/build_architecture_pdf.py`](scripts/build_architecture_pdf.py)).
  - [`docs/NOTEBOOKS_GUIDE.md`](docs/NOTEBOOKS_GUIDE.md): Hướng dẫn cấu trúc, đầu vào/đầu ra và quy ước sử dụng bộ 6 notebook chuyên đề trong `notebooks/`.

---

## 3. Cài Đặt Môi Trường (`.venv`) & Hướng Dẫn Thực Thi Nhanh

> **Lưu ý làm việc nhóm:** Thư mục `.venv/` đã được chặn trong [`.gitignore`](.gitignore) để mỗi thành viên tự tạo môi trường cục bộ theo hệ điều hành của mình mà không xung đột Git.

### 3.1. Khởi tạo môi trường ảo `.venv` (Python 3.11)

**Cách A — Dùng `uv` (Khuyên dùng, tự động tải đúng Python 3.11 theo `.python-version`):**

```powershell
# Windows PowerShell
uv venv --python 3.11 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e .
```

**Cách B — Dùng `venv + pip` mặc định (Windows / macOS / Linux):**

```powershell
# Windows PowerShell (dùng Python >= 3.11)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 3.2. Các lệnh chạy chính (Quick Start CLI)

Sau khi kích hoạt `.venv`, có thể chạy trực tiếp bằng `python -m ...` hoặc các lệnh CLI đã đăng ký trong [`pyproject.toml`](pyproject.toml):

```bash
# 1. Chạy kiểm thử tự động (Core, L1-L8, ETL, Arena & UI: 54 tests pass)
pytest -v

# 2. Trích xuất dữ liệu từ Lichess Elite Database ra mảng nhị phân np.memmap
chess-etl --config configs/default_config.yaml
# (hoặc: python -m chess_ai.etl.pgn_etl --config configs/default_config.yaml)

# 3. Huấn luyện các cấp độ Học máy / Học sâu:
#    - Cấp 5 (Supervised Dual-Head ResNet v2 — đã hoàn tất & lưu checkpoints/best_model.pt):
chess-train-sl --config configs/model_resnet.yaml
#    - Cấp 6 (RL cờ tàn Afterstate TD(λ)+D4 KQK/KRK/KPK + REINFORCE KRK):
chess-train-rl --config configs/search_params.yaml
#      (chạy nhanh: chess-train-rl --episodes 5000 --reinforce-episodes 1000)
#    - Cấp 8 (AlphaZero Self-Play & Arena Gating — đã hoàn tất & lưu checkpoints/l8_alphazero_best.pt):
chess-selfplay

# 4. Vận hành giải đấu đối kháng Round-Robin (200 ván/cặp trên 50 thế cờ khai cuộc cân bằng)
chess-arena --config configs/default_config.yaml --budget-mode workload_control

# 5. Tái tạo bảng kết quả, khoảng tin cậy Wilson/Bootstrap 95% và biểu đồ báo cáo
python scripts/reproduce_experiment.py --from-logs --config configs/default_config.yaml

# 6. Khởi động giao diện đồ họa Pygame (Người vs Người, Người vs Máy, Máy vs Máy & Research Lab)
chess-ui
# (hoặc: python -m chess_ai.ui.desktop_pygame)
```

### 3.3. UI Pygame: Người vs AI và replay

Lớp giao diện nằm tại [`chess_ai/ui/desktop_pygame.py`](chess_ai/ui/desktop_pygame.py).
UI không chứa luật cờ hoặc thuật toán tìm kiếm: bàn cờ được dựng từ `ChessEnv.render("fen")`,
nước đi được lọc từ `legal_actions()` và thực thi bằng `step()`. AI nhận một `clone()` của
môi trường trong worker riêng, sau đó UI áp dụng nước đi vào môi trường chính.

```text
ChessPygameApp
  ├─ ChessEnv: trạng thái, legal actions, SAN, terminal/result
  ├─ BaseAgent: select_move(env_clone, time_limit, max_workload)
  └─ MoveRecord: action + snapshot clone + SAN + thời gian
```

Click một quân rồi click ô đích để đi. Panel hỗ trợ ván mới, đảo bàn, undo, lịch sử nước đi có thanh cuộn và replay.
Ngoài Tab `Play` và `Experiment` (đồng bộ 8/8 biểu đồ Dark Theme), phiên bản 2 bổ sung **Tab `Analysis`** (phân tích ván đấu từ Tab Play hoặc tệp `PGN`/`FEN`/`EPD`/`JSONL`, so sánh Hội đồng AI, nhánh thử `What-If`) và chế độ **Mô phỏng tư duy AI (`[T]`)** với 2 gói hiệu ứng `Cơ bản` (mặc định, tối ưu máy yếu) / `Nâng cao` trong `Cài đặt → Mô phỏng AI` — chi tiết xem tại [`docs/VERSION_2_UPGRADES.md`](docs/VERSION_2_UPGRADES.md).
Phím tắt: `N` (ván mới), `F` (đảo bàn), `U` (undo), `Home/Left/Right/End` (replay),
`P` (đổi phe), `A` (đổi cấp AI), `B` (đổi time limit/số mô phỏng), `T` (mô phỏng tư duy AI trong Tab Analysis).

---

## 4. Quy Trình Gitflow & Quy Định Nhóm

Toàn bộ quy chuẩn chia nhánh (`main`, `dev`, `feature/tv1-*`, `feature/tv2-*`, `feature/tv3-*`), quy tắc **Conventional Commits**, kiểm tra `pytest` trước khi tạo Pull Request và quy định loại trừ dữ liệu lớn được đặc tả chi tiết tại [`docs/GITFLOW.md`](docs/GITFLOW.md).

---

## 5. Quy Cách Đóng Gói Nộp Bài

Theo Mục 3.7 của đề bài, toàn bộ hồ sơ nộp cuối kỳ được đóng gói thành một tệp ZIP duy nhất:

```text
NhomXX_Chess_TTNTNC_HoTen_MaSV.zip
```
