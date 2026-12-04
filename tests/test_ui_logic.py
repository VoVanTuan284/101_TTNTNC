"""
tests/test_ui_logic.py
Kiểm thử logic điều khiển của giao diện Pygame (không mở cửa sổ đồ họa):
- san(), termination_reason() trên ChessEnv
- _play_action, _undo, _restore_index, _find_action, _handle_panel_click, chế độ AI vs AI
"""

import chess

from chess_ai.ui.board_renderer import render_board_image
from chess_ai.ui.desktop_pygame import ChessPygameApp


def test_ui_play_undo_replay_and_status() -> None:
    app = ChessPygameApp(agent_id="level1", mode="human_vs_ai")
    try:
        # Đánh Fool's mate thủ công để kiểm tra san() và termination_reason()
        for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
            app._play_action(chess.Move.from_uci(uci))

        assert app.env.is_terminal()
        assert "Đen thắng" in app._status_text()
        assert "checkmate" in app._status_text()
        assert [r.san for r in app.records] == ["f3", "e5", "g4", "Qh4#"]
        # Kiểm tra nhận diện ô Vua bị chiếu (e1) và ô quân chiếu (h4)
        king_sq, checkers = app._check_squares()
        assert king_sq == chess.E1
        assert checkers == {chess.H4}

        # Kiểm tra Replay về nước 0 và quay lại cuối
        app._restore_index(0)
        assert app.replay_index == 0
        assert app._active_ai_agent() is None  # Không gọi AI khi đang xem Replay

        app._restore_index(4)
        assert app.replay_index == 4

        # Kiểm tra Undo
        app._undo()
        assert len(app.records) < 4

        # Kiểm tra cuộn và click chọn nước đi trong MOVE HISTORY (SAN)
        app._restore_index(len(app.records))
        for _ in range(18):
            legal = app.env.legal_actions()
            if not legal:
                break
            app._play_action(legal[0])
        total_rows = (len(app.records) + 1) // 2
        assert total_rows > 7
        assert app.move_history_scroll == total_rows - 7

        # Kéo thanh cuộn MOVE HISTORY lên đầu
        app._handle_click((1256, 480))
        assert app.move_history_scroll == 0

        # Click trực tiếp vào nước đi của Trắng và Đen ở dòng đầu tiên
        app._handle_click((1020, 485))
        assert app.replay_index == 1
        app._handle_click((1115, 485))
        assert app.replay_index == 2
    finally:
        app.executor.shutdown(wait=False, cancel_futures=True)


def test_ui_panel_click_and_mode_toggle() -> None:
    app = ChessPygameApp(agent_id="level3", mode="human_vs_ai")
    try:
        # Bấm nút Chế độ [M] ở hàng 1, cột 1 (0-indexed: row=1, col=1)
        bx = app.BTN_START_X + 1 * (app.BTN_W + app.BTN_GAP_X) + 10
        by = app.BTN_START_Y + 1 * (app.BTN_H + app.BTN_GAP_Y) + 10
        app._handle_panel_click(bx, by)
        assert app.mode == "ai_vs_ai"
        assert app._active_ai_agent() is app.white_agent

        # Kiểm tra nút Tạm dừng / Tiếp tục (nút giữa "||" / "▶" trong hàng Replay) ở chế độ AI vs AI
        import pygame
        app._handle_click((952 + 2 * 64 + 20, 685), pygame)
        assert app.paused is True
        assert app._active_ai_agent() is None
        app._handle_click((952 + 2 * 64 + 20, 685), pygame)
        assert app.paused is False
        assert app._active_ai_agent() is app.white_agent

        # Kiểm tra _handle_click với tham số (position, pygame) như trong run()
        import pygame
        app._handle_click((300, 100), pygame)

        # Kiểm tra thanh trượt (Time Limit & Workload) trên panel trái
        app._handle_click((240, 100), pygame)  # Kéo thanh trượt Time tới mức cuối
        assert app.time_limit == app.TIME_STEPS[-1]
        assert app.max_workload is None

        app._handle_click((180, 150), pygame)  # Click thanh trượt Workload
        assert app.time_limit is None
        assert app.max_workload in app.WORKLOAD_STEPS

        # Kiểm tra Modal Ván mới: chọn hai bên bằng Hộp thoại trượt (Scrollable Dropdown)
        app._new_game()
        assert app.modal_open is True
        # Click mở hộp thoại trượt bên TRẮNG (mx=340, my=115, box_x=mx+24, box_y=my+88)
        app._handle_click((340 + 50, 115 + 100), pygame)
        assert app.modal_dropdown_open == "white"
        # Chọn mục thứ 3 trong danh sách thả xuống ("level2")
        app.modal_dropdown_scroll = 0
        app._handle_click((340 + 50, 115 + 132 + 2 * 34 + 10), pygame)
        assert app.modal_dropdown_open is None
        assert app.modal_white_side == "level2"

        # Click mở hộp thoại trượt bên ĐEN (box_x=mx+316, box_y=my+88)
        app._handle_click((340 + 350, 115 + 100), pygame)
        assert app.modal_dropdown_open == "black"
        # Chọn mục đầu tiên trong danh sách thả xuống ("human")
        app.modal_dropdown_scroll = 0
        app._handle_click((340 + 350, 115 + 132 + 0 * 34 + 10), pygame)
        assert app.modal_dropdown_open is None
        assert app.modal_black_side == "human"

        # Bấm Bắt đầu ván đấu (mx=340..540, my+426..470)
        app._handle_click((340 + 400, 115 + 445), pygame)
        assert app.modal_open is False
        assert app.game_mode == "human_ai"
        assert app.player_color == "black"
        assert app.white_agent is not None

        # Kiểm tra hộp thoại Kết thúc ván đấu khi đầu hàng và nút Xem bàn cờ
        app._resign()
        assert app._is_game_over() is True
        assert app.game_over_dismissed is False
        pygame.init()
        surface = pygame.Surface(app.WINDOW_SIZE)
        app._draw(surface, pygame)  # Đảm bảo vẽ banner kết thúc ván không lỗi
        # Click nút "Xem bàn cờ" trên hộp thoại kết thúc ván
        board_x = app.LEFT_WIDTH + (app.ARENA_WIDTH - app.BOARD_SIZE) // 2
        board_y = app.TAB_HEIGHT + 48
        cx = board_x + app.BOARD_SIZE // 2
        cy = board_y + app.BOARD_SIZE // 2
        app._handle_click((cx - 210 + 50, cy - 125 + 195), pygame)
        assert app.game_over_dismissed is True

        # Kiểm tra chuyển sang Tab 2 (Nghiên cứu & Thực nghiệm đã mở khóa) và vẽ không lỗi
        app._handle_click((450, 20), pygame)
        assert app.active_tab == "lab"
        app._draw(surface, pygame)
        # Quay lại Tab 1 (Đấu trường) và kiểm tra thêm khóa bảo vệ nếu bật lab_tab_locked
        app._handle_click((120, 20), pygame)
        assert app.active_tab == "play"
        app.lab_tab_locked = True
        app._handle_click((450, 20), pygame)
        assert app.active_tab == "play"
        assert "tạm khóa" in app.message
        app.lab_tab_locked = False
        app._draw(surface, pygame)
    finally:
        app.executor.shutdown(wait=False, cancel_futures=True)


def test_board_renderer_headless() -> None:
    board = chess.Board()
    img = render_board_image(
        board,
        move=chess.Move.from_uci("e2e4"),
        highlight_squares=(chess.D4, chess.D5, chess.E4, chess.E5),
        board_size=256,
    )
    assert img.shape == (256, 256, 3)
    assert img.dtype.name == "uint8"


def test_analysis_tab_workflow() -> None:
    from pathlib import Path
    import pygame

    app = ChessPygameApp(agent_id="level2", mode="human_vs_ai")
    try:
        # 1. Đánh thử vài nước ở Tab Play
        for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
            app._play_action(chess.Move.from_uci(uci))
        assert len(app.records) == 4

        # 2. Click mở Tab Analysis (x: 220..430, y: 6..38)
        app._handle_click((300, 20), pygame)
        assert app.active_tab == "analysis"
        assert app.analysis_source_mode == "play"
        assert len(app.analysis_records) == 4
        # Đảm bảo toàn bộ 4 nước đi được đánh giá chất lượng ngay khi mở Tab Analysis
        assert len(app.analysis_move_grades) == 4
        assert set(app.analysis_move_grades.keys()) == {1, 2, 3, 4}

        # 3. Nhảy về nước đi số 2 và gọi đánh giá trực tiếp bằng Level2
        app._set_analysis_index(2, auto_run=False)
        fen = str(app.analysis_env.render("fen"))
        res = app._evaluate_position_with_agent(
            fen=fen,
            agent_id="level2",
            budget_mode="workload",
            time_limit=0.5,
            workload=100,
            played_move_action=app.analysis_records[2].action,
        )
        assert res["best_move"] is not None
        assert "played_grade" in res
        app.analysis_cache[app._current_analysis_cache_key(fen)] = res

        # 4. Thử đi 1 nước giả định (What-If) trên bàn cờ Analysis rồi khôi phục mạch ván gốc
        app._play_what_if_move_on_analysis_board(chess.Move.from_uci("f1c4"))
        assert app.analysis_is_what_if is True
        assert app.analysis_records[-1].san == "Bc4"
        app._restore_original_analysis_line()
        assert app.analysis_is_what_if is False
        assert len(app.analysis_records) == 4

        # 5. Kiểm tra nạp tệp chuẩn PGN và EPD vào Tab Analysis
        pgn_sample = Path("tests/fixtures/sample_games.pgn")
        if pgn_sample.exists():
            ok = app._load_analysis_from_file(pgn_sample)
            assert ok is True
            assert app.analysis_source_mode == "upload"
            assert len(app.analysis_loaded_games) >= 1

        epd_sample = Path("resources/benchmark_positions.epd")
        if epd_sample.exists():
            ok_epd = app._load_analysis_from_file(epd_sample)
            assert ok_epd is True
            assert len(app.analysis_loaded_games) >= 10

        # 6. Đảm bảo hàm vẽ giao diện Tab Analysis (cả chế độ single và multi) không phát sinh lỗi
        pygame.init()
        surface = pygame.Surface(app.WINDOW_SIZE)
        app.analysis_right_view = "single"
        app._draw(surface, pygame)
        app.analysis_right_view = "multi"
        app._draw(surface, pygame)
    finally:
        app.executor.shutdown(wait=False, cancel_futures=True)


def test_thinking_submode_and_reasoning_tracer_all_families() -> None:
    import pygame
    from chess_ai.ui.reasoning_tracer import generate_reasoning_trace

    app = ChessPygameApp(agent_id="level2", mode="human_vs_ai")
    try:
        pygame.init()
        surface = pygame.Surface(app.WINDOW_SIZE)

        # Mở Tab Analysis và chuyển sang Sub-mode "Mô phỏng tư duy AI"
        app._handle_click((300, 20), pygame)
        assert app.active_tab == "analysis"
        assert app.analysis_submode == "review"

        # Click nút "Mô phỏng tư duy AI [T]" ở đáy cột trái (x: 12..258, y: 686..722)
        app._handle_click((120, 700), pygame)
        assert app.analysis_submode == "thinking"

        # Kiểm tra bộ sinh vết tư duy và hàm vẽ chuyên biệt cho toàn bộ 5 họ thuật toán
        test_fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"
        expected_families = [
            ("level1", "random"),
            ("level2", "heuristic"),
            ("level3", "alphabeta"),
            ("level4", "mcts"),
            ("level5", "neural"),
            ("level7", "mcts"),
            ("level8", "mcts"),
        ]
        for aid, fam in expected_families:
            ag = app._get_analysis_agent(aid)
            trace = generate_reasoning_trace(fen=test_fen, agent_id=aid, agent=ag)
            assert trace.family == fam
            assert len(trace.steps) >= 2
            assert trace.best_move_uci != "-"

            # Gắn vào UI và vẽ ở bước đầu + bước cuối để chắc chắn không lỗi đồ họa
            app.analysis_agent_id = aid
            app.thinking_trace = trace
            app.thinking_step_idx = 0
            app._draw(surface, pygame)
            app.thinking_step_idx = len(trace.steps) - 1
            app._draw(surface, pygame)

        # Kiểm tra phím mũi tên chuyển bước và nút quay về "Phân tích ván đấu"
        app.thinking_step_idx = 0
        app._handle_key(pygame.K_RIGHT, pygame)
        assert app.thinking_step_idx == 1
        app._handle_click((80, 68), pygame)
        assert app.analysis_submode == "review"
    finally:
        app.executor.shutdown(wait=False, cancel_futures=True)


def test_analysis_export_custom_save_location(tmp_path, monkeypatch) -> None:
    app = ChessPygameApp(agent_id="level2", mode="human_vs_ai")
    try:
        for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
            app._play_action(chess.Move.from_uci(uci))
        app._sync_analysis_from_play()

        # 1. Người dùng hủy hộp thoại lưu file -> không ghi tệp nào
        monkeypatch.setattr(app, "_browse_save_file", lambda **kwargs: None)
        assert app._export_analysis_to_pgn() is None
        assert "hủy" in app.analysis_status.lower()

        # 2. Chọn lưu ra thư mục tùy chọn dưới 3 định dạng chuẩn PGN, FEN, JSONL
        for ext in (".pgn", ".fen", ".jsonl"):
            out_file = tmp_path / "custom_dir" / f"my_game{ext}"
            monkeypatch.setattr(app, "_browse_save_file", lambda _p=out_file, **kwargs: _p)
            saved = app._export_analysis_to_pgn()
            assert saved == out_file
            assert out_file.exists()
            assert out_file.read_text(encoding="utf-8").strip() != ""
    finally:
        app.executor.shutdown(wait=False, cancel_futures=True)


def test_single_source_of_truth_analysis_and_thinking_consistency() -> None:
    """Đảm bảo 100% nước đi ở Tab Analysis và chế độ Mô phỏng tư duy là cùng 1 lượt chạy, không chạy lại."""
    app = ChessPygameApp(agent_id="level3", mode="human_vs_ai")
    try:
        test_fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"
        app._load_analysis_game_entry(
            {"title": "Italian Test", "initial_fen": test_fen, "moves": [], "headers": {}}
        )
        app.analysis_budget_mode = "workload"
        app.analysis_workload = 40

        for aid in ("level1", "level2", "level3", "level4", "level5", "level7", "level8"):
            app.analysis_agent_id = aid
            res = app._evaluate_position_with_agent(
                fen=test_fen,
                agent_id=aid,
                budget_mode="workload",
                time_limit=1.0,
                workload=40,
                collect_trace=True,
            )
            trace = res["reasoning_trace"]
            assert trace is not None
            # Nước đi ở Tab Analysis và ở Mô phỏng tư duy phải trùng khớp tuyệt đối
            assert res["best_uci"] == trace.best_move_uci
            assert res["best_san"] == trace.best_move_san
            assert len(trace.steps) >= 2

            # Lưu vào cache chung rồi mở chế độ Mô phỏng -> phải dùng ngay trace có sẵn, không submit job mới
            key = app._current_analysis_cache_key(test_fen, aid)
            app._put_analysis_cache(key, res)
            app.thinking_future = None
            app._enter_thinking_submode()
            assert app.thinking_trace is trace
            assert app.thinking_future is None
    finally:
        app.executor.shutdown(wait=False, cancel_futures=True)
        app.analysis_executor.shutdown(wait=False, cancel_futures=True)


def test_five_critical_analysis_fixes() -> None:
    """Kiểm thử toàn bộ 5 lỗi quan trọng vừa sửa trong Tab Analysis."""
    import pygame

    app = ChessPygameApp(agent_id="level3", mode="human_vs_ai")
    try:
        for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
            app._play_action(chess.Move.from_uci(uci))

        app._handle_click((300, 20), pygame)
        assert app.active_tab == "analysis"

        # Fix 1 & Fix 5: Tại nước cuối ván (ply=4, Qh4#), vẫn có đánh giá cho chính nước cuối và tách Trắng/Đen
        app._set_analysis_index(len(app.analysis_records), auto_run=False)
        last_grade = app.analysis_move_grades.get(app.analysis_index)
        assert last_grade is not None
        assert last_grade["played_san"] == "Qh4#"
        assert last_grade["mover_is_white"] is False
        assert app.analysis_move_grades[1]["mover_is_white"] is True
        assert app.analysis_move_grades[2]["mover_is_white"] is False

        # Fix 3: Executor tách biệt khỏi Tab Play + LRU cache cap hoạt động đúng
        assert app.analysis_executor is not app.executor
        app._analysis_cache_max = 3
        for i in range(5):
            app._put_analysis_cache((f"fen_{i}", "level2", "workload", 100.0), {"idx": i})
        assert len(app.analysis_cache) == 3
        assert ("fen_0", "level2", "workload", 100.0) not in app.analysis_cache
        assert ("fen_4", "level2", "workload", 100.0) in app.analysis_cache

        # Fix 4: Hitbox bảng Hội đồng AI chính xác ở cả dòng 0 và dòng 5 (step 46px từ y=124)
        fen = str(app.analysis_env.render("fen"))
        council_ids = ["level2", "level3", "level4", "level5", "level7", "level8"]
        app.analysis_multi_results[fen] = [
            {
                "agent_id": aid,
                "agent_name": aid,
                "best_san": "e4",
                "display_eval": "+0.10",
                "depth": 3,
                "nodes": 100,
                "simulations": 40,
                "top_policy_prob": 0.42,
                "latency_ms": 12.0,
            }
            for aid in council_ids
        ]
        app.analysis_auto_analyze = False
        app.analysis_right_view = "multi"
        # Click chính giữa dòng thứ 5 (index=4 -> level7: ry = 124 + 4*46 = 308..348)
        app._handle_click((1050, 124 + 4 * 46 + 15), pygame)
        assert app.analysis_agent_id == "level7"
        assert app.analysis_right_view == "single"

        # Click chính giữa dòng thứ 6 (index=5 -> level8: ry = 124 + 5*46 = 354..394)
        app.analysis_right_view = "multi"
        app._handle_click((1050, 124 + 5 * 46 + 15), pygame)
        assert app.analysis_agent_id == "level8"

        # Xác nhận vẽ giao diện mới (bảng Trắng/Đen + Accuracy % + Hội đồng AI) không lỗi
        pygame.init()
        surface = pygame.Surface(app.WINDOW_SIZE)
        app.analysis_right_view = "single"
        app._draw(surface, pygame)
        app.analysis_right_view = "multi"
        app._draw(surface, pygame)
    finally:
        app.executor.shutdown(wait=False, cancel_futures=True)
        app.analysis_executor.shutdown(wait=False, cancel_futures=True)


def test_thinking_animation_modes_in_settings() -> None:
    import pygame
    from chess_ai.ui.reasoning_tracer import generate_reasoning_trace

    app = ChessPygameApp(agent_id="level2", mode="human_vs_ai")
    try:
        # 1. Mặc định là chế độ Cơ bản ("standard") tối ưu cho máy yếu
        assert app.thinking_anim_mode == "standard"

        pygame.init()
        surface = pygame.Surface(app.WINDOW_SIZE)

        # 2. Mở Cài đặt -> chọn tab "Mô phỏng AI" (modal tại mx=300, my=85)
        app.settings_open = True
        app._handle_settings_click(300 + 540, 85 + 70, pygame)
        assert app.settings_tab == "simulation"
        app._draw(surface, pygame)

        # 3. Click chọn thẻ "Nâng cao" (ly: 294..442)
        app._handle_settings_click(300 + 200, 85 + 340, pygame)
        assert app.thinking_anim_mode == "cinematic"

        # 4. Click chọn lại thẻ "Cơ bản" (ly: 132..280)
        app._handle_settings_click(300 + 200, 85 + 180, pygame)
        assert app.thinking_anim_mode == "standard"

        # 5. Chọn Nâng cao rồi bấm nút "Mặc định" (lx: 24..164, ly: 524..560) -> khôi phục "standard"
        app._handle_settings_click(300 + 200, 85 + 340, pygame)
        assert app.thinking_anim_mode == "cinematic"
        app._handle_settings_click(300 + 80, 85 + 540, pygame)
        assert app.thinking_anim_mode == "standard"
        app.settings_open = False

        # 6. Render cả 2 chế độ (standard & cinematic) trên các họ thuật toán chính không lỗi
        app.active_tab = "analysis"
        app.analysis_submode = "thinking"
        fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"
        for aid in ("level1", "level2", "level3", "level5", "level8"):
            tr = generate_reasoning_trace(fen=fen, agent_id=aid, agent=app._get_analysis_agent(aid))
            app.analysis_agent_id = aid
            app.thinking_trace = tr
            app.thinking_step_idx = len(tr.steps) - 1
            for mode in ("standard", "cinematic"):
                app.thinking_anim_mode = mode
                app._draw(surface, pygame)
    finally:
        app.executor.shutdown(wait=False, cancel_futures=True)
        app.analysis_executor.shutdown(wait=False, cancel_futures=True)


def test_reasoning_trace_algorithmic_fidelity_and_signs() -> None:
    from chess_ai.agents.registry import create_agent
    from chess_ai.core.chess_env import ChessEnv
    from chess_ai.ui.reasoning_tracer import run_agent_analysis_with_trace

    black_winning_fen = "r3k2r/ppp2ppp/2n5/3q4/3P4/8/PPP2PPP/RNB2RK1 b kq - 0 12"

    # 1. Đối chiếu Single-Source-of-Truth: nước đi & eval của trace khớp 100% agent thật
    for aid, wl in (("level2", 200), ("level3", 1500), ("level5", 200), ("level7", 30)):
        ag_direct = create_agent(aid)
        ag_trace = create_agent(aid)
        direct_mv = ag_direct.select_move(ChessEnv(black_winning_fen), time_limit=None, max_workload=wl)
        tr_mv, tr_stats, _, trace = run_agent_analysis_with_trace(
            fen=black_winning_fen,
            agent_id=aid,
            agent=ag_trace,
            time_limit=None,
            max_workload=wl,
            collect_trace=True,
        )
        assert tr_mv == direct_mv
        assert trace is not None and trace.best_move_uci == direct_mv.uci()

        # 2. Level 3 khi Đen đi (MIN theo hệ quy chiếu Trắng): fail-low phải mang dấu ">=" (không được "<=")
        if aid == "level3":
            last_payload = trace.steps[-1].payload
            assert last_payload.get("turn_is_white") is False
            for nd in last_payload.get("tree_nodes", []):
                assert not str(nd.get("score_str", "")).startswith("<=")

        # 3. Level 7 MCTS khi Đen thắng áp đảo: cả Q tầng 1, Q nút cháu tầng 2 và Leaf V đều cùng dấu dương (góc nhìn Đen)
        if aid == "level7":
            last_snap = trace.steps[-1].payload.get("tree_snapshot", [])
            assert last_snap and last_snap[0]["q_value"] > 0.2
            for g in last_snap[0].get("children", []):
                if g["visits"] > 0:
                    assert g["q_value"] > 0.0
            for st in trace.steps:
                if st.phase in ("SELECTION", "EXPANSION", "BACKPROP") and st.payload.get("active_path"):
                    assert st.payload["leaf_value"] > 0.0
                    break
