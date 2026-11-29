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
