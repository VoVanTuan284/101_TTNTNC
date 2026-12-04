"""Desktop Pygame interface for chess play, analysis and replay."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import pygame
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional

from chess_ai.agents.registry import (
    AGENT_SPEC_REGISTRY,
    create_agent,
    list_full_board_agents,
)
from chess_ai.core.chess_env import ChessEnv


@dataclass(frozen=True)
class MoveRecord:
    action: Any
    san: str
    snapshot: ChessEnv
    elapsed: float


@dataclass
class _Clock:
    seconds: float
    increment: float = 0.0

    def tick(self, elapsed: float) -> None:
        self.seconds = max(0.0, self.seconds - elapsed)

    def add_increment(self) -> None:
        self.seconds += self.increment


class ChessPygameApp:
    """Desktop Pygame application following ChessEnv and agent contracts."""

    WINDOW_SIZE = (1280, 760)
    TAB_HEIGHT = 44
    LEFT_WIDTH = 270
    ARENA_WIDTH = 670
    RIGHT_WIDTH = 340
    BOARD_SIZE = 544
    LIGHT = (238, 238, 210)
    DARK = (118, 150, 86)
    BG = (15, 19, 28)
    TAB_BAR = (11, 15, 23)
    TAB_INACTIVE = (14, 19, 28)
    SIDEBAR = (20, 25, 36)
    LAB_BG = (16, 21, 30)
    CARD_DARK = (15, 21, 31)
    CLOCK_BG = (10, 15, 23)
    SELECTED_BG = (34, 67, 112)
    ACCENT_TEXT = (10, 22, 38)
    ROW_ALT = (18, 24, 35)
    PANEL = (24, 30, 42)
    PANEL_2 = (33, 42, 56)
    PANEL_3 = (42, 54, 72)
    BORDER = (60, 72, 92)
    BORDER_STRONG = (76, 92, 116)
    SURFACE = (28, 35, 48)
    SURFACE_HOVER = (38, 48, 64)
    TEXT = (235, 239, 244)
    MUTED = (165, 174, 188)
    ACCENT = (86, 166, 255)
    GREEN = (74, 222, 128)
    ORANGE = (245, 158, 11)
    HIGHLIGHT = (246, 210, 82)
    LAST_MOVE = (186, 203, 68)

    UI_THEMES = {
        "dark": {
            "BG": (15, 19, 28),
            "TAB_BAR": (11, 15, 23),
            "TAB_INACTIVE": (14, 19, 28),
            "SIDEBAR": (20, 25, 36),
            "LAB_BG": (16, 21, 30),
            "CARD_DARK": (15, 21, 31),
            "CLOCK_BG": (10, 15, 23),
            "SELECTED_BG": (34, 67, 112),
            "ACCENT_TEXT": (10, 22, 38),
            "ROW_ALT": (18, 24, 35),
            "PANEL": (24, 30, 42),
            "PANEL_2": (33, 42, 56),
            "PANEL_3": (42, 54, 72),
            "BORDER": (60, 72, 92),
            "BORDER_STRONG": (76, 92, 116),
            "SURFACE": (28, 35, 48),
            "SURFACE_HOVER": (38, 48, 64),
            "TEXT": (235, 239, 244),
            "MUTED": (165, 174, 188),
            "ACCENT": (86, 166, 255),
            "GREEN": (74, 222, 128),
            "ORANGE": (245, 158, 11),
        },
        "light": {
            "BG": (243, 245, 249),
            "TAB_BAR": (232, 236, 243),
            "TAB_INACTIVE": (225, 230, 238),
            "SIDEBAR": (237, 240, 246),
            "LAB_BG": (243, 245, 249),
            "CARD_DARK": (232, 236, 244),
            "CLOCK_BG": (224, 229, 238),
            "SELECTED_BG": (219, 233, 252),
            "ACCENT_TEXT": (255, 255, 255),
            "ROW_ALT": (245, 247, 251),
            "PANEL": (252, 253, 255),
            "PANEL_2": (235, 239, 246),
            "PANEL_3": (222, 228, 238),
            "BORDER": (190, 200, 216),
            "BORDER_STRONG": (152, 166, 188),
            "SURFACE": (255, 255, 255),
            "SURFACE_HOVER": (240, 245, 253),
            "TEXT": (18, 24, 36),
            "MUTED": (68, 79, 98),
            "ACCENT": (45, 108, 210),
            "GREEN": (21, 128, 61),
            "ORANGE": (180, 83, 9),
        },
    }

    ACCENT_THEMES = [
        ("blue", "Xanh Dương", (86, 166, 255), (45, 108, 210)),
        ("teal", "Ngọc Lam", (45, 212, 191), (13, 148, 136)),
        ("purple", "Tím", (167, 139, 250), (109, 40, 217)),
        ("emerald", "Xanh Lá", (74, 222, 128), (21, 128, 61)),
        ("amber", "Cam Ấm", (251, 191, 36), (180, 83, 9)),
        ("rose", "San Hô", (251, 113, 133), (190, 18, 60)),
    ]

    BOARD_THEMES = [
        ("classic_green", "Xanh Cổ Điển", (238, 238, 210), (118, 150, 86)),
        ("wood", "Gỗ Ấm", (240, 217, 181), (181, 136, 99)),
        ("slate_blue", "Xanh Xám", (222, 227, 230), (140, 162, 173)),
        ("purple", "Tím Hiện Đại", (235, 230, 245), (132, 118, 186)),
        ("emerald", "Ngọc Bích", (234, 242, 234), (82, 138, 108)),
        ("walnut", "Óc Chó", (226, 209, 179), (138, 103, 74)),
    ]

    BTN_COLS = 2
    BTN_W = 165
    BTN_H = 34
    BTN_GAP_X = 10
    BTN_GAP_Y = 6
    BTN_START_X = BOARD_SIZE + 10
    BTN_START_Y = 10

    TIME_STEPS = [0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 10.0]
    WORKLOAD_STEPS = [100, 200, 400, 800, 1200, 1600, 2500, 4000, 6000]

    def __init__(
        self,
        player_color: str = "white",
        agent_id: str = "level3",
        white_agent_id: str = "level2",
        mode: str = "human_vs_ai",
        time_limit: Optional[float] = 1.0,
        max_workload: Optional[int] = None,
        piece_set: str = "cburnett",
    ) -> None:
        self.player_color = player_color
        self.agent_id = agent_id
        self.white_agent_id = white_agent_id
        self.mode = mode  # "human_vs_ai" hoặc "ai_vs_ai"
        self.time_limit = time_limit
        self.max_workload = max_workload
        self.piece_set = piece_set

        self.env = ChessEnv()
        self.white_agent = create_agent(agent_id)
        self.black_agent = create_agent(agent_id)
        self.agent = self.black_agent if player_color == "white" else self.white_agent
        self.records: list[MoveRecord] = []
        self.replay_index = 0
        self.move_history_scroll = 0
        self.selected_square: Optional[int] = None
        self.message = "Lượt Trắng"
        self.ai_future: Optional[Future[Any]] = None
        self.ai_agent: Optional[Any] = None
        self.ai_started = 0.0
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.flipped = False
        mode_map = {
            "human_vs_ai": "human_ai",
            "ai_vs_ai": "ai_ai",
            "human_vs_human": "human_human",
        }
        self.game_mode = mode_map.get(mode, mode)
        self.white_clock = _Clock(600.0)
        self.black_clock = _Clock(600.0)
        self.clock_running = True
        self.last_clock_tick = time.perf_counter()
        self.fullscreen = False
        self.modal_open = False
        self.modal_mode = self.game_mode
        self.modal_human_color = "white"
        if self.game_mode == "human_human":
            self.modal_white_side = "human"
            self.modal_black_side = "human"
        elif self.game_mode == "ai_ai":
            self.modal_white_side = white_agent_id if white_agent_id in list_full_board_agents() else "level2"
            self.modal_black_side = agent_id if agent_id in list_full_board_agents() else "level3"
        else:
            if player_color == "white":
                self.modal_white_side = "human"
                self.modal_black_side = agent_id if agent_id in list_full_board_agents() else "level3"
            else:
                self.modal_white_side = agent_id if agent_id in list_full_board_agents() else "level3"
                self.modal_black_side = "human"
        self.modal_white_agent = self.modal_white_side if self.modal_white_side != "human" else "level2"
        self.modal_black_agent = self.modal_black_side if self.modal_black_side != "human" else "level3"
        self.modal_budget = "time" if time_limit is not None else "workload"
        self.modal_time = float(time_limit if time_limit is not None else 1.0)
        self.modal_workload = int(max_workload if max_workload is not None else 400)
        self.modal_base = 600.0
        self.modal_increment = 0.0
        self.active_tab = "play"
        self.lab_tab_locked = False
        self.promotion_pending: Optional[Any] = None
        self.piece_images: dict[str, Any] = {}
        self.resign_result: Optional[float] = None
        self.resign_reason: Optional[str] = None
        self.draw_offer_pending = False
        self.game_over_dismissed = False
        self.game_over_shown_at = 0.0
        self.dragging_slider: Optional[str] = None
        self.paused = False
        self.modal_dropdown_open: Optional[str] = None
        self.modal_dropdown_scroll = 0

        self.lab_view = "arena"
        self.lab_running = False
        self.lab_progress = 0.0
        self.lab_message = "Sẵn sàng"
        self.lab_scenario = "arena"
        self.lab_agents = list_full_board_agents()
        self.lab_agent_a = "level3" if "level3" in self.lab_agents else self.lab_agents[0]
        self.lab_agent_b = "level2" if "level2" in self.lab_agents else self.lab_agents[-1]
        self.lab_dropdown_open: Optional[str] = None
        self.lab_dropdown_scroll = 0
        self.lab_num_games = 20
        self.lab_budget_mode = "workload"
        self.lab_time_limit = 1.0
        self.lab_workload = 400
        self.lab_workers = 1
        self.lab_ab1_positions = 10
        self.lab_ab1_depth = 3
        self.lab_ab1_skip_minimax = True
        self.lab_ab2_openings = 5
        self.lab_ab2_Preset = "fast"
        self.lab_rl_episodes = 500
        self.lab_rl_reinforce = 200
        self.lab_results: dict[str, Any] = {}
        self.lab_logs: list[str] = [
            "[Ready] Chọn kịch bản thí nghiệm, thiết lập tham số bên trái và bấm 'Chạy thực nghiệm'.",
            "[Tip] Bấm 'Nạp kết quả có sẵn' để xem ngay dữ liệu & biểu đồ từ thư mục results/.",
        ]
        self.lab_figure_cache: dict[str, Any] = {}
        self.lab_selected_figure_idx = 0
        self.lab_figures_dir = Path("results/ui_sandbox/figures")
        self.lab_stop_event = threading.Event()
        self.lab_live_games: list[dict[str, Any]] = []
        self.lab_games_scroll = 0
        self.lab_live_lock = threading.Lock()
        self._mini_piece_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._mini_board_cache: dict[tuple[Any, ...], Any] = {}
        self._icon_cache: dict[tuple[str, int, tuple[int, int, int]], Any] = {}
        self._font_cache: dict[tuple[str, int, bool], Any] = {}
        self._thinking_board_overlay: Optional[Any] = None
        self.thinking_anim_mode = "standard"  # "standard" (Cơ bản, mặc định) | "cinematic" (Nâng cao)
        self.ui_theme = "dark"
        self.accent_theme = "blue"
        self.board_theme = "classic_green"
        self.settings_open = False
        self.settings_tab = "appearance"
        self.settings_piece_scroll = 0
        default_bg = self._default_background_path()
        self.bg_image_path: Optional[str] = str(default_bg) if default_bg is not None else None
        self.bg_image_surface: Optional[Any] = None
        self.bg_image_scroll = 0
        self.music_path: Optional[str] = None
        self.music_scroll = 0
        self.sfx_volume = 0.8
        self.music_volume = 0.15
        self.mouse_pos: tuple[int, int] = (-1, -1)
        self.sound_enabled = True
        self.sound_pack = "standard"
        self._sound_cache: dict[tuple[str, str], Any] = {}
        self._mixer_ready: Optional[bool] = None
        self._piece_preview_cache: dict[str, Any] = {}
        self.available_piece_sets = self._discover_piece_sets()
        self._init_analysis_state()
        self._apply_theme("dark")
        self._apply_board_theme("classic_green")
        self._load_existing_lab_results()

    def run(self) -> None:
        import pygame

        pygame.init()
        screen = pygame.display.set_mode(self.WINDOW_SIZE, pygame.RESIZABLE)
        pygame.display.set_caption("Chess AI - Play & Telemetry")
        canvas = pygame.Surface(self.WINDOW_SIZE)
        clock = pygame.time.Clock()
        self._load_piece_images(pygame)
        self._preload_sounds()
        running = True
        try:
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        position = self._fit_window_position(event.pos, screen, pygame)
                        self._handle_click(position, pygame)
                    elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                        self.dragging_slider = None
                    elif event.type == pygame.MOUSEWHEEL and self.settings_open:
                        if self.settings_tab == "board":
                            total_rows = (len(self.available_piece_sets) + 1) // 2
                            max_scroll = max(0, total_rows - 4)
                            self.settings_piece_scroll = max(0, min(max_scroll, self.settings_piece_scroll - event.y))
                        elif self.settings_tab == "appearance":
                            max_scroll = max(0, len(self._list_background_images()) - 4)
                            self.bg_image_scroll = max(0, min(max_scroll, self.bg_image_scroll - event.y))
                        elif self.settings_tab == "audio":
                            max_scroll = max(0, len(self._list_music_files()) - 4)
                            self.music_scroll = max(0, min(max_scroll, self.music_scroll - event.y))
                    elif event.type == pygame.MOUSEWHEEL and self.modal_open and self.modal_dropdown_open is not None:
                        max_scroll = max(0, (1 + len(list_full_board_agents())) - 5)
                        self.modal_dropdown_scroll = max(0, min(max_scroll, self.modal_dropdown_scroll - event.y))
                    elif event.type == pygame.MOUSEWHEEL and self.active_tab == "lab" and self.lab_dropdown_open is not None:
                        max_scroll = max(0, len(self.lab_agents) - 5)
                        self.lab_dropdown_scroll = max(0, min(max_scroll, self.lab_dropdown_scroll - event.y))
                    elif event.type == pygame.MOUSEWHEEL and self.active_tab == "lab" and self.lab_view == "arena" and self.lab_live_games:
                        total_rows = (len(self.lab_live_games) + 2) // 3
                        max_scroll = max(0, total_rows - 2)
                        self.lab_games_scroll = max(0, min(max_scroll, self.lab_games_scroll - event.y))
                    elif event.type == pygame.MOUSEWHEEL and self.active_tab == "play" and not self.modal_open and not self.settings_open:
                        mx, my = self.mouse_pos
                        if (mx < 0 or (952 <= mx <= 1268 and 468 <= my <= 652)) and self.records:
                            total_rows = (len(self.records) + 1) // 2
                            max_scroll = max(0, total_rows - 7)
                            self.move_history_scroll = max(0, min(max_scroll, self.move_history_scroll - event.y))
                    elif event.type == pygame.MOUSEWHEEL and self.active_tab == "analysis" and not self.modal_open and not self.settings_open:
                        self._handle_analysis_mousewheel(event.y)
                    elif event.type == pygame.MOUSEMOTION:
                        self.mouse_pos = self._fit_window_position(event.pos, screen, pygame)
                        if self.dragging_slider is not None:
                            if pygame.mouse.get_pressed()[0]:
                                self._update_slider_from_mouse(self.mouse_pos[0], self.mouse_pos[1])
                            else:
                                self.dragging_slider = None
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_F11 or (
                            event.key == pygame.K_RETURN
                            and pygame.key.get_mods() & pygame.KMOD_ALT
                        ):
                            screen = self._toggle_fullscreen(pygame)
                        elif event.key == pygame.K_ESCAPE and self.fullscreen:
                            screen = self._leave_fullscreen(pygame)
                        else:
                            running = self._handle_key(event.key, pygame) and running
                    elif hasattr(pygame, "WINDOWMAXIMIZED") and event.type == pygame.WINDOWMAXIMIZED:
                        screen = self._enter_fullscreen(pygame)
                    elif hasattr(pygame, "WINDOWRESTORED") and event.type == pygame.WINDOWRESTORED:
                        if self.fullscreen:
                            screen = self._leave_fullscreen(pygame)
                self._tick_clocks()
                self._poll_ai()
                self._poll_analysis()
                if screen.get_width() > 4 and screen.get_height() > 4:
                    self._draw(canvas, pygame)
                    screen.fill((0, 0, 0))
                    fitted = self._fit_surface(canvas, screen)
                    screen.blit(fitted, fitted.get_rect(center=screen.get_rect().center))
                    pygame.display.flip()
                clock.tick(60)
        finally:
            self.analysis_scan_stop.set()
            self.executor.shutdown(wait=False, cancel_futures=True)
            if hasattr(self, "analysis_executor"):
                self.analysis_executor.shutdown(wait=False, cancel_futures=True)
            import pygame as pg
            pg.quit()

    def _load_piece_images(self, pygame: Any) -> None:
        self.piece_images.clear()
        piece_dir = (
            Path(__file__).resolve().parent
            / "assets"
            / "piece"
            / self.piece_set
        )
        names = {
            "K": "wK", "Q": "wQ", "R": "wR", "B": "wB", "N": "wN", "P": "wP",
            "k": "bK", "q": "bQ", "r": "bR", "b": "bB", "n": "bN", "p": "bP",
        }
        has_display = pygame.display.get_surface() is not None
        for symbol, filename in names.items():
            for suffix in (".png", ".svg"):
                path = piece_dir / f"{filename}{suffix}"
                if path.exists():
                    try:
                        image = pygame.image.load(str(path))
                        if has_display:
                            image = image.convert_alpha()
                        self.piece_images[symbol] = pygame.transform.smoothscale(
                            image, (60, 60)
                        )
                        break
                    except Exception:
                        continue

    _PRELOAD_SOUNDS = (
        "Move",
        "Capture",
        "Check",
        "OutOfBound",
        "GenericNotify",
        "Victory",
        "Defeat",
        "Draw",
    )

    def _ensure_mixer(self) -> bool:
        try:
            if not pygame.get_init():
                return False
            if self._mixer_ready is None:
                if not pygame.mixer.get_init():
                    pygame.mixer.init()
                self._mixer_ready = bool(pygame.mixer.get_init())
        except Exception:
            self._mixer_ready = False
        return bool(self._mixer_ready)

    def _load_sound(self, name: str) -> Any:
        key = (self.sound_pack, name)
        if key in self._sound_cache:
            return self._sound_cache[key]

        sound_root = Path(__file__).resolve().parent / "assets" / "sound"
        candidates: list[Path] = [
            sound_root / self.sound_pack / f"{name}.mp3",
        ]
        if name == "OutOfBound":
            candidates.append(sound_root / self.sound_pack / "Error.mp3")
        # Fallback sang bộ piano nếu file ở bộ standard là symlink chưa checkout hoặc lỗi định dạng
        for fallback_pack in ("piano", "standard"):
            if fallback_pack != self.sound_pack:
                candidates.append(sound_root / fallback_pack / f"{name}.mp3")

        snd = None
        for path in candidates:
            if not path.exists():
                continue
            try:
                if path.stat().st_size < 256:
                    target = path.read_text(encoding="utf-8", errors="ignore").strip()
                    resolved = (path.parent / target).resolve()
                    if resolved.exists() and resolved.is_file() and resolved.stat().st_size >= 256 and "Silence" not in resolved.name:
                        path = resolved
                    else:
                        continue
                snd = pygame.mixer.Sound(str(path))
                break
            except Exception:
                continue

        self._sound_cache[key] = snd
        return snd

    def _preload_sounds(self) -> None:
        """Tải trước toàn bộ 9 file âm thanh vào RAM ngay khi khởi động."""
        if not self._ensure_mixer():
            return
        for name in self._PRELOAD_SOUNDS:
            self._load_sound(name)

    def _play_sound(self, name: str) -> None:
        if not self.sound_enabled or not self._ensure_mixer():
            return
        snd = self._load_sound(name)
        if snd is not None:
            try:
                snd.set_volume(self.sfx_volume)
                snd.play()
            except Exception:
                pass

    def _play_move_sound(self, san: str, is_terminal: bool, result: Optional[float]) -> None:
        """Phát đúng 1 âm thanh theo thứ tự ưu tiên: Victory/Defeat/Draw -> Check -> Capture -> Move."""
        if is_terminal:
            self._play_game_over_sound(result)
        elif "+" in san or "#" in san:
            self._play_sound("Check")
        elif "x" in san:
            self._play_sound("Capture")
        else:
            self._play_sound("Move")

    def _play_game_over_sound(self, result: Optional[float]) -> None:
        if result is None or result == 0.0:
            self._play_sound("Draw")
            return
        if self.game_mode == "human_ai":
            human_won = (
                (result == 1.0 and self.player_color == "white")
                or (result == -1.0 and self.player_color == "black")
            )
            self._play_sound("Victory" if human_won else "Defeat")
        else:
            self._play_sound("Victory")

    def _is_game_over(self) -> bool:
        return self.env.is_terminal() or self.resign_result is not None

    def _trigger_game_over_popup(self) -> None:
        self.game_over_dismissed = False
        self.game_over_shown_at = time.perf_counter()

    def _tick_clocks(self) -> None:
        now = time.perf_counter()
        elapsed = now - self.last_clock_tick
        self.last_clock_tick = now
        if not self.modal_open and not self.paused and self.clock_running and not self._is_game_over():
            side = self._side_to_move()
            clk = self.white_clock if side == "white" else self.black_clock
            clk.tick(elapsed)
            if clk.seconds <= 0:
                self.resign_result = -1.0 if side == "white" else 1.0
                self.resign_reason = "Hết thời gian (Flag)"
                self.message = f"Hết giờ - {'Đen' if side == 'white' else 'Trắng'} thắng"
                self.clock_running = False
                self._trigger_game_over_popup()
                self._play_game_over_sound(self.resign_result)

    def _new_game(self) -> None:
        if self.modal_open:
            return
        if self.ai_future is not None and not self.ai_future.done():
            self.message = "Hãy chờ AI hoàn tất nước đang tính"
            return
        self.modal_budget = "time" if self.time_limit is not None else "workload"
        if self.time_limit is not None:
            self.modal_time = self.time_limit
        if self.max_workload is not None:
            self.modal_workload = self.max_workload
        self.modal_dropdown_open = None
        self.modal_dropdown_scroll = 0
        self.modal_open = True

    def _start_configured_game(self) -> None:
        if self.ai_future is not None and not self.ai_future.done():
            return
        w_side = self.modal_white_side
        b_side = self.modal_black_side
        valid_ids = list_full_board_agents()
        if w_side == "human" and b_side == "human":
            self.game_mode = "human_human"
            self.mode = "human_vs_human"
            self.player_color = "both"
            self.white_agent = None
            self.black_agent = None
        elif w_side == "human" and b_side != "human":
            self.game_mode = "human_ai"
            self.mode = "human_vs_ai"
            self.player_color = "white"
            ai_id = b_side if b_side in valid_ids else "level3"
            self.agent_id = ai_id
            self.black_agent = create_agent(ai_id)
            self.white_agent = None
            self.agent = self.black_agent
        elif w_side != "human" and b_side == "human":
            self.game_mode = "human_ai"
            self.mode = "human_vs_ai"
            self.player_color = "black"
            ai_id = w_side if w_side in valid_ids else "level3"
            self.agent_id = ai_id
            self.white_agent = create_agent(ai_id)
            self.black_agent = None
            self.agent = self.white_agent
        else:
            self.game_mode = "ai_ai"
            self.mode = "ai_vs_ai"
            self.player_color = "none"
            w_id = w_side if w_side in valid_ids else "level2"
            b_id = b_side if b_side in valid_ids else "level3"
            self.white_agent_id = w_id
            self.agent_id = b_id
            self.white_agent = create_agent(w_id)
            self.black_agent = create_agent(b_id)
            self.agent = self.white_agent
        self.modal_mode = self.game_mode

        if self.modal_budget == "time":
            self.time_limit = self.modal_time
            self.max_workload = None
        else:
            self.time_limit = None
            self.max_workload = self.modal_workload
        if self.modal_base > 0:
            self.white_clock = _Clock(self.modal_base, self.modal_increment)
            self.black_clock = _Clock(self.modal_base, self.modal_increment)
        else:
            self.white_clock = _Clock(0.0, 0.0)
            self.black_clock = _Clock(0.0, 0.0)
        self.env = ChessEnv()
        self.records.clear()
        self.replay_index = 0
        self.move_history_scroll = 0
        self.selected_square = None
        self.ai_future = None
        self.modal_open = False
        self.clock_running = self.modal_base > 0
        self.last_clock_tick = time.perf_counter()
        self.resign_result = None
        self.resign_reason = None
        self.draw_offer_pending = False
        self.game_over_dismissed = False
        self.paused = False
        self.message = "Lượt Trắng"
        self._play_sound("GenericNotify")

    def _undo(self) -> None:
        if self.ai_future is not None and not self.ai_future.done():
            return
        count = 2 if self.game_mode == "human_ai" else 1
        count = min(count, len(self.records))
        if count:
            del self.records[len(self.records) - count:]
        self._restore_index(len(self.records))
        self.message = "Đã hoàn tác"

    def _restore_index(self, index: int) -> None:
        self.replay_index = max(0, min(index, len(self.records)))
        self.env = (
            ChessEnv()
            if self.replay_index == 0
            else self.records[self.replay_index - 1].snapshot.clone()
        )
        self.selected_square = None
        total_rows = (len(self.records) + 1) // 2
        max_scroll = max(0, total_rows - 7)
        if self.replay_index == 0:
            self.move_history_scroll = 0
        else:
            target_row = (self.replay_index - 1) // 2
            if target_row < self.move_history_scroll:
                self.move_history_scroll = target_row
            elif target_row >= self.move_history_scroll + 7:
                self.move_history_scroll = min(max_scroll, target_row - 6)
            else:
                self.move_history_scroll = min(max_scroll, self.move_history_scroll)

    def _side_to_move(self) -> str:
        fen = self.env.render("fen")
        if not isinstance(fen, str):
            raise RuntimeError("ChessEnv không trả về FEN dạng chuỗi")
        return "white" if fen.split()[1] == "w" else "black"

    def _is_human_turn(self) -> bool:
        if self.game_mode == "human_human":
            return True
        if self.game_mode == "human_ai":
            return self._side_to_move() == self.player_color
        return False

    def _enter_fullscreen(self, pygame: Any, native: bool = True) -> Any:
        if native:
            desktop_sizes = pygame.display.get_desktop_sizes()
            size = desktop_sizes[0] if desktop_sizes else self.WINDOW_SIZE
            screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        else:
            screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        self.fullscreen = True
        pygame.display.set_caption("Chess AI - Play & Telemetry")
        return screen

    def _leave_fullscreen(self, pygame: Any) -> Any:
        screen = pygame.display.set_mode(self.WINDOW_SIZE, pygame.RESIZABLE)
        self.fullscreen = False
        pygame.display.set_caption("Chess AI - Play & Telemetry")
        return screen

    def _toggle_fullscreen(self, pygame: Any) -> Any:
        if self.fullscreen:
            return self._leave_fullscreen(pygame)
        return self._enter_fullscreen(pygame, native=False)

    def _fit_surface(self, canvas: Any, screen: Any) -> Any:
        import pygame

        sw = max(1, min(4096, int(screen.get_width())))
        sh = max(1, min(4096, int(screen.get_height())))
        if (sw, sh) == tuple(self.WINDOW_SIZE):
            return canvas
        scale = min(sw / self.WINDOW_SIZE[0], sh / self.WINDOW_SIZE[1])
        size = (
            max(1, int(self.WINDOW_SIZE[0] * scale)),
            max(1, int(self.WINDOW_SIZE[1] * scale)),
        )
        try:
            return pygame.transform.smoothscale(canvas, size)
        except Exception:
            return pygame.transform.scale(canvas, size)

    def _fit_window_position(
        self, position: tuple[int, int], screen: Any, pygame: Any
    ) -> tuple[int, int]:
        x, y = position
        scale = min(
            screen.get_width() / self.WINDOW_SIZE[0],
            screen.get_height() / self.WINDOW_SIZE[1],
        )
        fitted_width = int(self.WINDOW_SIZE[0] * scale)
        fitted_height = int(self.WINDOW_SIZE[1] * scale)
        offset_x = (screen.get_width() - fitted_width) // 2
        offset_y = (screen.get_height() - fitted_height) // 2
        return (
            max(0, min(self.WINDOW_SIZE[0] - 1, int((x - offset_x) / scale))),
            max(0, min(self.WINDOW_SIZE[1] - 1, int((y - offset_y) / scale))),
        )

    def _handle_key(self, key: int, pygame: Any) -> bool:
        if self.settings_open:
            if key == pygame.K_ESCAPE:
                self.settings_open = False
            return True
        if self.modal_open:
            if key == pygame.K_ESCAPE:
                if self.modal_dropdown_open is not None:
                    self.modal_dropdown_open = None
                else:
                    self.modal_open = False
            return True
        if self.active_tab == "analysis":
            return self._handle_analysis_key(key, pygame)
        if key == pygame.K_n:
            self._new_game()
        elif key == pygame.K_f:
            self.flipped = not self.flipped
        elif key == pygame.K_u:
            self._undo()
        elif key == pygame.K_m:
            self._toggle_mode()
        elif key == pygame.K_HOME:
            self._restore_index(0)
        elif key == pygame.K_END:
            self._restore_index(len(self.records))
        elif key == pygame.K_LEFT:
            self._restore_index(self.replay_index - 1)
        elif key == pygame.K_RIGHT:
            self._restore_index(self.replay_index + 1)
        elif key == pygame.K_ESCAPE:
            if self.promotion_pending is not None:
                self.promotion_pending = None
            elif self._is_game_over() and not self.game_over_dismissed:
                self.game_over_dismissed = True
            else:
                self.selected_square = None
        elif key == pygame.K_p:
            self.player_color = "black" if self.player_color == "white" else "white"
            self._new_game()
        elif key == pygame.K_a:
            self._cycle_agent()
        elif key == pygame.K_b:
            self._toggle_budget()
        elif key == pygame.K_r:
            self._resign()
        elif key == pygame.K_d:
            self._offer_draw()
        elif key == pygame.K_SPACE:
            self._toggle_pause()
        return True

    def _toggle_pause(self) -> None:
        if self._is_game_over():
            return
        self.paused = not self.paused
        self.last_clock_tick = time.perf_counter()
        self.message = "Đã tạm dừng ván đấu" if self.paused else self._status_text()

    def _toggle_flip(self) -> None:
        self.flipped = not self.flipped

    def _toggle_mode(self) -> None:
        if self.game_mode == "human_human":
            self.game_mode = "human_ai"
            self.mode = "human_vs_ai"
        elif self.game_mode == "human_ai":
            self.game_mode = "ai_ai"
            self.mode = "ai_vs_ai"
        else:
            self.game_mode = "human_human"
            self.mode = "human_vs_human"

    def _handle_click(self, position: tuple[int, int], pygame_mod: Any = None) -> None:
        x, y = position
        if y < self.TAB_HEIGHT:
            if 1104 <= x <= 1138 and 6 <= y <= 38:
                self.sound_enabled = not self.sound_enabled
                try:
                    if pygame.get_init() and pygame.mixer.get_init():
                        pygame.mixer.music.set_volume(self.music_volume if self.sound_enabled else 0.0)
                except Exception:
                    pass
                return
            if 1146 <= x <= 1268 and 6 <= y <= 38:
                self.settings_open = not self.settings_open
                if self.settings_open:
                    self.modal_open = False
                    self.modal_dropdown_open = None
                    self.lab_dropdown_open = None
                return
            if 12 <= x <= 210 and 6 <= y <= 38:
                self.settings_open = False
                self.active_tab = "play"
            elif 220 <= x <= 430 and 6 <= y <= 38:
                self.settings_open = False
                self._enter_analysis_tab()
            elif 440 <= x <= 680 and 6 <= y <= 38:
                self.settings_open = False
                if not self.lab_tab_locked:
                    self.active_tab = "lab"
                else:
                    self.message = "Tab Nghiên cứu đang tạm khóa"
            return
        if self.settings_open:
            self._handle_settings_click(x, y, pygame_mod)
            return
        if self.modal_open:
            self._handle_modal_click(x, y, pygame_mod)
            return
        if self.active_tab == "analysis":
            self._handle_analysis_click(x, y, pygame_mod)
            return
        if self.active_tab == "lab":
            self._handle_lab_click(x, y)
            return
        if self._is_game_over() and not self.game_over_dismissed:
            if self._handle_game_over_click(x, y):
                return
        if self.promotion_pending is not None:
            self._handle_promotion_click(x, y)
            return
        if x < self.LEFT_WIDTH:
            self._handle_left_click(x, y, pygame_mod)
        elif x < self.LEFT_WIDTH + self.ARENA_WIDTH:
            self._handle_board_click(x - self.LEFT_WIDTH, y - self.TAB_HEIGHT)
        else:
            self._handle_right_click(x - self.LEFT_WIDTH - self.ARENA_WIDTH, y - self.TAB_HEIGHT)

    def _handle_game_over_click(self, x: int, y: int) -> bool:
        board_x = self.LEFT_WIDTH + (self.ARENA_WIDTH - self.BOARD_SIZE) // 2
        board_y = self.TAB_HEIGHT + 48
        if not (board_x <= x <= board_x + self.BOARD_SIZE and board_y <= y <= board_y + self.BOARD_SIZE):
            return False
        cx = board_x + self.BOARD_SIZE // 2
        cy = board_y + self.BOARD_SIZE // 2
        card_x, card_y = cx - 210, cy - 125
        review_rect = (card_x + 28, card_y + 182, 172, 42)
        new_game_rect = (card_x + 220, card_y + 182, 172, 42)
        if review_rect[0] <= x <= review_rect[0] + review_rect[2] and review_rect[1] <= y <= review_rect[1] + review_rect[3]:
            self.game_over_dismissed = True
            return True
        if new_game_rect[0] <= x <= new_game_rect[0] + new_game_rect[2] and new_game_rect[1] <= y <= new_game_rect[1] + new_game_rect[3]:
            self.game_over_dismissed = True
            self._new_game()
            return True
        return True

    def _update_slider_from_mouse(self, mouse_x: int, mouse_y: int = 0) -> None:
        if self.dragging_slider == "move_history_scroll":
            total_rows = (len(self.records) + 1) // 2
            max_scroll = max(0, total_rows - 7)
            if max_scroll > 0:
                ratio = max(0.0, min(1.0, (mouse_y - 476) / 168.0))
                self.move_history_scroll = round(ratio * max_scroll)
            return
        if self.dragging_slider == "left_time":
            ratio = max(0.0, min(1.0, (mouse_x - 24) / 222.0))
            idx = round(ratio * (len(self.TIME_STEPS) - 1))
            self.time_limit = self.TIME_STEPS[idx]
            self.max_workload = None
            self.modal_budget = "time"
            self.modal_time = self.time_limit
        elif self.dragging_slider == "left_workload":
            ratio = max(0.0, min(1.0, (mouse_x - 24) / 222.0))
            idx = round(ratio * (len(self.WORKLOAD_STEPS) - 1))
            self.max_workload = self.WORKLOAD_STEPS[idx]
            self.time_limit = None
            self.modal_budget = "workload"
            self.modal_workload = self.max_workload
        elif self.dragging_slider == "modal_slider":
            mx = 340
            track_x = mx + 170
            track_w = 395
            ratio = max(0.0, min(1.0, (mouse_x - track_x) / float(track_w)))
            if self.modal_budget == "time":
                idx = round(ratio * (len(self.TIME_STEPS) - 1))
                self.modal_time = self.TIME_STEPS[idx]
            else:
                idx = round(ratio * (len(self.WORKLOAD_STEPS) - 1))
                self.modal_workload = self.WORKLOAD_STEPS[idx]
        elif self.dragging_slider == "settings_sfx":
            mx = 300
            track_x = mx + 220
            track_w = 414
            ratio = max(0.0, min(1.0, (mouse_x - track_x) / float(track_w)))
            self._set_sfx_volume(ratio)
        elif self.dragging_slider == "settings_music":
            mx = 300
            track_x = mx + 220
            track_w = 414
            ratio = max(0.0, min(1.0, (mouse_x - track_x) / float(track_w)))
            self._set_music_volume(ratio * 0.24)
        elif self.dragging_slider == "lab_slider":
            ratio = max(0.0, min(1.0, (mouse_x - 30) / 280.0))
            if self.lab_budget_mode == "time":
                idx = round(ratio * (len(self.TIME_STEPS) - 1))
                self.lab_time_limit = self.TIME_STEPS[idx]
            else:
                idx = round(ratio * (len(self.WORKLOAD_STEPS) - 1))
                self.lab_workload = self.WORKLOAD_STEPS[idx]
        elif self.dragging_slider == "analysis_time":
            ratio = max(0.0, min(1.0, (mouse_x - 24) / 222.0))
            idx = round(ratio * (len(self.TIME_STEPS) - 1))
            self.analysis_time_limit = self.TIME_STEPS[idx]
            self.analysis_budget_mode = "time"
        elif self.dragging_slider == "analysis_workload":
            ratio = max(0.0, min(1.0, (mouse_x - 24) / 222.0))
            idx = round(ratio * (len(self.WORKLOAD_STEPS) - 1))
            self.analysis_workload = self.WORKLOAD_STEPS[idx]
            self.analysis_budget_mode = "workload"
        elif self.dragging_slider == "analysis_history_scroll":
            total_rows = (len(self.analysis_records) + 1) // 2
            max_scroll = max(0, total_rows - 8)
            if max_scroll > 0:
                ratio = max(0.0, min(1.0, (mouse_y - 458) / 186.0))
                self.analysis_history_scroll = round(ratio * max_scroll)

    def _handle_left_click(self, x: int, y: int, pygame: Any = None) -> None:
        if 84 <= y <= 124:
            self.dragging_slider = "left_time"
            self._update_slider_from_mouse(x)
        elif 132 <= y <= 172:
            self.dragging_slider = "left_workload"
            self._update_slider_from_mouse(x)
        elif 216 <= y <= 248:
            self.flipped = not self.flipped
        elif 254 <= y <= 286:
            self._undo()
        elif 292 <= y <= 324:
            self._resign()
        elif 330 <= y <= 362:
            self._offer_draw()
        elif 628 <= y <= 676:
            self._new_game()

    def _handle_panel_click(self, x: int, y: int) -> None:
        col = (x - self.BTN_START_X) // (self.BTN_W + self.BTN_GAP_X)
        row = (y - self.BTN_START_Y) // (self.BTN_H + self.BTN_GAP_Y)
        if row == 1 and col == 1:
            self._toggle_mode()
        else:
            self._handle_click((x, y))

    def _handle_board_click(self, x: int, y: int) -> None:
        board_offset_x = (self.ARENA_WIDTH - self.BOARD_SIZE) // 2
        if x < board_offset_x or x >= board_offset_x + self.BOARD_SIZE:
            return
        if y < 48 or y >= 48 + self.BOARD_SIZE:
            return
        board_x = x - board_offset_x
        board_y = y - 48
        if self.ai_future is not None and not self.ai_future.done():
            return
        if self._is_game_over() or not self._is_human_turn():
            return
        if self.replay_index != len(self.records):
            self._restore_index(len(self.records))
        square = self._square_at(board_x, board_y)
        if self.selected_square is None:
            legal = self._legal_from(square)
            if legal:
                self.selected_square = square
            return
        action = self._find_action(self.selected_square, square)
        if action is None:
            if square != self.selected_square and not self._legal_from(square):
                self._play_sound("OutOfBound")
            self.selected_square = square if self._legal_from(square) else None
            return
        promotion_moves = [
            move for move in self.env.legal_actions()
            if move.from_square == action.from_square
            and move.to_square == action.to_square
            and move.promotion is not None
        ]
        if promotion_moves:
            self.promotion_pending = promotion_moves
        else:
            self._play_action(action)

    def _handle_promotion_click(self, x: int, y: int) -> None:
        board_x = 270 + (670 - self.BOARD_SIZE) // 2
        board_y = self.TAB_HEIGHT + 48
        choices = [("q", 0), ("r", 1), ("b", 2), ("n", 3)]
        cx = board_x + 150
        cy = board_y + 220
        index = None
        for symbol, offset in choices:
            rect = (cx + offset * 54, cy, 50, 50)
            if rect[0] <= x <= rect[0] + rect[2] and rect[1] <= y <= rect[1] + rect[3]:
                index = symbol
                break
        if index is not None:
            import chess
            piece_type = {
                "q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT
            }[index]
            move = next(
                (move for move in self.promotion_pending if move.promotion == piece_type),
                None,
            )
            self.promotion_pending = None
            if move is not None:
                self._play_action(move)
        else:
            self.promotion_pending = None

    def _handle_right_click(self, x: int, y: int) -> None:
        # x is relative to right sidebar (0..340 -> screen_x 940..1280)
        # y is relative to below TAB_HEIGHT (0..716 -> screen_y 44..760)
        if 424 <= y <= 608 and 12 <= x <= 328:
            total_rows = (len(self.records) + 1) // 2
            max_scroll = max(0, total_rows - 7)
            # Click/drag on scrollbar on the right edge of MOVE HISTORY card
            if x >= 310 and max_scroll > 0:
                self.dragging_slider = "move_history_scroll"
                self._update_slider_from_mouse(x + 940, y + self.TAB_HEIGHT)
                return
            # Click on a move row to jump replay to that move
            row_offset = (y - 431) // 23
            if 0 <= row_offset < 7:
                turn_idx = self.move_history_scroll + row_offset
                if 0 <= turn_idx < total_rows:
                    white_ply = turn_idx * 2 + 1
                    black_ply = turn_idx * 2 + 2
                    if x >= 150 and black_ply <= len(self.records):
                        self._restore_index(black_ply)
                    elif white_ply <= len(self.records):
                        self._restore_index(white_ply)
            return

        replay_y = 631
        if replay_y <= y <= replay_y + 34:
            index = (x - 12) // 64
            if index == 0:
                self._restore_index(0)
            elif index == 1:
                self._restore_index(self.replay_index - 1)
            elif index == 2:
                self._toggle_pause()
            elif index == 3:
                self._restore_index(self.replay_index + 1)
            elif index == 4:
                self._restore_index(len(self.records))

    def _handle_lab_click(self, x: int, y: int) -> None:
        # 1. Nếu đang mở dropdown chọn Agent A / Agent B trong Tab Lab
        if self.lab_dropdown_open is not None:
            drop_x = 18 if self.lab_dropdown_open == "a" else 174
            drop_y = 330
            visible_rows = 5
            row_h = 28
            list_h = visible_rows * row_h
            max_scroll = max(0, len(self.lab_agents) - visible_rows)
            if drop_x <= x <= drop_x + 148 and drop_y <= y <= drop_y + list_h:
                if x >= drop_x + 134 and max_scroll > 0:
                    ratio = max(0.0, min(1.0, (y - drop_y) / float(list_h)))
                    self.lab_dropdown_scroll = round(ratio * max_scroll)
                    return
                r_idx = (y - drop_y) // row_h
                idx = self.lab_dropdown_scroll + r_idx
                if 0 <= idx < len(self.lab_agents):
                    chosen = self.lab_agents[idx]
                    if self.lab_dropdown_open == "a":
                        self.lab_agent_a = chosen
                    else:
                        self.lab_agent_b = chosen
                self.lab_dropdown_open = None
                return
            self.lab_dropdown_open = None
            return

        # Thanh cuộn danh sách bàn cờ trực tiếp ở Tab Arena
        if self.lab_view == "arena" and self.lab_live_games and 1228 <= x <= 1252 and 332 <= y <= 732:
            total_rows = (len(self.lab_live_games) + 2) // 3
            max_scroll = max(0, total_rows - 2)
            if max_scroll > 0:
                ratio = max(0.0, min(1.0, (y - 332) / 400.0))
                self.lab_games_scroll = round(ratio * max_scroll)
            return

        # 2. Kịch bản thí nghiệm mặc định ở cột trái (Đấu Cặp / Giải Đấu Arena)
        if 18 <= x <= 322 and 86 <= y <= 120:
            self.lab_scenario = "arena"
            self.lab_view = "arena"
            return

        # 3. Các nút điều chỉnh tham số Setup theo kịch bản đang chọn (y: 275..535)
        if 18 <= x <= 322:
            if self.lab_scenario == "arena":
                # Mở dropdown Agent A / Agent B
                if 296 <= y <= 328:
                    if 18 <= x <= 164:
                        self.lab_dropdown_open = "a"
                        self.lab_dropdown_scroll = 0
                        return
                    elif 176 <= x <= 322:
                        self.lab_dropdown_open = "b"
                        self.lab_dropdown_scroll = 0
                        return
                # Chọn số ván đấu (4, 10, 20, 50, 100)
                if 356 <= y <= 384:
                    game_opts = [4, 10, 20, 50, 100]
                    col = (x - 18) // 61
                    if 0 <= col < len(game_opts):
                        self.lab_num_games = game_opts[col]
                        return
                # Chọn chế độ ngân sách (Workload vs Time)
                if 412 <= y <= 438:
                    if 18 <= x <= 164:
                        self.lab_budget_mode = "workload"
                        return
                    elif 176 <= x <= 322:
                        self.lab_budget_mode = "time"
                        return
                # Thanh trượt ngân sách trong Lab
                if 444 <= y <= 480:
                    self.dragging_slider = "lab_slider"
                    self._update_slider_from_mouse(x)
                    return
                # Chọn số luồng Workers (1, 2, 4)
                if 506 <= y <= 534:
                    w_opts = [1, 2, 4]
                    col = (x - 110) // 70
                    if 0 <= col < len(w_opts):
                        self.lab_workers = w_opts[col]
                        return

            elif self.lab_scenario == "ablation1":
                # Số thế cờ WAC (5, 10, 25, 50)
                if 300 <= y <= 330:
                    pos_opts = [5, 10, 25, 50]
                    col = (x - 18) // 76
                    if 0 <= col < len(pos_opts):
                        self.lab_ab1_positions = pos_opts[col]
                        return
                # Độ sâu cơ sở d (2, 3, 4)
                if 362 <= y <= 392:
                    d_opts = [2, 3, 4]
                    col = (x - 18) // 102
                    if 0 <= col < len(d_opts):
                        self.lab_ab1_depth = d_opts[col]
                        return
                # Bật/tắt bỏ qua Minimax thuần khi chạy tập lớn
                if 418 <= y <= 450:
                    self.lab_ab1_skip_minimax = not self.lab_ab1_skip_minimax
                    return

            elif self.lab_scenario == "ablation2":
                # Số khai cuộc (2, 5, 10, 25) -> x2 = số ván mỗi mốc N_sim
                if 300 <= y <= 330:
                    op_opts = [2, 5, 10, 25]
                    col = (x - 18) // 76
                    if 0 <= col < len(op_opts):
                        self.lab_ab2_openings = op_opts[col]
                        return
                # Tập ngân sách N_sim: Fast [50,100,200] vs Full [50..1000]
                if 362 <= y <= 394:
                    if 18 <= x <= 164:
                        self.lab_ab2_Preset = "fast"
                        return
                    elif 176 <= x <= 322:
                        self.lab_ab2_Preset = "full"
                        return
                # Số luồng Workers (1, 2, 4)
                if 424 <= y <= 454:
                    w_opts = [1, 2, 4]
                    col = (x - 110) // 70
                    if 0 <= col < len(w_opts):
                        self.lab_workers = w_opts[col]
                        return

            elif self.lab_scenario == "rl_krk":
                # Số episodes Q-Learning mỗi cờ tàn (500, 1000, 2500, 5000)
                if 300 <= y <= 330:
                    ep_opts = [500, 1000, 2500, 5000]
                    col = (x - 18) // 76
                    if 0 <= col < len(ep_opts):
                        self.lab_rl_episodes = ep_opts[col]
                        return
                # Số episodes REINFORCE KRK (100, 500, 1000, 3000)
                if 362 <= y <= 392:
                    rf_opts = [100, 500, 1000, 3000]
                    col = (x - 18) // 76
                    if 0 <= col < len(rf_opts):
                        self.lab_rl_reinforce = rf_opts[col]
                        return

        # 4. Các nút Điều khiển chạy / dừng / nạp kết quả ở đáy cột trái
        if 18 <= x <= 214 and 610 <= y <= 650:
            self._start_lab()
            return
        elif 222 <= x <= 322 and 610 <= y <= 650:
            self.lab_stop_event.set()
            self.lab_message = "Đang yêu cầu dừng..."
            return
        elif 18 <= x <= 322 and 658 <= y <= 692:
            self._load_existing_lab_results()
            self.lab_message = "Đã nạp dữ liệu từ results/"
            return

        # 5. Thanh Sub-tab chuyển đổi chế độ xem ở khung bên phải (y: 48..84)
        if 340 <= x <= 1280 and 46 <= y <= 86:
            views = ["figures", "logs"]
            for index, key in enumerate(views):
                bx = 354 + index * 190
                if bx <= x <= bx + 180:
                    self.lab_view = key
                    return

        # 6. Chuyển đổi ảnh biểu đồ khi đang ở Sub-tab "figures" (lưới 2 hàng × 4 cột)
        if self.lab_view == "figures" and 370 <= x <= 1250 and 104 <= y <= 170:
            fig_files = self._list_figure_files()
            for idx in range(min(8, len(fig_files))):
                row, col = divmod(idx, 4)
                bx = 376 + col * 218
                by = 106 + row * 32
                if bx <= x <= bx + 210 and by <= y <= by + 28:
                    self.lab_selected_figure_idx = idx
                    return

    def _handle_modal_click(self, x: int, y: int, pygame: Any) -> None:
        mx, my = 340, 115
        w, h = 600, 500
        if not (mx <= x <= mx + w and my <= y <= my + h):
            self.modal_dropdown_open = None
            return
        lx, ly = x - mx, y - my
        participants = ["human"] + list_full_board_agents()
        visible_rows = 5
        row_h = 34
        list_h = visible_rows * row_h
        max_scroll = max(0, len(participants) - visible_rows)

        # Nếu đang mở danh sách trượt (Dropdown) của bên TRẮNG hoặc bên ĐEN, ưu tiên xử lý click trên danh sách
        if self.modal_dropdown_open is not None:
            drop_lx = 24 if self.modal_dropdown_open == "white" else 316
            drop_ly = 132
            if drop_lx <= lx <= drop_lx + 260 and drop_ly <= ly <= drop_ly + list_h:
                # Nếu click vào dải thanh cuộn bên phải (16px cuối)
                if lx >= drop_lx + 242 and max_scroll > 0:
                    ratio = max(0.0, min(1.0, (ly - drop_ly) / float(list_h)))
                    self.modal_dropdown_scroll = round(ratio * max_scroll)
                    return
                row_idx = (ly - drop_ly) // row_h
                item_idx = self.modal_dropdown_scroll + row_idx
                if 0 <= item_idx < len(participants):
                    chosen = participants[item_idx]
                    if self.modal_dropdown_open == "white":
                        self.modal_white_side = chosen
                        if chosen != "human":
                            self.modal_white_agent = chosen
                    else:
                        self.modal_black_side = chosen
                        if chosen != "human":
                            self.modal_black_agent = chosen
                self.modal_dropdown_open = None
                return
            # Nếu click lại vào chính hộp header đang mở thì đóng lại
            if 88 <= ly <= 128:
                if self.modal_dropdown_open == "white" and 24 <= lx <= 284:
                    self.modal_dropdown_open = None
                    return
                if self.modal_dropdown_open == "black" and 316 <= lx <= 576:
                    self.modal_dropdown_open = None
                    return
            # Click ra ngoài danh sách -> đóng dropdown
            self.modal_dropdown_open = None

        # Nút Đổi bên Trắng <-> Đen nhanh ở góc phải tiêu đề
        if 445 <= lx <= 575 and 18 <= ly <= 46:
            self.modal_white_side, self.modal_black_side = (
                self.modal_black_side,
                self.modal_white_side,
            )
            return

        # Click mở Hộp chọn trượt (Dropdown) cho bên TRẮNG hoặc bên ĐEN
        if 88 <= ly <= 128:
            if 24 <= lx <= 284:
                self.modal_dropdown_open = "white"
                curr_idx = participants.index(self.modal_white_side) if self.modal_white_side in participants else 0
                self.modal_dropdown_scroll = max(0, min(max_scroll, curr_idx - 1))
                return
            elif 316 <= lx <= 576:
                self.modal_dropdown_open = "black"
                curr_idx = participants.index(self.modal_black_side) if self.modal_black_side in participants else 0
                self.modal_dropdown_scroll = max(0, min(max_scroll, curr_idx - 1))
                return

        # Chọn đồng hồ
        if 186 <= ly <= 256:
            col = (lx - 24) // 140
            row = (ly - 186) // 36
            if 0 <= col < 4 and 0 <= row < 2:
                index = row * 4 + col
                options = [(0, 0), (60, 0), (180, 2), (300, 0), (600, 5), (900, 10), (1800, 20)]
                if 0 <= index < len(options):
                    self.modal_base, self.modal_increment = options[index]

        # Chọn chế độ ngân sách AI & Thanh trượt trong Modal
        if 298 <= ly <= 330:
            if 24 <= lx <= 284:
                self.modal_budget = "time"
            elif 304 <= lx <= 576:
                self.modal_budget = "workload"
        if 340 <= ly <= 386 and 160 <= lx <= 580:
            self.dragging_slider = "modal_slider"
            self._update_slider_from_mouse(x)

        # Nút Hủy / Bắt đầu
        if 426 <= ly <= 470:
            if 60 <= lx <= 240:
                self.modal_open = False
                self.modal_dropdown_open = None
            elif 340 <= lx <= 540:
                self.modal_dropdown_open = None
                self._start_configured_game()

    def _cycle_agent(self) -> None:
        ids = list_full_board_agents()
        next_index = (ids.index(self.agent_id) + 1) % len(ids)
        self.agent_id = ids[next_index]
        self.agent = create_agent(self.agent_id)

    def _toggle_budget(self) -> None:
        if self.time_limit is not None:
            self.time_limit = None
            self.max_workload = 400
        else:
            self.time_limit = 1.0
            self.max_workload = None

    def _legal_from(self, square: int) -> list[Any]:
        return [move for move in self.env.legal_actions() if move.from_square == square]

    def _find_action(self, source: int, target: int) -> Optional[Any]:
        fallback: Optional[Any] = None
        for move in self.env.legal_actions():
            if (
                move.from_square == source
                and move.to_square == target
                and move.promotion is None
            ):
                return move
        return next(
            (
                move for move in self.env.legal_actions()
                if move.from_square == source and move.to_square == target
            ),
            None,
        )

    def _play_action(self, action: Any) -> None:
        started = time.perf_counter()
        san = self.env.san(action)
        side = self._side_to_move()
        self.env.step(action)
        (self.white_clock if side == "white" else self.black_clock).add_increment()
        self.records = self.records[:self.replay_index]
        self.records.append(
            MoveRecord(action, san, self.env.clone(), time.perf_counter() - started)
        )
        self.replay_index = len(self.records)
        total_rows = (len(self.records) + 1) // 2
        self.move_history_scroll = max(0, total_rows - 7)
        self.selected_square = None
        self.message = self._status_text()
        if self.env.is_terminal():
            self.clock_running = False
            self._trigger_game_over_popup()
        self._play_move_sound(san, self.env.is_terminal(), self.env.result() if self.env.is_terminal() else None)

    def _agent_for_side(self, side: str) -> Optional[Any]:
        if side == "white":
            return self.white_agent
        return self.black_agent

    def _active_ai_agent(self) -> Optional[Any]:
        if self._is_game_over() or self.paused or self.replay_index != len(self.records):
            return None
        side = self._side_to_move()
        if self.game_mode == "human_ai" and side == self.player_color:
            return None
        if self.game_mode == "human_human":
            return None
        return self._agent_for_side(side)

    def _start_ai(self) -> None:
        if self._is_game_over() or self.paused or self.replay_index != len(self.records):
            return
        if self.ai_future is not None:
            return
        side = self._side_to_move()
        if self.game_mode == "human_ai" and side == self.player_color:
            return
        if self.game_mode == "human_human":
            return
        agent = self._agent_for_side(side)
        if agent is None:
            return
        snapshot = self.env.clone()
        self.ai_started = time.perf_counter()
        self.ai_agent = agent
        self.message = f"{agent.name} đang suy nghĩ..."
        self.ai_future = self.executor.submit(
            agent.select_move,
            snapshot,
            self.time_limit,
            self.max_workload,
        )

    def _poll_ai(self) -> None:
        if self.ai_future is None:
            self._start_ai()
            return
        if not self.ai_future.done():
            return
        future, self.ai_future = self.ai_future, None
        try:
            action = future.result()
            self._play_action(action)
            if self.records:
                last = self.records[-1]
                self.records[-1] = MoveRecord(
                    last.action,
                    last.san,
                    last.snapshot,
                    time.perf_counter() - self.ai_started,
                )
        except Exception as exc:
            self.message = f"Lỗi AI: {exc}"

    def _status_text(self) -> str:
        if self.resign_result is not None:
            winner = "Trắng thắng" if self.resign_result == 1.0 else "Đen thắng" if self.resign_result == -1.0 else "Hòa"
            reason = self.resign_reason or "đầu hàng/ngoài cuộc"
            return f"{winner} ({reason})"
        if self.env.is_terminal():
            result = self.env.result()
            winner = "Trắng thắng" if result == 1.0 else "Đen thắng" if result == -1.0 else "Hòa"
            reason = self.env.termination_reason() or "Kết thúc ván"
            return f"{winner} ({reason})"
        return "Lượt Trắng" if self._side_to_move() == "white" else "Lượt Đen"

    def _resign(self) -> None:
        if self._is_game_over():
            return
        side = self._side_to_move()
        if self.ai_future is not None and not self.ai_future.done():
            self.ai_future.cancel()
        self.resign_result = -1.0 if side == "white" else 1.0
        self.resign_reason = "Đen đầu hàng" if side == "black" else "Trắng đầu hàng"
        self.message = "Trắng thắng do Đen đầu hàng" if side == "black" else "Đen thắng do Trắng đầu hàng"
        self.clock_running = False
        self._trigger_game_over_popup()
        self._play_game_over_sound(self.resign_result)

    def _offer_draw(self) -> None:
        if self.game_mode == "ai_ai" or self._is_game_over():
            return
        if self.game_mode == "human_human":
            if self.draw_offer_pending:
                self.resign_result = 0.0
                self.resign_reason = "Hai bên thỏa thuận hòa"
                self.draw_offer_pending = False
                self.message = "Hai bên đồng ý hòa"
                self.clock_running = False
                self._trigger_game_over_popup()
                self._play_sound("Draw")
            else:
                self.draw_offer_pending = True
                self.message = "Đề nghị hòa: bấm [D] lần nữa để đồng ý"
            return
        agent = self.agent
        stats = getattr(agent, "last_search_stats", {}) or {}
        eval_score = float(stats.get("eval", 0.0))
        if eval_score <= 20.0:
            self.resign_result = 0.0
            self.resign_reason = "AI chấp nhận thỏa thuận hòa"
            self.message = "AI đồng ý hòa"
            self.clock_running = False
            self._trigger_game_over_popup()
            self._play_sound("Draw")
        else:
            self.message = "AI từ chối hòa"

    def _square_at(self, x: int, y: int) -> int:
        col, row = x // (self.BOARD_SIZE // 8), y // (self.BOARD_SIZE // 8)
        if self.flipped:
            col, row = 7 - col, 7 - row
        return (7 - row) * 8 + col

    def _screen_square(self, square: int) -> tuple[int, int]:
        file_index, rank_index = square % 8, square // 8
        if self.flipped:
            file_index, rank_index = 7 - file_index, 7 - rank_index
        return file_index, 7 - rank_index

    def _pieces(self) -> dict[int, str]:
        fen = self.env.render("fen")
        if not isinstance(fen, str):
            raise RuntimeError("ChessEnv không trả về FEN dạng chuỗi")
        pieces: dict[int, str] = {}
        for rank, row in enumerate(fen.split()[0].split("/")):
            file_index = 0
            for char in row:
                if char.isdigit():
                    file_index += int(char)
                else:
                    pieces[(7 - rank) * 8 + file_index] = char
                    file_index += 1
        return pieces

    def _format_clock(self, clock: _Clock) -> str:
        if clock.seconds <= 0 and self.modal_base == 0:
            return "∞"
        seconds = int(max(0, clock.seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _get_icon(
        self,
        pygame: Any,
        name: str,
        size: int,
        color: tuple[int, int, int],
    ) -> Any:
        key = (name, size, color)
        if key in self._icon_cache:
            return self._icon_cache[key]
        path = Path(__file__).resolve().parent / "assets" / "icon" / f"{name}.png"
        if not path.exists():
            self._icon_cache[key] = None
            return None
        try:
            raw = pygame.image.load(str(path))
            if pygame.display.get_surface() is not None:
                raw = raw.convert_alpha()
            scaled = pygame.transform.smoothscale(raw, (size, size))
            tinted = scaled.copy()
            tinted.fill((0, 0, 0, 255), special_flags=pygame.BLEND_RGBA_MIN)
            tinted.fill((color[0], color[1], color[2], 0), special_flags=pygame.BLEND_RGBA_ADD)
            self._icon_cache[key] = tinted
            return tinted
        except Exception:
            self._icon_cache[key] = None
            return None

    def _blit_icon_text(
        self,
        screen: Any,
        pygame: Any,
        icon_name: str,
        icon_size: int,
        color: tuple[int, int, int],
        text_surf: Any,
        pos: Optional[tuple[int, int]] = None,
        center_rect: Any = None,
        gap: int = 7,
    ) -> None:
        icon = self._get_icon(pygame, icon_name, icon_size, color)
        if center_rect is not None:
            if icon is None:
                screen.blit(text_surf, text_surf.get_rect(center=center_rect.center))
                return
            total_w = icon.get_width() + gap + text_surf.get_width()
            start_x = center_rect.centerx - total_w // 2
            icon_y = center_rect.centery - icon.get_height() // 2
            text_y = center_rect.centery - text_surf.get_height() // 2
            screen.blit(icon, (start_x, icon_y))
            screen.blit(text_surf, (start_x + icon.get_width() + gap, text_y))
            return
        if pos is None:
            return
        x, y = pos
        if icon is None:
            screen.blit(text_surf, (x, y))
            return
        row_h = max(icon.get_height(), text_surf.get_height())
        icon_y = y + (row_h - icon.get_height()) // 2
        text_y = y + (row_h - text_surf.get_height()) // 2
        screen.blit(icon, (x, icon_y))
        screen.blit(text_surf, (x + icon.get_width() + gap, text_y))

    @staticmethod
    def _discover_piece_sets() -> list[str]:
        piece_root = Path(__file__).resolve().parent / "assets" / "piece"
        if not piece_root.exists():
            return ["cburnett"]
        found = sorted(p.name for p in piece_root.iterdir() if p.is_dir())
        preferred = ["cburnett", "merida", "alpha", "cardinal", "california", "staunty", "maestro", "fresca"]
        ordered = [name for name in preferred if name in found]
        ordered.extend(name for name in found if name not in ordered)
        return ordered or ["cburnett"]

    def _apply_theme(self, theme_name: str) -> None:
        palette = self.UI_THEMES.get(theme_name, self.UI_THEMES["dark"])
        self.ui_theme = theme_name if theme_name in self.UI_THEMES else "dark"
        for attr, val in palette.items():
            setattr(self, attr, val)
        self._apply_accent_theme(self.accent_theme)

    def _apply_accent_theme(self, accent_id: str) -> None:
        for aid, _, dark_c, light_c in self.ACCENT_THEMES:
            if aid == accent_id:
                self.accent_theme = aid
                self.ACCENT = light_c if self.ui_theme == "light" else dark_c
                return

    @staticmethod
    def _default_background_path() -> Optional[Path]:
        p = Path(__file__).resolve().parent / "assets" / "image" / "background" / "Nitro_Wallpaper_05_3840x2400.jpg"
        return p if p.exists() else None

    @staticmethod
    def _list_background_images() -> list[Path]:
        bg_dir = Path(__file__).resolve().parent / "assets" / "image" / "background"
        if not bg_dir.exists():
            return []
        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        return sorted(p for p in bg_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)

    @staticmethod
    def _list_music_files() -> list[Path]:
        music_dir = Path(__file__).resolve().parent / "assets" / "music"
        if not music_dir.exists():
            return []
        exts = {".mp3", ".wav", ".ogg", ".flac"}
        return sorted(p for p in music_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)

    def _set_background_image(self, path: Optional[Path], pygame_mod: Any = None) -> None:
        if path is None:
            self.bg_image_path = None
            self.bg_image_surface = None
            return
        pg = pygame_mod or pygame
        try:
            img = pg.image.load(str(path))
            if pg.display.get_surface() is not None:
                img = img.convert()
            iw, ih = img.get_size()
            tw, th = self.WINDOW_SIZE
            scale = max(tw / float(max(1, iw)), th / float(max(1, ih)))
            sw, sh = max(1, int(iw * scale)), max(1, int(ih * scale))
            scaled = pg.transform.smoothscale(img, (sw, sh))
            surface = pg.Surface(self.WINDOW_SIZE)
            surface.blit(scaled, ((tw - sw) // 2, (th - sh) // 2))
            self.bg_image_path = str(path)
            self.bg_image_surface = surface
        except Exception:
            pass

    def _set_background_music(self, path: Optional[Path]) -> None:
        if path is None:
            self.music_path = None
            try:
                if pygame.get_init() and pygame.mixer.get_init():
                    pygame.mixer.music.stop()
            except Exception:
                pass
            return
        if not self._ensure_mixer():
            self.music_path = str(path)
            return
        try:
            pygame.mixer.music.load(str(path))
            pygame.mixer.music.set_volume(self.music_volume if self.sound_enabled else 0.0)
            pygame.mixer.music.play(-1)
            self.music_path = str(path)
        except Exception:
            pass

    def _set_sfx_volume(self, value: float) -> None:
        self.sfx_volume = max(0.0, min(1.0, float(value)))
        for snd in self._sound_cache.values():
            if snd is not None:
                try:
                    snd.set_volume(self.sfx_volume)
                except Exception:
                    pass

    def _set_music_volume(self, value: float) -> None:
        self.music_volume = max(0.0, min(0.24, float(value)))
        try:
            if pygame.get_init() and pygame.mixer.get_init():
                pygame.mixer.music.set_volume(self.music_volume if self.sound_enabled else 0.0)
        except Exception:
            pass

    @staticmethod
    def _browse_local_file(title: str, filetypes: list[tuple[str, str]]) -> Optional[Path]:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askopenfilename(title=title, filetypes=filetypes)
            root.destroy()
            if selected:
                return Path(selected)
        except Exception:
            pass
        return None

    @staticmethod
    def _browse_save_file(
        title: str,
        defaultextension: str,
        initialfile: str,
        filetypes: list[tuple[str, str]],
    ) -> Optional[Path]:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.asksaveasfilename(
                title=title,
                defaultextension=defaultextension,
                initialfile=initialfile,
                filetypes=filetypes,
            )
            root.destroy()
            if selected:
                return Path(selected)
        except Exception:
            pass
        return None

    def _draw_background_layer(self, screen: Any, pygame: Any, area_rect: Any) -> None:
        if self.bg_image_surface is None and self.bg_image_path is not None:
            self._set_background_image(Path(self.bg_image_path), pygame)
        if self.bg_image_surface is None:
            pygame.draw.rect(screen, self.BG, area_rect)
            return
        screen.blit(self.bg_image_surface, area_rect.topleft, area_rect)
        tint = pygame.Surface(area_rect.size, pygame.SRCALPHA)
        if self.ui_theme == "light":
            tint.fill((243, 245, 249, 130))
        else:
            tint.fill((15, 19, 28, 135))
        screen.blit(tint, area_rect.topleft)

    def _apply_board_theme(self, board_theme_id: str) -> None:
        for tid, _, light, dark in self.BOARD_THEMES:
            if tid == board_theme_id:
                self.board_theme = tid
                self.LIGHT = light
                self.DARK = dark
                return

    def _get_piece_preview(self, pygame: Any, piece_set: str) -> Any:
        if piece_set in self._piece_preview_cache:
            return self._piece_preview_cache[piece_set]
        piece_dir = Path(__file__).resolve().parent / "assets" / "piece" / piece_set
        has_display = pygame.display.get_surface() is not None
        for fname in ("wN", "wQ", "wK"):
            for suffix in (".png", ".svg"):
                p = piece_dir / f"{fname}{suffix}"
                if p.exists():
                    try:
                        img = pygame.image.load(str(p))
                        if has_display:
                            img = img.convert_alpha()
                        scaled = pygame.transform.smoothscale(img, (26, 26))
                        self._piece_preview_cache[piece_set] = scaled
                        return scaled
                    except Exception:
                        continue
        self._piece_preview_cache[piece_set] = None
        return None

    def _handle_settings_click(self, x: int, y: int, pygame_mod: Any) -> None:
        mx, my, w, h = 300, 85, 680, 580
        if not (mx <= x <= mx + w and my <= y <= my + h):
            self.settings_open = False
            return
        lx, ly = x - mx, y - my
        # Nút đóng (X)
        if w - 46 <= lx <= w - 14 and 14 <= ly <= 46:
            self.settings_open = False
            return
        # Sub-tabs trong Settings (Giao diện | Bàn cờ | Âm thanh | Mô phỏng AI)
        if 56 <= ly <= 90:
            for idx, tab_key in enumerate(("appearance", "board", "audio", "simulation")):
                tx = 24 + idx * 160
                if tx <= lx <= tx + 152:
                    self.settings_tab = tab_key
                    return

        if self.settings_tab == "appearance":
            # 1. Chế độ Sáng / Tối
            if 132 <= ly <= 170:
                if 24 <= lx <= 330:
                    self._apply_theme("dark")
                    return
                if 350 <= lx <= 656:
                    self._apply_theme("light")
                    return
            # 2. Tông màu chủ đạo (6 ô trên 1 hàng hoặc 3x2)
            for idx, (aid, _, _, _) in enumerate(self.ACCENT_THEMES):
                col, row = idx % 3, idx // 3
                bx = 24 + col * 214
                by = 212 + row * 44
                if bx <= lx <= bx + 204 and by <= ly <= by + 36:
                    self._apply_accent_theme(aid)
                    return
            # 3. Hình nền (Nút tải từ máy / Xóa nền + danh sách background)
            if 316 <= ly <= 346:
                if 416 <= lx <= 564:
                    chosen = self._browse_local_file(
                        "Chọn hình nền",
                        [("Hình ảnh", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Tất cả tệp", "*.*")],
                    )
                    if chosen is not None:
                        self._set_background_image(chosen, pygame_mod)
                    return
                if 574 <= lx <= 656:
                    self._set_background_image(None)
                    return
            bg_files = self._list_background_images()
            list_x, list_y, list_w, list_h = 24, 354, 616, 152
            max_scroll = max(0, len(bg_files) - 4)
            if list_x + list_w + 4 <= lx <= list_x + list_w + 18 and list_y <= ly <= list_y + list_h and max_scroll > 0:
                ratio = max(0.0, min(1.0, (ly - list_y) / float(list_h)))
                self.bg_image_scroll = round(ratio * max_scroll)
                return
            if list_x <= lx <= list_x + list_w and list_y <= ly <= list_y + list_h:
                row_idx = (ly - list_y) // 38
                item_idx = self.bg_image_scroll + row_idx
                if 0 <= item_idx < len(bg_files):
                    self._set_background_image(bg_files[item_idx], pygame_mod)
                return

        elif self.settings_tab == "board":
            # 1. Màu sắc bàn cờ (3x2 grid)
            for idx, (tid, _, _, _) in enumerate(self.BOARD_THEMES):
                col, row = idx % 3, idx // 3
                bx = 24 + col * 214
                by = 132 + row * 48
                if bx <= lx <= bx + 204 and by <= ly <= by + 40:
                    self._apply_board_theme(tid)
                    return
            # 2. Kiểu dáng quân cờ (scrollable 2-column grid)
            list_x, list_y, list_w, list_h = 24, 272, 616, 232
            total_rows = (len(self.available_piece_sets) + 1) // 2
            max_scroll = max(0, total_rows - 5)
            if list_x + list_w + 4 <= lx <= list_x + list_w + 18 and list_y <= ly <= list_y + list_h and max_scroll > 0:
                ratio = max(0.0, min(1.0, (ly - list_y) / float(list_h)))
                self.settings_piece_scroll = round(ratio * max_scroll)
                return
            if list_x <= lx <= list_x + list_w and list_y <= ly <= list_y + list_h:
                rel_row = (ly - list_y) // 46
                col = 0 if lx < list_x + 308 else 1
                item_idx = (self.settings_piece_scroll + rel_row) * 2 + col
                if 0 <= item_idx < len(self.available_piece_sets):
                    chosen = self.available_piece_sets[item_idx]
                    if chosen != self.piece_set:
                        self.piece_set = chosen
                        if pygame_mod is not None:
                            self._load_piece_images(pygame_mod)
                return

        elif self.settings_tab == "audio":
            # 1. Thanh trượt Âm lượng SFX & Nhạc nền
            if 132 <= ly <= 174 and 210 <= lx <= 644:
                self.dragging_slider = "settings_sfx"
                self._update_slider_from_mouse(x)
                return
            if 184 <= ly <= 226 and 210 <= lx <= 644:
                self.dragging_slider = "settings_music"
                self._update_slider_from_mouse(x)
                return
            # 2. Nút Tải nhạc từ máy / Tắt nhạc
            if 246 <= ly <= 276:
                if 416 <= lx <= 564:
                    chosen = self._browse_local_file(
                        "Chọn nhạc nền",
                        [("Âm thanh", "*.mp3 *.wav *.ogg *.flac"), ("Tất cả tệp", "*.*")],
                    )
                    if chosen is not None:
                        self._set_background_music(chosen)
                    return
                if 574 <= lx <= 656:
                    self._set_background_music(None)
                    return
            music_files = self._list_music_files()
            list_x, list_y, list_w, list_h = 24, 286, 616, 218
            max_scroll = max(0, len(music_files) - 5)
            if list_x + list_w + 4 <= lx <= list_x + list_w + 18 and list_y <= ly <= list_y + list_h and max_scroll > 0:
                ratio = max(0.0, min(1.0, (ly - list_y) / float(list_h)))
                self.music_scroll = round(ratio * max_scroll)
                return
            if list_x <= lx <= list_x + list_w and list_y <= ly <= list_y + list_h:
                row_idx = (ly - list_y) // 42
                item_idx = self.music_scroll + row_idx
                if 0 <= item_idx < len(music_files):
                    self._set_background_music(music_files[item_idx])
                return

        elif self.settings_tab == "simulation":
            # Hai thẻ chọn chế độ mô phỏng tư duy AI: Cơ bản (standard) | Nâng cao (cinematic)
            if 24 <= lx <= 656:
                if 132 <= ly <= 280:
                    self.thinking_anim_mode = "standard"
                    return
                if 294 <= ly <= 442:
                    self.thinking_anim_mode = "cinematic"
                    return

        # Nút Mặc định & Xong
        if 524 <= ly <= 560:
            if 24 <= lx <= 164:
                self.accent_theme = "blue"
                self.thinking_anim_mode = "standard"
                self._apply_theme("dark")
                self._apply_board_theme("classic_green")
                self._set_background_image(self._default_background_path(), pygame_mod)
                self._set_background_music(None)
                self._set_sfx_volume(0.8)
                self._set_music_volume(0.15)
                if self.piece_set != "cburnett":
                    self.piece_set = "cburnett"
                    if pygame_mod is not None:
                        self._load_piece_images(pygame_mod)
                self.settings_piece_scroll = 0
                return
            if 516 <= lx <= 656:
                self.settings_open = False
                return

    def _draw_settings_modal(self, screen: Any, pygame: Any) -> None:
        overlay = pygame.Surface(self.WINDOW_SIZE, pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 165))
        screen.blit(overlay, (0, 0))
        mx, my, w, h = 300, 85, 680, 580
        rect = pygame.Rect(mx, my, w, h)
        pygame.draw.rect(screen, self.PANEL, rect, border_radius=12)
        pygame.draw.rect(screen, self.BORDER_STRONG, rect, 2, border_radius=12)

        font = pygame.font.SysFont("segoeui", 19, bold=True)
        sec_font = pygame.font.SysFont("segoeui", 14, bold=True)
        small = pygame.font.SysFont("segoeui", 13)
        mono = pygame.font.SysFont("consolas", 12, bold=True)

        self._blit_icon_text(
            screen, pygame, "settings", 20, self.ACCENT,
            font.render("CÀI ĐẶT HỆ THỐNG", True, self.TEXT),
            pos=(mx + 24, my + 16), gap=9,
        )
        close_btn = pygame.Rect(mx + w - 44, my + 14, 28, 28)
        pygame.draw.rect(screen, self.PANEL_2, close_btn, border_radius=6)
        pygame.draw.rect(screen, self.BORDER, close_btn, 1, border_radius=6)
        x_lbl = sec_font.render("X", True, self.MUTED)
        screen.blit(x_lbl, x_lbl.get_rect(center=close_btn.center))

        # Thanh sub-tabs trong Settings (4 tab gọn gàng)
        s_tabs = [
            ("appearance", "palette", "Giao diện"),
            ("board", "trophy", "Bàn cờ"),
            ("audio", "sixteenth-notes", "Âm thanh"),
            ("simulation", "eclipse", "Mô phỏng AI"),
        ]
        for idx, (t_key, t_icon, t_label) in enumerate(s_tabs):
            t_rect = pygame.Rect(mx + 24 + idx * 160, my + 56, 152, 34)
            sel = self.settings_tab == t_key
            pygame.draw.rect(screen, self.SELECTED_BG if sel else self.PANEL_2, t_rect, border_radius=7)
            pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, t_rect, 2 if sel else 1, border_radius=7)
            t_color = self.ACCENT if sel else self.TEXT
            self._blit_icon_text(
                screen, pygame, t_icon, 14, self.ACCENT if sel else self.MUTED,
                sec_font.render(t_label, True, t_color),
                center_rect=t_rect, gap=6,
            )

        if self.settings_tab == "appearance":
            screen.blit(sec_font.render("1. Chế độ hiển thị:", True, self.MUTED), (mx + 24, my + 104))
            for key, icon_name, label, bx in (
                ("dark", "eclipse", "Chế độ Tối (Dark)", mx + 24),
                ("light", "palette", "Chế độ Sáng (Light)", mx + 350),
            ):
                btn = pygame.Rect(bx, my + 132, 306, 38)
                sel = self.ui_theme == key
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.PANEL_2, btn, border_radius=8)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 2 if sel else 1, border_radius=8)
                self._blit_icon_text(
                    screen, pygame, icon_name, 16, self.ACCENT if sel else self.MUTED,
                    sec_font.render(label, True, self.TEXT if sel else self.MUTED),
                    center_rect=btn, gap=8,
                )

            screen.blit(sec_font.render("2. Tông màu chủ đạo:", True, self.MUTED), (mx + 24, my + 184))
            for idx, (aid, title, dark_c, light_c) in enumerate(self.ACCENT_THEMES):
                col, row = idx % 3, idx // 3
                btn = pygame.Rect(mx + 24 + col * 214, my + 212 + row * 44, 204, 36)
                sel = self.accent_theme == aid
                swatch = light_c if self.ui_theme == "light" else dark_c
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.PANEL_2, btn, border_radius=7)
                pygame.draw.rect(screen, swatch if sel else self.BORDER, btn, 2 if sel else 1, border_radius=7)
                pygame.draw.circle(screen, swatch, (btn.x + 20, btn.centery), 8)
                screen.blit(small.render(title, True, self.TEXT if sel else self.MUTED), (btn.x + 36, btn.y + 9))

            curr_bg = Path(self.bg_image_path).name if self.bg_image_path else "Mặc định (Không)"
            screen.blit(sec_font.render(f"3. Hình nền ({curr_bg[:26]}):", True, self.MUTED), (mx + 24, my + 320))
            up_btn = pygame.Rect(mx + 416, my + 316, 148, 30)
            clr_btn = pygame.Rect(mx + 574, my + 316, 82, 30)
            pygame.draw.rect(screen, self.PANEL_2, up_btn, border_radius=6)
            pygame.draw.rect(screen, self.BORDER, up_btn, 1, border_radius=6)
            self._blit_icon_text(
                screen, pygame, "upload", 13, self.ACCENT,
                small.render("Tải từ máy...", True, self.ACCENT),
                center_rect=up_btn, gap=5,
            )
            pygame.draw.rect(screen, self.PANEL_2, clr_btn, border_radius=6)
            pygame.draw.rect(screen, self.BORDER, clr_btn, 1, border_radius=6)
            c_txt = small.render("Xóa nền", True, self.TEXT)
            screen.blit(c_txt, c_txt.get_rect(center=clr_btn.center))

            bg_files = self._list_background_images()
            list_rect = pygame.Rect(mx + 24, my + 354, 616, 152)
            pygame.draw.rect(screen, self.CARD_DARK, list_rect, border_radius=8)
            pygame.draw.rect(screen, self.BORDER, list_rect, 1, border_radius=8)
            if not bg_files:
                hint = small.render("Thư mục assets/image/background/ chưa có ảnh. Hãy bấm 'Tải từ máy...'!", True, self.MUTED)
                screen.blit(hint, hint.get_rect(center=list_rect.center))
            else:
                for r_i, p in enumerate(bg_files[self.bg_image_scroll : self.bg_image_scroll + 4]):
                    item_rect = pygame.Rect(mx + 30, my + 360 + r_i * 36, 604, 32)
                    sel = self.bg_image_path == str(p)
                    pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, item_rect, border_radius=6)
                    pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, item_rect, 2 if sel else 1, border_radius=6)
                    screen.blit(small.render(p.name, True, self.TEXT if sel else self.MUTED), (item_rect.x + 12, item_rect.y + 7))

        elif self.settings_tab == "board":
            screen.blit(sec_font.render("1. Màu sắc bàn cờ:", True, self.MUTED), (mx + 24, my + 104))
            for idx, (tid, title, light_c, dark_c) in enumerate(self.BOARD_THEMES):
                col, row = idx % 3, idx // 3
                btn = pygame.Rect(mx + 24 + col * 214, my + 132 + row * 48, 204, 40)
                sel = self.board_theme == tid
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.PANEL_2, btn, border_radius=7)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 2 if sel else 1, border_radius=7)
                pygame.draw.rect(screen, light_c, pygame.Rect(btn.x + 10, btn.y + 10, 18, 20), border_radius=3)
                pygame.draw.rect(screen, dark_c, pygame.Rect(btn.x + 28, btn.y + 10, 18, 20), border_radius=3)
                pygame.draw.rect(screen, self.BORDER, pygame.Rect(btn.x + 10, btn.y + 10, 36, 20), 1, border_radius=3)
                screen.blit(small.render(title, True, self.TEXT if sel else self.MUTED), (btn.x + 54, btn.y + 11))

            screen.blit(sec_font.render(f"2. Kiểu dáng quân cờ ({self.piece_set}):", True, self.MUTED), (mx + 24, my + 244))
            list_rect = pygame.Rect(mx + 24, my + 272, 616, 232)
            pygame.draw.rect(screen, self.CARD_DARK, list_rect, border_radius=8)
            pygame.draw.rect(screen, self.BORDER, list_rect, 1, border_radius=8)

            total_rows = (len(self.available_piece_sets) + 1) // 2
            visible_rows = 5
            for r_i in range(visible_rows):
                actual_row = self.settings_piece_scroll + r_i
                for col in range(2):
                    item_idx = actual_row * 2 + col
                    if item_idx >= len(self.available_piece_sets):
                        continue
                    pset = self.available_piece_sets[item_idx]
                    item_rect = pygame.Rect(mx + 30 + col * 304, my + 278 + r_i * 45, 296, 38)
                    sel = pset == self.piece_set
                    pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, item_rect, border_radius=6)
                    pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, item_rect, 2 if sel else 1, border_radius=6)
                    preview = self._get_piece_preview(pygame, pset)
                    if preview is not None:
                        screen.blit(preview, (item_rect.x + 8, item_rect.y + 6))
                    screen.blit(small.render(pset, True, self.TEXT if sel else self.MUTED), (item_rect.x + 42, item_rect.y + 10))

            max_sc = max(1, total_rows - visible_rows)
            sb = pygame.Rect(mx + 646, my + 272, 8, 232)
            pygame.draw.rect(screen, self.TAB_BAR, sb, border_radius=4)
            th_h = max(24, int(sb.height * (visible_rows / float(max(1, total_rows)))))
            th_y = sb.y + int((sb.height - th_h) * (self.settings_piece_scroll / float(max_sc)))
            pygame.draw.rect(screen, self.ACCENT, pygame.Rect(sb.x, th_y, 8, th_h), border_radius=4)

        elif self.settings_tab == "audio":
            screen.blit(sec_font.render("1. Điều chỉnh âm lượng:", True, self.MUTED), (mx + 24, my + 104))
            for row_y, label, val, max_v in (
                (my + 132, "Âm lượng Hiệu ứng (SFX):", self.sfx_volume, 1.0),
                (my + 184, "Âm lượng Nhạc nền:", self.music_volume, 0.24),
            ):
                box = pygame.Rect(mx + 24, row_y, 632, 42)
                pygame.draw.rect(screen, self.SURFACE, box, border_radius=8)
                pygame.draw.rect(screen, self.BORDER, box, 1, border_radius=8)
                screen.blit(small.render(label, True, self.TEXT), (box.x + 14, box.y + 12))
                track_x, track_w, track_y = mx + 220, 414, box.centery
                pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(track_x, track_y - 3, track_w, 6), border_radius=3)
                fill_w = int(track_w * min(1.0, val / max_v))
                if fill_w > 0:
                    pygame.draw.rect(screen, self.ACCENT, pygame.Rect(track_x, track_y - 3, fill_w, 6), border_radius=3)
                knob_x = track_x + fill_w
                pygame.draw.circle(screen, self.SURFACE, (knob_x, track_y), 7)
                pygame.draw.circle(screen, self.ACCENT, (knob_x, track_y), 7, 2)

            curr_mus = Path(self.music_path).name if self.music_path else "Chưa chọn nhạc nền"
            screen.blit(sec_font.render(f"2. Nhạc nền ({curr_mus[:28]}):", True, self.MUTED), (mx + 24, my + 248))
            up_btn = pygame.Rect(mx + 416, my + 244, 148, 30)
            stop_btn = pygame.Rect(mx + 574, my + 244, 82, 30)
            pygame.draw.rect(screen, self.PANEL_2, up_btn, border_radius=6)
            pygame.draw.rect(screen, self.BORDER, up_btn, 1, border_radius=6)
            self._blit_icon_text(
                screen, pygame, "upload", 13, self.ACCENT,
                small.render("Tải từ máy...", True, self.ACCENT),
                center_rect=up_btn, gap=5,
            )
            pygame.draw.rect(screen, self.PANEL_2, stop_btn, border_radius=6)
            pygame.draw.rect(screen, self.BORDER, stop_btn, 1, border_radius=6)
            st_txt = small.render("Tắt nhạc", True, self.TEXT)
            screen.blit(st_txt, st_txt.get_rect(center=stop_btn.center))

            music_files = self._list_music_files()
            list_rect = pygame.Rect(mx + 24, my + 286, 616, 218)
            pygame.draw.rect(screen, self.CARD_DARK, list_rect, border_radius=8)
            pygame.draw.rect(screen, self.BORDER, list_rect, 1, border_radius=8)
            if not music_files:
                hint = small.render("Thư mục assets/music/ chưa có nhạc. Hãy bấm 'Tải từ máy...'!", True, self.MUTED)
                screen.blit(hint, hint.get_rect(center=list_rect.center))
            else:
                for r_i, p in enumerate(music_files[self.music_scroll : self.music_scroll + 5]):
                    item_rect = pygame.Rect(mx + 30, my + 292 + r_i * 41, 604, 36)
                    sel = self.music_path == str(p)
                    pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, item_rect, border_radius=6)
                    pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, item_rect, 2 if sel else 1, border_radius=6)
                    self._blit_icon_text(
                        screen, pygame, "sixteenth-notes", 14, self.ACCENT if sel else self.MUTED,
                        small.render(p.name, True, self.TEXT if sel else self.MUTED),
                        pos=(item_rect.x + 12, item_rect.y + 8), gap=8,
                    )

        elif self.settings_tab == "simulation":
            screen.blit(
                sec_font.render("1. Chế độ hiệu ứng đồ họa cho Mô phỏng tư duy AI:", True, self.MUTED),
                (mx + 24, my + 104),
            )
            sim_cards = [
                (
                    "standard",
                    "Cơ bản · Nhẹ & Mượt (Mặc định)",
                    "TIẾT KIỆM CPU · 60 FPS",
                    self.GREEN,
                    [
                        "• Mũi tên tư duy mọc dần mượt, trượt quân cờ PV và đường cong Bézier cho cây tìm kiếm.",
                        "• Thanh xác suất Policy, Visit Share, Timeline và vòng Value Gauge co giãn mượt (lerp).",
                        "• Bỏ qua hoàn toàn hạt tín hiệu & hiệu ứng nặng — tối ưu tuyệt đối cho máy cấu hình yếu.",
                    ],
                ),
                (
                    "cinematic",
                    "Nâng cao · Trực quan Chuyên sâu",
                    "HIỆU ỨNG RIÊNG TỪNG AGENT",
                    self.ACCENT,
                    [
                        "• Bao gồm toàn bộ chuyển động mượt của Chế độ Cơ bản + hiệu ứng đặc trưng theo thuật toán:",
                        "• L1 Roulette quét chọn · L2 Quét phễu T1-T6 & cảnh báo xung đột · L3 Hạt duyệt & tia cắt Beta.",
                        "• L4/L7/L8 MCTS Hạt tín hiệu 2 chiều Selection <-> Backprop · L5 Sóng Forward & Heatmap fade.",
                    ],
                ),
            ]
            tiny_f = self._get_font(pygame, "segoeui", 12)
            badge_f = self._get_font(pygame, "consolas", 10, bold=True)
            for idx, (m_key, m_title, m_badge, m_col, m_lines) in enumerate(sim_cards):
                cy = my + 132 + idx * 162
                card = pygame.Rect(mx + 24, cy, 632, 148)
                sel = self.thinking_anim_mode == m_key
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.PANEL_2, card, border_radius=10)
                pygame.draw.rect(screen, m_col if sel else self.BORDER, card, 2 if sel else 1, border_radius=10)

                # Nút radio tròn
                rad_c = (card.x + 24, card.y + 26)
                pygame.draw.circle(screen, m_col if sel else self.MUTED, rad_c, 8, 2)
                if sel:
                    pygame.draw.circle(screen, m_col, rad_c, 4)

                screen.blit(sec_font.render(m_title, True, self.TEXT if sel else self.MUTED), (card.x + 42, card.y + 15))
                b_s = badge_f.render(m_badge, True, m_col if sel else self.MUTED)
                b_rect = pygame.Rect(card.right - b_s.get_width() - 26, card.y + 14, b_s.get_width() + 14, 22)
                pygame.draw.rect(screen, self.CLOCK_BG, b_rect, border_radius=5)
                pygame.draw.rect(screen, m_col if sel else self.BORDER, b_rect, 1, border_radius=5)
                screen.blit(b_s, b_s.get_rect(center=b_rect.center))

                ly_txt = card.y + 50
                for line in m_lines:
                    screen.blit(tiny_f.render(line, True, self.TEXT if sel else self.MUTED), (card.x + 22, ly_txt))
                    ly_txt += 28

            note_box = pygame.Rect(mx + 24, my + 458, 632, 48)
            pygame.draw.rect(screen, self.CARD_DARK, note_box, border_radius=8)
            pygame.draw.rect(screen, self.BORDER, note_box, 1, border_radius=8)
            n_t = tiny_f.render(
                "Thay đổi áp dụng tức thì trong Tab Analysis -> Mô phỏng tư duy AI và không ảnh hưởng tốc độ suy nghĩ AI.",
                True,
                self.MUTED,
            )
            screen.blit(n_t, n_t.get_rect(center=note_box.center))

        # Nút Mặc định & Xong
        reset_btn = pygame.Rect(mx + 24, my + 524, 140, 36)
        done_btn = pygame.Rect(mx + 516, my + 524, 140, 36)
        pygame.draw.rect(screen, self.PANEL_2, reset_btn, border_radius=7)
        pygame.draw.rect(screen, self.BORDER, reset_btn, 1, border_radius=7)
        self._blit_icon_text(
            screen, pygame, "refresh-cw", 14, self.MUTED,
            sec_font.render("Mặc định", True, self.TEXT),
            center_rect=reset_btn, gap=6,
        )
        pygame.draw.rect(screen, self.ACCENT, done_btn, border_radius=7)
        done_lbl = sec_font.render("Xong", True, self.ACCENT_TEXT)
        screen.blit(done_lbl, done_lbl.get_rect(center=done_btn.center))

    def _draw(self, screen: Any, pygame: Any) -> None:
        screen.fill(self.BG)
        self._draw_tabs(screen, pygame)
        if self.active_tab == "play":
            self._draw_play_tab(screen, pygame)
        elif self.active_tab == "analysis":
            self._draw_analysis_tab(screen, pygame)
        else:
            self._draw_lab_tab(screen, pygame)
        if self.modal_open:
            self._draw_modal(screen, pygame)
        if self.settings_open:
            self._draw_settings_modal(screen, pygame)

    def _draw_tabs(self, screen: Any, pygame: Any) -> None:
        pygame.draw.rect(screen, self.TAB_BAR, pygame.Rect(0, 0, 1280, 44))
        pygame.draw.line(screen, self.BORDER, (0, 43), (1280, 43), 1)
        tabs = [
            ("play", "play", "Play", pygame.Rect(12, 6, 198, 32)),
            ("analysis", "bot", "Analysis", pygame.Rect(220, 6, 210, 32)),
            (
                "lab",
                "settings",
                "Experiment (Tạm khóa)" if self.lab_tab_locked else "Experiment",
                pygame.Rect(440, 6, 240, 32),
            ),
        ]
        for key, icon_name, label, rect in tabs:
            is_active = self.active_tab == key
            pygame.draw.rect(
                screen,
                self.SELECTED_BG if is_active else self.SURFACE,
                rect,
                border_radius=7,
            )
            pygame.draw.rect(
                screen,
                self.ACCENT if is_active else self.BORDER,
                rect,
                2 if is_active else 1,
                border_radius=7,
            )
            font = pygame.font.SysFont("segoeui", 13 if not (key == "lab" and self.lab_tab_locked) else 12, bold=True)
            if key == "lab" and self.lab_tab_locked:
                muted = self.MUTED
            else:
                muted = self.ACCENT if is_active else self.TEXT
            text_surf = font.render(label, True, muted)
            self._blit_icon_text(
                screen,
                pygame,
                icon_name,
                15,
                muted,
                text_surf,
                center_rect=rect,
                gap=7,
            )

        # Nút Bật/Tắt âm thanh & Cài đặt giao diện ở góc trên cùng bên phải
        sound_btn = pygame.Rect(1104, 6, 34, 32)
        pygame.draw.rect(
            screen,
            self.SELECTED_BG if self.sound_enabled else self.SURFACE,
            sound_btn,
            border_radius=7,
        )
        pygame.draw.rect(
            screen,
            self.ACCENT if self.sound_enabled else self.BORDER,
            sound_btn,
            1,
            border_radius=7,
        )
        snd_icon = self._get_icon(
            pygame, "sixteenth-notes", 16, self.ACCENT if self.sound_enabled else self.MUTED
        )
        if snd_icon is not None:
            screen.blit(snd_icon, snd_icon.get_rect(center=sound_btn.center))
        if not self.sound_enabled:
            pygame.draw.line(
                screen,
                (235, 85, 85),
                (sound_btn.x + 7, sound_btn.bottom - 7),
                (sound_btn.right - 7, sound_btn.y + 7),
                2,
            )

        settings_btn = pygame.Rect(1146, 6, 122, 32)
        pygame.draw.rect(
            screen,
            self.SELECTED_BG if self.settings_open else self.SURFACE,
            settings_btn,
            border_radius=7,
        )
        pygame.draw.rect(
            screen,
            self.ACCENT if self.settings_open else self.BORDER,
            settings_btn,
            2 if self.settings_open else 1,
            border_radius=7,
        )
        s_font = pygame.font.SysFont("segoeui", 13, bold=True)
        s_color = self.ACCENT if self.settings_open else self.TEXT
        self._blit_icon_text(
            screen,
            pygame,
            "settings",
            15,
            s_color,
            s_font.render("Cài đặt", True, s_color),
            center_rect=settings_btn,
            gap=7,
        )

    def _draw_play_tab(self, screen: Any, pygame: Any) -> None:
        self._draw_config(screen, pygame)
        self._draw_arena(screen, pygame)
        self._draw_telemetry(screen, pygame)

    def _draw_config(self, screen: Any, pygame: Any) -> None:
        rect = pygame.Rect(0, self.TAB_HEIGHT, self.LEFT_WIDTH, 716)
        pygame.draw.rect(screen, self.SIDEBAR, rect)
        pygame.draw.line(screen, self.BORDER, (269, 44), (269, 760), 1)
        font = pygame.font.SysFont("segoeui", 15, bold=True)
        small = pygame.font.SysFont("segoeui", 13)
        mono = pygame.font.SysFont("consolas", 12)

        self._blit_icon_text(
            screen, pygame, "eclipse", 15, self.MUTED,
            font.render("BUDGET & SEARCH", True, self.MUTED),
            pos=(16, 56), gap=7,
        )
        is_time_mode = self.time_limit is not None

        curr_time = self.time_limit if self.time_limit is not None else self.modal_time
        self._draw_slider_control(
            screen, pygame, small, mono,
            x=12, y=84, width=246,
            title="Thời gian / nước",
            value_text=f"{curr_time:.1f}s",
            steps=self.TIME_STEPS,
            current_val=curr_time,
            active=is_time_mode,
        )

        curr_work = self.max_workload if self.max_workload is not None else self.modal_workload
        self._draw_slider_control(
            screen, pygame, small, mono,
            x=12, y=132, width=246,
            title="Số Nodes / Sims",
            value_text=f"{curr_work}",
            steps=self.WORKLOAD_STEPS,
            current_val=curr_work,
            active=not is_time_mode,
        )

        self._blit_icon_text(
            screen, pygame, "settings", 15, self.MUTED,
            font.render("CONTROLS", True, self.MUTED),
            pos=(16, 188), gap=7,
        )
        buttons = [
            ("Đảo bàn", "F", 216, "refresh-cw"),
            ("Undo", "U", 254, "rotate-ccw"),
            ("Đầu hàng", "R", 292, "power"),
            ("Cầu hòa", "D", 330, "flag"),
        ]
        for label, key, y, icon_name in buttons:
            rect = pygame.Rect(12, y, 246, 32)
            visible = label != "Cầu hòa" or self.game_mode != "ai_ai"
            if visible:
                pygame.draw.rect(screen, self.SURFACE, rect, border_radius=7)
                pygame.draw.rect(screen, self.BORDER, rect, 1, border_radius=7)
                lbl_surf = small.render(label, True, self.TEXT)
                if icon_name is not None:
                    self._blit_icon_text(
                        screen, pygame, icon_name, 14, self.MUTED,
                        lbl_surf, pos=(20, y + 7), gap=7,
                    )
                else:
                    screen.blit(lbl_surf, (20, y + 7))
                key_rect = pygame.Rect(208, y + 5, 42, 22)
                pygame.draw.rect(screen, self.PANEL_3, key_rect, border_radius=5)
                key_text = mono.render(key, True, self.MUTED)
                screen.blit(key_text, key_text.get_rect(center=key_rect.center))
        new_rect = pygame.Rect(12, 628, 246, 48)
        pygame.draw.rect(screen, self.ACCENT, new_rect, border_radius=7)
        pygame.draw.rect(screen, self.BORDER_STRONG, new_rect, 1, border_radius=7)
        self._blit_icon_text(
            screen, pygame, "play", 16, self.ACCENT_TEXT,
            font.render("VÁN MỚI", True, self.ACCENT_TEXT),
            pos=(54, 641), gap=8,
        )
        key_text = mono.render("[N]", True, self.ACCENT_TEXT)
        screen.blit(key_text, (174, 645))

    def _draw_slider_control(
        self,
        screen: Any,
        pygame: Any,
        small: Any,
        mono: Any,
        x: int,
        y: int,
        width: int,
        title: str,
        value_text: str,
        steps: list[Any],
        current_val: Any,
        active: bool,
    ) -> None:
        card = pygame.Rect(x, y, width, 36)
        pygame.draw.rect(screen, self.SURFACE if active else self.PANEL_2, card, border_radius=7)
        pygame.draw.rect(screen, self.ACCENT if active else self.BORDER, card, 1, border_radius=7)
        screen.blit(small.render(title, True, self.TEXT if active else self.MUTED), (x + 10, y + 3))
        val_surf = mono.render(value_text, True, self.ACCENT if active else self.MUTED)
        screen.blit(val_surf, (x + width - 10 - val_surf.get_width(), y + 4))

        track_x = x + 12
        track_w = width - 24
        track_y = y + 26
        pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(track_x, track_y - 3, track_w, 6), border_radius=3)

        best_idx = min(range(len(steps)), key=lambda i: abs(float(steps[i]) - float(current_val)))
        ratio = best_idx / float(max(1, len(steps) - 1))
        fill_w = int(track_w * ratio)
        fill_color = self.ACCENT if active else self.MUTED
        if fill_w > 0:
            pygame.draw.rect(screen, fill_color, pygame.Rect(track_x, track_y - 3, fill_w, 6), border_radius=3)
        for i in range(len(steps)):
            tx = track_x + int(track_w * (i / float(max(1, len(steps) - 1))))
            pygame.draw.circle(screen, fill_color if i <= best_idx else self.BORDER_STRONG, (tx, track_y), 3)
        knob_x = track_x + fill_w
        pygame.draw.circle(screen, self.SURFACE if active else self.MUTED, (knob_x, track_y), 6)
        pygame.draw.circle(screen, fill_color, (knob_x, track_y), 6, 2)

    def _draw_arena(self, screen: Any, pygame: Any) -> None:
        arena_x = self.LEFT_WIDTH
        rect = pygame.Rect(arena_x, self.TAB_HEIGHT, self.Arena_width if hasattr(self, "Arena_width") else self.ARENA_WIDTH, 716)
        self._draw_background_layer(screen, pygame, rect)
        board_x = arena_x + (self.ARENA_WIDTH - self.BOARD_SIZE) // 2
        board_y = self.TAB_HEIGHT + 48
        top = "Đen" if not self.flipped else "Trắng"
        bottom = "Trắng" if not self.flipped else "Đen"
        top_clock = self.black_clock if top == "Đen" else self.white_clock
        bottom_clock = self.white_clock if bottom == "Trắng" else self.black_clock
        self._draw_player_bar(screen, pygame, arena_x + 63, self.TAB_HEIGHT + 4, 544, top, top_clock)
        self._draw_board(screen, pygame, board_x, board_y)
        self._draw_player_bar(screen, pygame, arena_x + 63, self.TAB_HEIGHT + 592, 544, bottom, bottom_clock)
        footer = pygame.Rect(arena_x + 63, self.TAB_HEIGHT + 640, 544, 34)
        pygame.draw.rect(screen, self.CARD_DARK, footer, border_radius=7)
        pygame.draw.rect(screen, self.BORDER, footer, 1, border_radius=7)
        fen = self.env.render("fen")
        small = pygame.font.SysFont("consolas", 11)
        label = small.render("FEN", True, self.ACCENT)
        screen.blit(label, (footer.x + 10, footer.y + 10))
        fen_text = small.render(str(fen)[:68], True, self.TEXT)
        fen_rect = fen_text.get_rect(midleft=(footer.x + 48, footer.centery))
        screen.blit(fen_text, fen_rect)

    def _draw_player_bar(self, screen: Any, pygame: Any, x: int, y: int, width: int, side: str, clock: _Clock) -> None:
        rect = pygame.Rect(x, y, width, 40)
        is_turn = (
            (side == "Trắng" and self._side_to_move() == "white")
            or (side == "Đen" and self._side_to_move() == "black")
        )
        pygame.draw.rect(screen, self.SELECTED_BG if is_turn else self.SURFACE, rect, border_radius=8)
        if is_turn:
            pygame.draw.rect(screen, self.ACCENT, rect, 2, border_radius=8)
        font = pygame.font.SysFont("segoeui", 15, bold=True)
        mono = pygame.font.SysFont("consolas", 17, bold=True)
        is_human = (
            (side == "Trắng" and self.player_color == "white")
            or (side == "Đen" and self.player_color == "black")
            or self.game_mode == "human_human"
        )
        name = "Người chơi" if is_human else (
            getattr(self._agent_for_side("white" if side == "Trắng" else "black"), "name", "AI")
        )
        icon_name = "user" if is_human else "bot"
        self._blit_icon_text(
            screen,
            pygame,
            icon_name,
            16,
            self.ACCENT if is_turn else self.MUTED,
            font.render(f"{side}  ·  {name}", True, self.TEXT),
            pos=(x + 12, y + 9),
            gap=8,
        )
        clock_text = self._format_clock(clock)
        clock_surface = mono.render(clock_text, True, self.ORANGE if is_turn else self.TEXT)
        clock_box = pygame.Rect(x + width - 94, y + 6, 82, 28)
        pygame.draw.rect(screen, self.CLOCK_BG, clock_box, border_radius=6)
        screen.blit(clock_surface, clock_surface.get_rect(center=clock_box.center))

    def _check_squares(self) -> tuple[Optional[int], set[int]]:
        """Trả về (ô_vua_đang_bị_chiếu, tập_các_ô_quân_đang_chiếu)."""
        import chess

        fen = self.env.render("fen")
        if not isinstance(fen, str):
            return None, set()
        board = chess.Board(fen)
        if not board.is_check():
            return None, set()
        king_sq = board.king(board.turn)
        checker_sqs = set(board.checkers())
        return king_sq, checker_sqs

    def _draw_board(self, screen: Any, pygame: Any, board_x: int, board_y: int) -> None:
        tile = self.BOARD_SIZE // 8
        board_rect = pygame.Rect(board_x - 3, board_y - 3, self.BOARD_SIZE + 6, self.BOARD_SIZE + 6)
        pygame.draw.rect(screen, self.CARD_DARK, board_rect, border_radius=4)
        pygame.draw.rect(screen, self.BORDER_STRONG, board_rect, 2, border_radius=4)
        pieces = self._pieces()
        checked_king_sq, checker_squares = self._check_squares()
        legal_targets = {move.to_square for move in self._legal_from(self.selected_square)} if self.selected_square is not None else set()
        last_squares = set()
        if self.records:
            last = self.records[self.replay_index - 1] if self.replay_index > 0 else None
            if last is not None:
                last_squares = {last.action.from_square, last.action.to_square}
        for square in range(64):
            sx, sy = self._screen_square(square)
            rect = pygame.Rect(board_x + sx * tile, board_y + sy * tile, tile, tile)
            color = self.LIGHT if (sx + sy) % 2 == 0 else self.DARK
            pygame.draw.rect(screen, color, rect)
            if square in last_squares:
                overlay = pygame.Surface((tile, tile), pygame.SRCALPHA)
                overlay.fill((*self.LAST_MOVE, 150))
                screen.blit(overlay, rect.topleft)
            if square == checked_king_sq:
                king_overlay = pygame.Surface((tile, tile), pygame.SRCALPHA)
                king_overlay.fill((225, 38, 56, 185))
                pygame.draw.circle(king_overlay, (255, 75, 92, 235), (tile // 2, tile // 2), tile // 2 - 4)
                screen.blit(king_overlay, rect.topleft)
                pygame.draw.rect(screen, (255, 80, 95), rect, 3)
            elif square in checker_squares:
                atk_overlay = pygame.Surface((tile, tile), pygame.SRCALPHA)
                atk_overlay.fill((245, 130, 32, 175))
                screen.blit(atk_overlay, rect.topleft)
                pygame.draw.rect(screen, (255, 165, 50), rect, 3)
            if square == self.selected_square:
                pygame.draw.rect(screen, self.HIGHLIGHT, rect, 5)
            if square in legal_targets:
                pygame.draw.circle(screen, self.HIGHLIGHT, rect.center, 9)
            if square in pieces:
                symbol = pieces[square]
                if symbol in self.piece_images:
                    image = self.piece_images[symbol]
                    screen.blit(image, image.get_rect(center=rect.center))
                else:
                    font = pygame.font.SysFont("segoeuisymbol", 52)
                    glyph = {
                        "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
                        "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟",
                    }[symbol]
                    text_rect = font.render(glyph, True, (245, 248, 250)).get_rect(center=rect.center)
                    if symbol.isupper():
                        outline = (55, 65, 78)
                        for offset_x, offset_y in (
                            (-2, 0), (2, 0), (0, -2), (0, 2),
                            (-1, -1), (1, -1), (-1, 1), (1, 1),
                        ):
                            outline_text = font.render(glyph, True, outline)
                            screen.blit(
                                outline_text,
                                outline_text.get_rect(
                                    center=(text_rect.centerx + offset_x, text_rect.centery + offset_y)
                                ),
                            )
                        text = font.render(glyph, True, (250, 252, 255))
                    else:
                        text = font.render(glyph, True, (28, 34, 43))
                    screen.blit(text, text_rect)
        small = pygame.font.SysFont("segoeui", 12, bold=True)
        files = "abcdefgh" if not self.flipped else "hgfedcba"
        ranks = "12345678" if self.flipped else "87654321"
        for i, file_name in enumerate(files):
            is_light_sq = (i + 7) % 2 == 0
            coord_color = self.DARK if is_light_sq else self.LIGHT
            label = small.render(file_name, True, coord_color)
            label_rect = label.get_rect(center=(board_x + i * tile + tile // 2, board_y + self.BOARD_SIZE - 11))
            screen.blit(label, label_rect)
        for i, rank_name in enumerate(ranks):
            is_light_sq = i % 2 == 0
            coord_color = self.DARK if is_light_sq else self.LIGHT
            label = small.render(rank_name, True, coord_color)
            label_rect = label.get_rect(center=(board_x + 10, board_y + i * tile + 12))
            screen.blit(label, label_rect)

        if self.promotion_pending is not None:
            cx, cy = board_x + 150, board_y + 220
            pygame.draw.rect(screen, self.PANEL, pygame.Rect(cx - 10, cy - 10, 236, 70), border_radius=8)
            pygame.draw.rect(screen, self.BORDER_STRONG, pygame.Rect(cx - 10, cy - 10, 236, 70), 1, border_radius=8)
            for index, (symbol, glyph) in enumerate((("q", "♕"), ("r", "♖"), ("b", "♗"), ("n", "♘"))):
                rect = pygame.Rect(cx + index * 54, cy, 50, 50)
                pygame.draw.rect(screen, self.PANEL_2, rect, border_radius=5)
                screen.blit(pygame.font.SysFont("segoeui", 34).render(glyph, True, self.TEXT), rect.move(8, 2))

        if self._is_game_over() and not self.game_over_dismissed:
            self._draw_game_over_banner(screen, pygame, board_x, board_y)

    def _draw_game_over_banner(self, screen: Any, pygame: Any, board_x: int, board_y: int) -> None:
        # Hiệu ứng làm mờ bàn cờ + vòng sáng + thẻ thông báo kết quả
        elapsed = max(0.0, time.perf_counter() - self.game_over_shown_at)
        anim = min(1.0, elapsed / 0.22) if self.game_over_shown_at > 0 else 1.0

        dim = pygame.Surface((self.BOARD_SIZE, self.BOARD_SIZE), pygame.SRCALPHA)
        dim.fill((8, 12, 20, int(175 * anim)))
        screen.blit(dim, (board_x, board_y))

        result = self.resign_result if self.resign_result is not None else self.env.result()
        if result == 1.0:
            title = "CHIẾN THẮNG CHO BÊN TRẮNG!"
            score_str = "1 - 0"
            accent = self.GREEN
            badge_bg = (220, 245, 230) if self.ui_theme == "light" else (22, 78, 52)
            icon_glyph = "♔"
        elif result == -1.0:
            title = "CHIẾN THẮNG CHO BÊN ĐEN!"
            score_str = "0 - 1"
            accent = self.ACCENT
            badge_bg = (219, 234, 254) if self.ui_theme == "light" else (24, 58, 104)
            icon_glyph = "♚"
        else:
            title = "VÁN ĐẤU KẾT THÚC HÒA!"
            score_str = "½ - ½"
            accent = self.ORANGE
            badge_bg = (254, 243, 199) if self.ui_theme == "light" else (92, 64, 18)
            icon_glyph = "⚖"

        reason = (
            self.resign_reason
            if self.resign_result is not None
            else (self.env.termination_reason() or "Kết thúc ván cờ")
        )
        reason_map = {
            "checkmate": "Chiếu hết (Checkmate)",
            "stalemate": "Hòa Pat (Stalemate - Hết nước đi hợp lệ)",
            "insufficient_material": "Hòa do không đủ lực lượng chiếu hết",
            "seventyfive_moves": "Hòa theo luật 75 nước đi",
            "fivefold_repetition": "Hòa do lặp lại thế cờ 5 lần",
            "fifty_moves": "Hòa theo luật 50 nước đi",
            "threefold_repetition": "Hòa do lặp lại thế cờ 3 lần",
        }
        reason_display = reason_map.get(str(reason), str(reason))

        cx = board_x + self.BOARD_SIZE // 2
        cy = board_y + self.BOARD_SIZE // 2
        card_w, card_h = 420, 250
        card_rect = pygame.Rect(cx - card_w // 2, cy - card_h // 2, card_w, card_h)

        # Hiệu ứng viền phát sáng xung quanh hộp thoại
        glow_surface = pygame.Surface((card_w + 24, card_h + 24), pygame.SRCALPHA)
        pygame.draw.rect(
            glow_surface,
            (*accent, int(55 * anim)),
            pygame.Rect(0, 0, card_w + 24, card_h + 24),
            border_radius=18,
        )
        screen.blit(glow_surface, (card_rect.x - 12, card_rect.y - 12))

        pygame.draw.rect(screen, self.PANEL, card_rect, border_radius=14)
        pygame.draw.rect(screen, accent, card_rect, 2, border_radius=14)

        # Huy hiệu tỷ số ở đỉnh
        badge_rect = pygame.Rect(cx - 64, card_rect.y + 16, 128, 38)
        pygame.draw.rect(screen, badge_bg, badge_rect, border_radius=19)
        pygame.draw.rect(screen, accent, badge_rect, 1, border_radius=19)

        score_font = pygame.font.SysFont("consolas", 20, bold=True)
        title_font = pygame.font.SysFont("segoeui", 20, bold=True)
        sub_font = pygame.font.SysFont("segoeui", 14)
        btn_font = pygame.font.SysFont("segoeui", 14, bold=True)

        score_surf = score_font.render(f"{icon_glyph} {score_str}", True, self.TEXT)
        screen.blit(score_surf, score_surf.get_rect(center=badge_rect.center))

        title_surf = title_font.render(title, True, accent)
        screen.blit(title_surf, title_surf.get_rect(center=(cx, card_rect.y + 78)))

        reason_surf = sub_font.render(f"Lý do: {reason_display}", True, self.TEXT)
        screen.blit(reason_surf, reason_surf.get_rect(center=(cx, card_rect.y + 112)))

        moves_count = (len(self.records) + 1) // 2
        stats_surf = sub_font.render(
            f"Tổng số nước đi: {moves_count} nước ({len(self.records)} plies)",
            True,
            self.MUTED,
        )
        screen.blit(stats_surf, stats_surf.get_rect(center=(cx, card_rect.y + 140)))

        # 2 Nút hành động: Xem lại bàn cờ | Ván mới
        review_btn = pygame.Rect(card_rect.x + 28, card_rect.y + 182, 172, 42)
        new_btn = pygame.Rect(card_rect.x + 220, card_rect.y + 182, 172, 42)

        pygame.draw.rect(screen, self.PANEL_2, review_btn, border_radius=8)
        pygame.draw.rect(screen, self.BORDER_STRONG, review_btn, 1, border_radius=8)
        rev_text = btn_font.render("Xem bàn cờ", True, self.TEXT)
        screen.blit(rev_text, rev_text.get_rect(center=review_btn.center))

        pygame.draw.rect(screen, self.ACCENT, new_btn, border_radius=8)
        new_text = btn_font.render("Ván mới [N]", True, self.ACCENT_TEXT)
        screen.blit(new_text, new_text.get_rect(center=new_btn.center))

    def _draw_telemetry(self, screen: Any, pygame: Any) -> None:
        rect = pygame.Rect(self.LEFT_WIDTH + self.ARENA_WIDTH, self.TAB_HEIGHT, self.RIGHT_WIDTH, 716)
        pygame.draw.rect(screen, self.SIDEBAR, rect)
        pygame.draw.line(screen, self.BORDER, (940, 44), (940, 760), 1)
        font = pygame.font.SysFont("segoeui", 14, bold=True)
        small = pygame.font.SysFont("segoeui", 12)
        mono = pygame.font.SysFont("consolas", 12)

        screen.blit(font.render("EVALUATION & WIN PROBABILITY", True, self.MUTED), (960, 58))
        active_agent = self.ai_agent or self.agent
        stats = getattr(active_agent, "last_search_stats", {}) or {}
        raw_eval = float(stats.get("eval", 0.0))
        agent_name = getattr(active_agent, "name", "")
        is_unit_scale = any(k in agent_name for k in ("MCTS", "PUCT", "Supervised", "AlphaZero"))

        # Chuẩn hóa về đơn vị Pawn (1 Tốt = 1.00) và Centipawn để vẽ thanh Eval & tính % Thắng
        if abs(raw_eval) >= 19000.0:
            mate_plies = max(1, int(round(20000.0 - abs(raw_eval))))
            mate_moves = (mate_plies + 1) // 2
            eval_display_str = f"+M{mate_moves}" if raw_eval > 0 else f"-M{mate_moves}"
            unit_label = "MATE IN N"
            cp_equiv = 1000.0 if raw_eval > 0 else -1000.0
            win_probability = 99.9 if raw_eval > 0 else 0.1
        elif is_unit_scale:
            # MCTS / Neural Network trả về Q-value trong [-1.0, +1.0]
            q_val = max(-1.0, min(1.0, raw_eval))
            eval_display_str = f"{q_val:+.2f}"
            unit_label = "Q-VALUE [-1, +1]"
            cp_equiv = q_val * 600.0
            win_probability = 50.0 + 50.0 * q_val
        else:
            # Heuristic / Alpha-Beta trả về Centipawns (100 cp = 1.00 Pawn) -> chia 100 sang đơn vị Pawn
            pawns = raw_eval / 100.0
            eval_display_str = f"{pawns:+.2f}"
            unit_label = "PAWNS (CP / 100)"
            cp_equiv = max(-1000.0, min(1000.0, raw_eval))
            win_probability = 50.0 + 50.0 * (raw_eval / (abs(raw_eval) + 250.0))

        summary_card = pygame.Rect(952, 82, 316, 132)
        pygame.draw.rect(screen, self.SURFACE, summary_card, border_radius=9)
        pygame.draw.rect(screen, self.BORDER, summary_card, 1, border_radius=9)
        pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(968, 94, 18, 106), border_radius=5)
        fill = int(106 * ((cp_equiv + 1000.0) / 2000.0))
        fill = max(4, min(106, fill))
        bar_y = 200 - fill
        bar_color = self.GREEN if raw_eval >= 0 else (248, 113, 113)
        pygame.draw.rect(screen, bar_color, pygame.Rect(968, bar_y, 18, fill), border_radius=5)
        eval_font = pygame.font.SysFont("consolas", 20, bold=True)
        screen.blit(eval_font.render(eval_display_str, True, self.TEXT), (998, 104))
        screen.blit(small.render("EVALUATION", True, self.MUTED), (998, 132))
        screen.blit(pygame.font.SysFont("consolas", 10).render(unit_label, True, self.ACCENT), (998, 152))
        gauge = pygame.Rect(1138, 94, 112, 112)
        pygame.draw.circle(screen, self.CLOCK_BG, gauge.center, 48)
        pygame.draw.circle(screen, self.BORDER_STRONG, gauge.center, 48, 7)
        arc_angle = int(360 * max(0.0, min(1.0, win_probability / 100.0)))
        for angle in range(-90, -90 + arc_angle, 8):
            end = angle + 8
            pygame.draw.arc(screen, self.ACCENT, gauge.inflate(-12, -12),
                            angle * 3.14159 / 180, end * 3.14159 / 180, 7)
        probability_text = mono.render(f"{win_probability:.1f}%", True, self.TEXT)
        screen.blit(probability_text, probability_text.get_rect(center=(gauge.centerx, gauge.centery - 4)))
        chance_label = small.render("WIN", True, self.MUTED)
        screen.blit(chance_label, chance_label.get_rect(center=(gauge.centerx, gauge.centery + 18)))

        y = 230
        screen.blit(font.render("AI SEARCH METRICS", True, self.MUTED), (960, y))
        metrics = [
            ("NPS / SPS", f"{stats.get('nodes', 0):.0f} / {stats.get('simulations', 0):.0f}"),
            ("Search Depth", f"{stats.get('depth', 0):.0f}"),
            ("TT Hits", f"{stats.get('tt_hits', 0):.0f}"),
            ("MCTS Sims", f"{stats.get('simulations', 0):.0f}"),
            ("Latency ms", f"{stats.get('time_sec', 0) * 1000:.0f}"),
        ]
        y = 258
        for label, value in metrics:
            metric_rect = pygame.Rect(952, y, 316, 32)
            pygame.draw.rect(screen, self.SURFACE, metric_rect, border_radius=7)
            pygame.draw.rect(screen, self.BORDER, metric_rect, 1, border_radius=7)
            pygame.draw.rect(screen, self.ACCENT, pygame.Rect(952, y + 7, 3, 18), border_radius=2)
            screen.blit(small.render(label, True, self.MUTED), (964, y + 8))
            value_surface = mono.render(str(value), True, self.TEXT)
            screen.blit(value_surface, (1256 - value_surface.get_width(), y + 8))
            y += 38

        y = 445
        screen.blit(font.render("MOVE HISTORY (SAN)", True, self.MUTED), (960, y))
        total_rows = (len(self.records) + 1) // 2
        visible_rows = 7
        max_scroll = max(0, total_rows - visible_rows)
        self.move_history_scroll = max(0, min(max_scroll, self.move_history_scroll))

        if total_rows > 0:
            count_lbl = small.render(f"{self.replay_index}/{len(self.records)} plies", True, self.MUTED)
            screen.blit(count_lbl, (1264 - count_lbl.get_width(), 447))

        hist_card = pygame.Rect(952, 468, 316, 184)
        pygame.draw.rect(screen, self.CARD_DARK, hist_card, border_radius=9)
        pygame.draw.rect(screen, self.BORDER, hist_card, 1, border_radius=9)

        y = 480
        row_w = 286 if total_rows > visible_rows else 300
        for vis_idx in range(visible_rows):
            turn_idx = self.move_history_scroll + vis_idx
            if turn_idx >= total_rows:
                break
            white_idx = turn_idx * 2
            black_idx = white_idx + 1
            row = pygame.Rect(960, y - 5, row_w, 22)
            if turn_idx % 2 == 0:
                pygame.draw.rect(screen, self.SURFACE, row, border_radius=5)

            num_str = f"{turn_idx + 1}."
            screen.blit(mono.render(num_str, True, self.MUTED), (968, y))

            # Nước đi của Trắng
            w_san = self.records[white_idx].san
            w_active = self.replay_index == white_idx + 1
            w_rect = pygame.Rect(1006, y - 4, 82, 20)
            if w_active:
                pygame.draw.rect(screen, self.SELECTED_BG, w_rect, border_radius=4)
                pygame.draw.rect(screen, self.ACCENT, w_rect, 1, border_radius=4)
            screen.blit(
                mono.render(w_san, True, self.ACCENT if w_active else self.TEXT),
                (1012, y),
            )

            # Nước đi của Đen (nếu có)
            if black_idx < len(self.records):
                b_san = self.records[black_idx].san
                b_active = self.replay_index == black_idx + 1
                b_rect = pygame.Rect(1094, y - 4, 82, 20)
                if b_active:
                    pygame.draw.rect(screen, self.SELECTED_BG, b_rect, border_radius=4)
                    pygame.draw.rect(screen, self.ACCENT, b_rect, 1, border_radius=4)
                screen.blit(
                    mono.render(b_san, True, self.ACCENT if b_active else self.TEXT),
                    (1100, y),
                )
            y += 23

        # Thanh cuộn dọc (Scrollbar) bên phải khung MOVE HISTORY
        sb_track = pygame.Rect(1254, 476, 8, 168)
        pygame.draw.rect(screen, self.CLOCK_BG, sb_track, border_radius=4)
        if total_rows > visible_rows:
            thumb_h = max(24, int(sb_track.height * (visible_rows / float(total_rows))))
            thumb_y = sb_track.y + int(
                (sb_track.height - thumb_h) * (self.move_history_scroll / float(max(1, max_scroll)))
            )
            pygame.draw.rect(
                screen,
                self.ACCENT,
                pygame.Rect(sb_track.x, thumb_y, sb_track.width, thumb_h),
                border_radius=4,
            )
        else:
            pygame.draw.rect(
                screen,
                self.PANEL_3,
                sb_track,
                border_radius=4,
            )

        replay_y = 675
        pause_label = "▶" if self.paused else "||"
        labels = ["|<", "<", pause_label, ">", ">|"]
        for index, label in enumerate(labels):
            rect = pygame.Rect(952 + index * 64, replay_y, 58, 34)
            is_pause_btn = index == 2
            bg_color = (
                self.SELECTED_BG
                if (is_pause_btn and self.paused)
                else self.SURFACE
            )
            border_color = (
                self.ORANGE
                if (is_pause_btn and self.paused)
                else (self.ACCENT if is_pause_btn and self.game_mode == "ai_ai" else self.BORDER)
            )
            pygame.draw.rect(screen, bg_color, rect, border_radius=7)
            pygame.draw.rect(screen, border_color, rect, 2 if (is_pause_btn and self.paused) else 1, border_radius=7)
            text_color = self.ORANGE if (is_pause_btn and self.paused) else self.TEXT
            if is_pause_btn:
                icon = self._get_icon(pygame, "play" if self.paused else "square-pause", 16, text_color)
                if icon is not None:
                    screen.blit(icon, icon.get_rect(center=rect.center))
                else:
                    label_surface = mono.render(label, True, text_color)
                    screen.blit(label_surface, label_surface.get_rect(center=rect.center))
            else:
                label_surface = mono.render(label, True, text_color)
                screen.blit(label_surface, label_surface.get_rect(center=rect.center))

    def _draw_modal(self, screen: Any, pygame: Any) -> None:
        overlay = pygame.Surface(self.WINDOW_SIZE, pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 175))
        screen.blit(overlay, (0, 0))
        mx, my, w, h = 340, 115, 600, 500
        rect = pygame.Rect(mx, my, w, h)
        pygame.draw.rect(screen, self.PANEL, rect, border_radius=12)
        pygame.draw.rect(screen, self.BORDER_STRONG, rect, 2, border_radius=12)
        font = pygame.font.SysFont("segoeui", 20, bold=True)
        sec_font = pygame.font.SysFont("segoeui", 14, bold=True)
        small = pygame.font.SysFont("segoeui", 13)
        mono = pygame.font.SysFont("consolas", 12, bold=True)

        self._blit_icon_text(
            screen, pygame, "settings", 20, self.ACCENT,
            font.render("THIẾT LẬP VÁN ĐẤU MỚI", True, self.TEXT),
            pos=(mx + 24, my + 18), gap=9,
        )

        # Nút Đổi bên Trắng <-> Đen nhanh
        swap_btn = pygame.Rect(mx + 445, my + 18, 130, 28)
        pygame.draw.rect(screen, self.PANEL_2, swap_btn, border_radius=6)
        pygame.draw.rect(screen, self.BORDER, swap_btn, 1, border_radius=6)
        swap_lbl = small.render("Đổi Trắng/Đen", True, self.ACCENT)
        self._blit_icon_text(
            screen, pygame, "refresh-cw", 13, self.ACCENT,
            swap_lbl, center_rect=swap_btn, gap=6,
        )

        participants = ["human"] + list_full_board_agents()
        short_names = {
            "human": "Người chơi",
            "level1": "L1 · Random",
            "level2": "L2 · Heuristic",
            "level3": "L3 · Alpha-Beta",
            "level4": "L4 · MCTS UCT",
            "level5": "L5 · ResNet",
            "level7": "L7 · PUCT",
            "level8": "L8 · AlphaZero",
        }

        # 1. Chọn hai bên Trắng & Đen bằng Hộp thoại trượt (Scrollable Dropdown)
        screen.blit(sec_font.render("1. Chọn Bên TRẮNG (Đi trước):", True, self.MUTED), (mx + 24, my + 62))
        screen.blit(sec_font.render("2. Chọn Bên ĐEN (Đi sau):", True, self.MUTED), (mx + 316, my + 62))

        for side_key, box_x, current_pid in (
            ("white", mx + 24, self.modal_white_side),
            ("black", mx + 316, self.modal_black_side),
        ):
            is_open = self.modal_dropdown_open == side_key
            box_rect = pygame.Rect(box_x, my + 88, 260, 40)
            is_hover = box_rect.collidepoint(self.mouse_pos)
            box_bg = self.SELECTED_BG if is_open else (self.SURFACE_HOVER if is_hover else self.PANEL_2)
            box_border = self.ACCENT if (is_open or is_hover) else self.BORDER_STRONG
            pygame.draw.rect(screen, box_bg, box_rect, border_radius=7)
            pygame.draw.rect(
                screen,
                box_border,
                box_rect,
                2 if is_open else 1,
                border_radius=7,
            )
            label_str = short_names.get(current_pid, current_pid)
            p_icon = "user" if current_pid == "human" else "bot"
            self._blit_icon_text(
                screen, pygame, p_icon, 15, self.ACCENT if (is_open or is_hover) else self.MUTED,
                sec_font.render(label_str, True, self.TEXT),
                pos=(box_x + 14, my + 98), gap=7,
            )
            arrow = "▲" if is_open else "▼"
            screen.blit(small.render(arrow, True, self.ACCENT if (is_open or is_hover) else self.MUTED), (box_x + 236, my + 100))

        # 3. Đồng hồ thi đấu
        screen.blit(sec_font.render("3. Đồng hồ ván đấu (Phút + Giây cộng thêm):", True, self.MUTED), (mx + 24, my + 160))
        options = [(0, 0), (60, 0), (180, 2), (300, 0), (600, 5), (900, 10), (1800, 20)]
        for index, (base, inc) in enumerate(options):
            col, row = index % 4, index // 4
            button = pygame.Rect(mx + 24 + col * 140, my + 186 + row * 36, 132, 30)
            selected = self.modal_base == base and self.modal_increment == inc
            pygame.draw.rect(screen, self.SELECTED_BG if selected else self.PANEL_2, button, border_radius=6)
            pygame.draw.rect(screen, self.ACCENT if selected else self.BORDER, button, 2 if selected else 1, border_radius=6)
            label = "Không giới hạn (∞)" if base == 0 else f"{base // 60}p + {inc}s"
            lbl_surf = small.render(label, True, self.TEXT if selected else self.MUTED)
            screen.blit(lbl_surf, lbl_surf.get_rect(center=button.center))

        # 4. Ngân sách AI & Thanh trượt đa mức độ
        screen.blit(sec_font.render("4. Ngân sách suy nghĩ cho Agent:", True, self.MUTED), (mx + 24, my + 272))
        time_btn = pygame.Rect(mx + 24, my + 298, 260, 32)
        work_btn = pygame.Rect(mx + 304, my + 298, 272, 32)
        is_time = self.modal_budget == "time"
        pygame.draw.rect(screen, self.SELECTED_BG if is_time else self.PANEL_2, time_btn, border_radius=6)
        pygame.draw.rect(screen, self.ACCENT if is_time else self.BORDER, time_btn, 2 if is_time else 1, border_radius=6)
        pygame.draw.rect(screen, self.SELECTED_BG if not is_time else self.PANEL_2, work_btn, border_radius=6)
        pygame.draw.rect(screen, self.ACCENT if not is_time else self.BORDER, work_btn, 2 if not is_time else 1, border_radius=6)
        t_lbl = small.render(f"Giới hạn Thời gian ({self.modal_time:.1f}s / nước)", True, self.TEXT if is_time else self.MUTED)
        w_lbl = small.render(f"Giới hạn Số nước duyệt ({self.modal_workload} Nodes/Sims)", True, self.TEXT if not is_time else self.MUTED)
        screen.blit(t_lbl, t_lbl.get_rect(center=time_btn.center))
        screen.blit(w_lbl, w_lbl.get_rect(center=work_btn.center))

        # Vẽ thanh trượt trong Modal
        steps = self.TIME_STEPS if is_time else self.WORKLOAD_STEPS
        curr_val = self.modal_time if is_time else self.modal_workload
        val_str = f"{self.modal_time:.1f}s" if is_time else f"{self.modal_workload}"
        slider_box = pygame.Rect(mx + 24, my + 340, 552, 46)
        pygame.draw.rect(screen, self.SURFACE, slider_box, border_radius=8)
        pygame.draw.rect(screen, self.BORDER, slider_box, 1, border_radius=8)
        screen.blit(small.render("Mức độ:" if is_time else "Số Nodes/Sims:", True, self.MUTED), (mx + 36, my + 353))
        screen.blit(mono.render(val_str, True, self.ACCENT), (mx + 118, my + 354))

        track_x = mx + 170
        track_w = 395
        track_y = my + 362
        pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(track_x, track_y - 3, track_w, 6), border_radius=3)
        best_idx = min(range(len(steps)), key=lambda i: abs(float(steps[i]) - float(curr_val)))
        ratio = best_idx / float(max(1, len(steps) - 1))
        fill_w = int(track_w * ratio)
        if fill_w > 0:
            pygame.draw.rect(screen, self.ACCENT, pygame.Rect(track_x, track_y - 3, fill_w, 6), border_radius=3)
        for i, step_v in enumerate(steps):
            tx = track_x + int(track_w * (i / float(max(1, len(steps) - 1))))
            pygame.draw.circle(screen, self.ACCENT if i <= best_idx else self.BORDER_STRONG, (tx, track_y), 4)
            step_str = f"{step_v:g}s" if is_time else (f"{step_v // 1000}k" if step_v >= 1000 and step_v % 1000 == 0 else str(step_v))
            s_lbl = pygame.font.SysFont("consolas", 10).render(step_str, True, self.ACCENT if i == best_idx else self.MUTED)
            screen.blit(s_lbl, s_lbl.get_rect(center=(tx, track_y + 14)))
        knob_x = track_x + fill_w
        pygame.draw.circle(screen, self.SURFACE, (knob_x, track_y), 7)
        pygame.draw.circle(screen, self.ACCENT, (knob_x, track_y), 7, 2)

        cancel = pygame.Rect(mx + 60, my + 426, 180, 44)
        start = pygame.Rect(mx + 340, my + 426, 200, 44)
        pygame.draw.rect(screen, self.PANEL_2, cancel, border_radius=8)
        pygame.draw.rect(screen, self.BORDER, cancel, 1, border_radius=8)
        pygame.draw.rect(screen, self.ACCENT, start, border_radius=8)
        c_lbl = sec_font.render("Hủy [Esc]", True, self.TEXT)
        s_lbl = sec_font.render("Bắt đầu ván đấu", True, self.ACCENT_TEXT)
        screen.blit(c_lbl, c_lbl.get_rect(center=cancel.center))
        screen.blit(s_lbl, s_lbl.get_rect(center=start.center))

        # Vẽ danh sách thả xuống có thanh cuộn trượt (nằm đè lên trên cùng khi đang mở)
        if self.modal_dropdown_open is not None:
            drop_x = mx + (24 if self.modal_dropdown_open == "white" else 316)
            drop_y = my + 132
            visible_rows = 5
            row_h = 34
            list_h = visible_rows * row_h
            current_pid = self.modal_white_side if self.modal_dropdown_open == "white" else self.modal_black_side

            drop_rect = pygame.Rect(drop_x, drop_y, 260, list_h)
            pygame.draw.rect(screen, self.CARD_DARK, drop_rect, border_radius=8)
            pygame.draw.rect(screen, self.ACCENT, drop_rect, 2, border_radius=8)

            visible_slice = participants[self.modal_dropdown_scroll : self.modal_dropdown_scroll + visible_rows]
            for r_idx, pid in enumerate(visible_slice):
                item_rect = pygame.Rect(drop_x + 4, drop_y + r_idx * row_h + 3, 238, row_h - 6)
                is_sel = pid == current_pid
                is_hover = item_rect.collidepoint(self.mouse_pos)
                if is_sel:
                    pygame.draw.rect(screen, self.SELECTED_BG, item_rect, border_radius=6)
                elif is_hover:
                    pygame.draw.rect(screen, self.SURFACE_HOVER, item_rect, border_radius=6)
                    pygame.draw.rect(screen, self.ACCENT, item_rect, 1, border_radius=6)
                p_icon = "user" if pid == "human" else "bot"
                txt_color = self.ACCENT if (is_sel or is_hover) else self.TEXT
                lbl = small.render(short_names.get(pid, pid), True, txt_color)
                self._blit_icon_text(
                    screen, pygame, p_icon, 13, txt_color if (is_sel or is_hover) else self.MUTED,
                    lbl, pos=(item_rect.x + 10, item_rect.y + 5), gap=7,
                )

            # Thanh cuộn (Scrollbar) bên phải hộp thoại trượt
            max_scroll = max(1, len(participants) - visible_rows)
            sb_track = pygame.Rect(drop_x + 246, drop_y + 6, 8, list_h - 12)
            pygame.draw.rect(screen, self.CLOCK_BG, sb_track, border_radius=4)
            thumb_h = max(24, int(sb_track.height * (visible_rows / float(len(participants)))))
            thumb_y = sb_track.y + int((sb_track.height - thumb_h) * (self.modal_dropdown_scroll / float(max_scroll)))
            pygame.draw.rect(screen, self.ACCENT, pygame.Rect(sb_track.x, thumb_y, 8, thumb_h), border_radius=4)

    def _append_lab_log(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.lab_logs.append(f"[{stamp}] {text}")
        if len(self.lab_logs) > 250:
            self.lab_logs = self.lab_logs[-250:]

    def _list_figure_files(self) -> list[tuple[str, Path]]:
        sandbox_dir = self.lab_figures_dir
        report_dir = Path("results/figures")
        names = [
            ("Ablation 1A: Progressive", "ablation1_progressive.png"),
            ("Ablation 1B: Depth", "ablation1_depth_sensitivity.png"),
            ("Ablation 2: MCTS Curve", "ablation2_mcts_sensitivity.png"),
            ("Cấp 6 RL: Learning Curve", "rl_krk_learning_curve.png"),
            ("Cấp 5 SL: Loss & Acc", "fig_level5_training_curves.png"),
            ("Cấp 8 AZ: Self-Play Gating", "fig_level8_selfplay_gating.png"),
            ("Round-Robin 7×7 (4.200 ván)", "fig_round_robin_7x7_200.png"),
            ("Dual-Mode: WL vs TC", "fig_dual_mode_200games.png"),
        ]
        resolved: list[tuple[str, Path]] = []
        for title, fname in names:
            p_sandbox = sandbox_dir / fname
            p_report = report_dir / fname
            if p_sandbox.exists():
                resolved.append((title, p_sandbox))
            elif p_report.exists():
                resolved.append((title, p_report))
        return resolved

    def _regenerate_matplotlib_figures(self) -> None:
        """Dùng thư viện Matplotlib vẽ biểu đồ từ kết quả thí nghiệm hiện tại ra results/ui_sandbox/figures/ (độc lập với results/figures/ của báo cáo)."""
        try:
            from scripts.reproduce_experiment import (
                _plot_ablation1,
                _plot_ablation2,
                _plot_arena_matchup,
                _plot_dual_mode,
                _plot_rl_krk,
                _plot_round_robin_7x7,
                _plot_selfplay_gating,
                _plot_sl_training,
            )

            out_dir = self.lab_figures_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            if "ablation1" in self.lab_results:
                _plot_ablation1(self.lab_results["ablation1"], out_dir, theme="dark")
            if "ablation2" in self.lab_results:
                _plot_ablation2(self.lab_results["ablation2"], out_dir, theme="dark")
            if "rl_krk" in self.lab_results:
                _plot_rl_krk(self.lab_results["rl_krk"], out_dir, theme="dark")
            if "arena" in self.lab_results:
                _plot_arena_matchup(self.lab_results["arena"], out_dir)
                if "leaderboard" in self.lab_results["arena"] and not (out_dir / "fig_round_robin_7x7_200.png").exists():
                    _plot_round_robin_7x7(self.lab_results["arena"], out_dir)
            if "dual_mode" in self.lab_results:
                _plot_dual_mode(self.lab_results["dual_mode"], out_dir, theme="dark")
            sl_p = Path("results/training/sl_training_metrics.json")
            if sl_p.exists() and not (out_dir / "fig_level5_training_curves.png").exists():
                _plot_sl_training(json.loads(sl_p.read_text(encoding="utf-8")), out_dir)
            sp_p = Path("results/training/selfplay_metrics.json")
            if sp_p.exists() and not (out_dir / "fig_level8_selfplay_gating.png").exists():
                _plot_selfplay_gating(json.loads(sp_p.read_text(encoding="utf-8")), out_dir)
            self.lab_figure_cache.clear()
        except Exception as exc:
            self._append_lab_log(f"Không thể vẽ Matplotlib: {exc}")

    def _get_matplotlib_surface(self, filename: str, pygame: Any, max_w: int = 860, max_h: int = 300) -> Optional[Any]:
        """Nạp và scale mượt ảnh biểu đồ Matplotlib từ results/ui_sandbox/figures/ (hoặc fallback về results/figures/)."""
        fig_path = self.lab_figures_dir / filename
        if not fig_path.exists():
            self._regenerate_matplotlib_figures()
        if not fig_path.exists():
            fig_path = Path("results/figures") / filename
        if not fig_path.exists():
            return None
        cache_key = f"{fig_path}_{max_w}x{max_h}"
        if cache_key not in self.lab_figure_cache:
            try:
                img = pygame.image.load(str(fig_path))
                iw, ih = img.get_size()
                scale = min(max_w / float(max(1, iw)), max_h / float(max(1, ih)))
                new_size = (max(1, int(iw * scale)), max(1, int(ih * scale)))
                self.lab_figure_cache[cache_key] = pygame.transform.smoothscale(img, new_size)
            except Exception:
                return None
        surf = self.lab_figure_cache.get(cache_key)
        return surf if not isinstance(surf, str) else None

    def _load_existing_lab_results(self) -> None:
        arena_candidates = [
            Path("results/round_robin_200/summary_7x7_200.json"),
            Path("results/round_robin_200/summary_6x6_200.json"),
            Path("results/full_leaderboard/summary.json"),
            Path("results/round_robin/tournament_summary.json"),
            Path("results/tournament_summary.json"),
        ]
        arena_path = next((p for p in arena_candidates if p.exists()), arena_candidates[-1])
        mapping = {
            "arena": arena_path,
            "ablation1": Path("results/ablation1/ablation1_results.json"),
            "ablation2": Path("results/ablation2/ablation2_results.json"),
            "rl_krk": Path("results/training/krk_learning_curve.json"),
            "dual_mode": Path("results/dual_mode_200/dual_mode_200_summary.json"),
        }
        loaded = []
        for key, file_path in mapping.items():
            if file_path.exists():
                try:
                    self.lab_results[key] = json.loads(file_path.read_text(encoding="utf-8"))
                    loaded.append(file_path.name)
                except Exception:
                    continue
        self._regenerate_matplotlib_figures()
        if loaded:
            self._append_lab_log(f"Đã nạp dữ liệu & vẽ biểu đồ Matplotlib: {', '.join(loaded)}")

    def _draw_lab_tab(self, screen: Any, pygame: Any) -> None:
        self._draw_background_layer(screen, pygame, pygame.Rect(340, 44, 940, 716))
        pygame.draw.rect(screen, self.SIDEBAR, pygame.Rect(0, 44, 340, 716))
        pygame.draw.line(screen, self.BORDER, (339, 44), (339, 760), 1)
        font = pygame.font.SysFont("segoeui", 15, bold=True)
        sec_font = pygame.font.SysFont("segoeui", 13, bold=True)
        small = pygame.font.SysFont("segoeui", 12)
        mono = pygame.font.SysFont("consolas", 12)

        # --- CỘT TRÁI: 1. KỊCH BẢN THÍ NGHIỆM ---
        screen.blit(font.render("1. KỊCH BẢN THÍ NGHIỆM", True, self.MUTED), (18, 56))
        scenarios = [
            ("arena", "trophy", "Đấu Cặp / Giải Đấu (Arena)"),
        ]
        for index, (key, icon_name, label) in enumerate(scenarios):
            y = 86 + index * 40
            selected = self.lab_scenario == key
            card = pygame.Rect(18, y, 304, 34)
            pygame.draw.rect(
                screen,
                self.SELECTED_BG if selected else self.SURFACE,
                card,
                border_radius=7,
            )
            pygame.draw.rect(
                screen,
                self.ACCENT if selected else self.BORDER,
                card,
                2 if selected else 1,
                border_radius=7,
            )
            txt_color = self.TEXT if selected else self.MUTED
            self._blit_icon_text(
                screen, pygame, icon_name, 15, self.ACCENT if selected else self.MUTED,
                sec_font.render(label, True, txt_color),
                pos=(28, y + 8), gap=8,
            )
            if selected:
                pygame.draw.rect(
                    screen,
                    self.ACCENT,
                    pygame.Rect(310, y + 8, 5, 18),
                    border_radius=2,
                )

        # --- CỘT TRÁI: 2. THIẾT LẬP THAM SỐ (SETUP PANEL) ---
        screen.blit(font.render("2. THIẾT LẬP THAM SỐ (SETUP)", True, self.MUTED), (18, 252))
        setup_card = pygame.Rect(14, 276, 312, 266)
        pygame.draw.rect(screen, self.CARD_DARK, setup_card, border_radius=9)
        pygame.draw.rect(screen, self.BORDER, setup_card, 1, border_radius=9)

        short_names = {
            "level1": "L1 · Random",
            "level2": "L2 · Heuristic",
            "level3": "L3 · Alpha-Beta",
            "level4": "L4 · MCTS UCT",
            "level5": "L5 · ResNet",
            "level7": "L7 · PUCT",
            "level8": "L8 · AlphaZero",
        }

        if self.lab_scenario == "arena":
            screen.blit(small.render("Chọn Agent A:", True, self.MUTED), (20, 279))
            screen.blit(small.render("Chọn Agent B:", True, self.MUTED), (176, 279))
            for key_ab, bx, aid in (("a", 18, self.lab_agent_a), ("b", 176, self.lab_agent_b)):
                is_open = self.lab_dropdown_open == key_ab
                d_rect = pygame.Rect(bx, 296, 146, 30)
                pygame.draw.rect(screen, self.SELECTED_BG if is_open else self.SURFACE, d_rect, border_radius=6)
                pygame.draw.rect(screen, self.ACCENT if is_open else self.BORDER, d_rect, 1, border_radius=6)
                screen.blit(small.render(short_names.get(aid, aid), True, self.TEXT), (bx + 8, 303))
                screen.blit(small.render("▲" if is_open else "▼", True, self.ACCENT), (bx + 128, 303))

            screen.blit(small.render("Số ván đấu (đối xứng 2 màu):", True, self.MUTED), (20, 336))
            game_opts = [4, 10, 20, 50, 100]
            for idx, g_num in enumerate(game_opts):
                btn = pygame.Rect(18 + idx * 61, 356, 57, 28)
                sel = self.lab_num_games == g_num
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=5)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=5)
                lbl = mono.render(str(g_num), True, self.TEXT if sel else self.MUTED)
                screen.blit(lbl, lbl.get_rect(center=btn.center))

            screen.blit(small.render("Chế độ Ngân sách:", True, self.MUTED), (20, 392))
            for b_mode, b_lbl, bx in (("workload", "Workload (Nodes/Sims)", 18), ("time", "Time Limit (s)", 176)):
                sel = self.lab_budget_mode == b_mode
                btn = pygame.Rect(bx, 412, 146, 26)
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=5)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=5)
                lbl = small.render(b_lbl, True, self.TEXT if sel else self.MUTED)
                screen.blit(lbl, lbl.get_rect(center=btn.center))

            is_time = self.lab_budget_mode == "time"
            self._draw_slider_control(
                screen, pygame, small, mono,
                x=18, y=444, width=304,
                title="Thời gian / nước" if is_time else "Số Nodes / Sims",
                value_text=f"{self.lab_time_limit:.1f}s" if is_time else f"{self.lab_workload}",
                steps=self.TIME_STEPS if is_time else self.WORKLOAD_STEPS,
                current_val=self.lab_time_limit if is_time else self.lab_workload,
                active=True,
            )

            screen.blit(small.render("Workers:", True, self.MUTED), (20, 512))
            for idx, w_num in enumerate((1, 2, 4)):
                btn = pygame.Rect(110 + idx * 70, 506, 62, 28)
                sel = self.lab_workers == w_num
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=5)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=5)
                lbl = mono.render(f"{w_num} CPU", True, self.TEXT if sel else self.MUTED)
                screen.blit(lbl, lbl.get_rect(center=btn.center))

        elif self.lab_scenario == "ablation1":
            screen.blit(small.render("Số thế cờ chiến thuật WAC (tối đa 50):", True, self.MUTED), (20, 280))
            for idx, p_num in enumerate((5, 10, 25, 50)):
                btn = pygame.Rect(18 + idx * 76, 300, 70, 30)
                sel = self.lab_ab1_positions == p_num
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=6)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=6)
                lbl = mono.render(f"{p_num} FEN", True, self.TEXT if sel else self.MUTED)
                screen.blit(lbl, lbl.get_rect(center=btn.center))

            screen.blit(small.render("Độ sâu cơ sở (Base Depth d):", True, self.MUTED), (20, 342))
            for idx, d_num in enumerate((2, 3, 4)):
                btn = pygame.Rect(18 + idx * 102, 362, 96, 30)
                sel = self.lab_ab1_depth == d_num
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=6)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=6)
                lbl = mono.render(f"Depth d = {d_num}", True, self.TEXT if sel else self.MUTED)
                screen.blit(lbl, lbl.get_rect(center=btn.center))

            chk_rect = pygame.Rect(18, 418, 304, 32)
            pygame.draw.rect(
                screen,
                self.SELECTED_BG if self.lab_ab1_skip_minimax else self.SURFACE,
                chk_rect,
                border_radius=6,
            )
            pygame.draw.rect(screen, self.ACCENT if self.lab_ab1_skip_minimax else self.BORDER, chk_rect, 1, border_radius=6)
            chk_mark = "☑" if self.lab_ab1_skip_minimax else "☐"
            screen.blit(small.render(f"{chk_mark} Bỏ qua Config_A (Minimax thuần) để chạy nhanh", True, self.TEXT), (26, 426))
            screen.blit(small.render("Đánh giá Config_A -> Config_D trên WAC.001..050", True, self.MUTED), (20, 470))
            screen.blit(small.render("Đo: Tactical Accuracy, Nodes Reduced %, Latency", True, self.MUTED), (20, 492))

        elif self.lab_scenario == "ablation2":
            screen.blit(small.render("Số khai cuộc mỗi mức N_sim (x2 ván):", True, self.MUTED), (20, 280))
            for idx, op_num in enumerate((2, 5, 10, 25)):
                btn = pygame.Rect(18 + idx * 76, 300, 70, 30)
                sel = self.lab_ab2_openings == op_num
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=6)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=6)
                lbl = mono.render(f"{op_num * 2} ván", True, self.TEXT if sel else self.MUTED)
                screen.blit(lbl, lbl.get_rect(center=btn.center))

            screen.blit(small.render("Tập mốc ngân sách mô phỏng N_sim:", True, self.MUTED), (20, 342))
            for p_key, p_lbl, bx in (("fast", "Nhanh [50, 100, 200]", 18), ("full", "Đầy đủ [50..1000]", 176)):
                sel = self.lab_ab2_Preset == p_key
                btn = pygame.Rect(bx, 362, 146, 30)
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=6)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=6)
                lbl = small.render(p_lbl, True, self.TEXT if sel else self.MUTED)
                screen.blit(lbl, lbl.get_rect(center=btn.center))

            screen.blit(small.render("Workers:", True, self.MUTED), (20, 430))
            for idx, w_num in enumerate((1, 2, 4)):
                btn = pygame.Rect(110 + idx * 70, 424, 62, 28)
                sel = self.lab_workers == w_num
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=5)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=5)
                lbl = mono.render(f"{w_num} CPU", True, self.TEXT if sel else self.MUTED)
                screen.blit(lbl, lbl.get_rect(center=btn.center))
            screen.blit(small.render("Đo đường cong điểm S của MCTS theo N_sim", True, self.MUTED), (20, 474))

        elif self.lab_scenario == "rl_krk":
            screen.blit(small.render("Số Episodes Tabular Q-Learning / cờ tàn:", True, self.MUTED), (20, 280))
            for idx, ep_num in enumerate((500, 1000, 2500, 5000)):
                btn = pygame.Rect(18 + idx * 76, 300, 70, 30)
                sel = self.lab_rl_episodes == ep_num
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=6)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=6)
                lbl = mono.render(str(ep_num), True, self.TEXT if sel else self.MUTED)
                screen.blit(lbl, lbl.get_rect(center=btn.center))

            screen.blit(small.render("Số Episodes Policy Gradient (REINFORCE KRK):", True, self.MUTED), (20, 342))
            for idx, rf_num in enumerate((100, 500, 1000, 3000)):
                btn = pygame.Rect(18 + idx * 76, 362, 70, 30)
                sel = self.lab_rl_reinforce == rf_num
                pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=6)
                pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=6)
                lbl = mono.render(str(rf_num), True, self.TEXT if sel else self.MUTED)
                screen.blit(lbl, lbl.get_rect(center=btn.center))

            screen.blit(small.render("Cờ tàn huấn luyện: KQK -> KRK -> KPK (Curriculum)", True, self.MUTED), (20, 416))
            screen.blit(small.render("Lưu Q-Table sandbox: results/ui_sandbox/l6_qtable.pkl", True, self.MUTED), (20, 440))
            screen.blit(small.render("Lưu Log sandbox: results/ui_sandbox/krk_curve.json", True, self.MUTED), (20, 464))

        # --- CỘT TRÁI: 3. TIẾN ĐỘ & NÚT ĐIỀU KHIỂN ---
        progress_width = int(304 * max(0.0, min(1.0, self.lab_progress)))
        pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(18, 554, 304, 18), border_radius=9)
        pygame.draw.rect(screen, self.BORDER, pygame.Rect(18, 554, 304, 18), 1, border_radius=9)
        if progress_width > 0:
            pygame.draw.rect(
                screen,
                self.ORANGE if self.lab_running else self.GREEN,
                pygame.Rect(18, 554, progress_width, 18),
                border_radius=9,
            )
        status_line = f"{int(self.lab_progress * 100):3d}%  {self.lab_message}"
        screen.blit(mono.render(status_line[:38], True, self.TEXT), (18, 578))

        run_btn = pygame.Rect(18, 610, 196, 40)
        stop_btn = pygame.Rect(222, 610, 100, 40)
        load_btn = pygame.Rect(18, 658, 304, 34)

        pygame.draw.rect(screen, (52, 92, 140) if self.lab_running else self.ACCENT, run_btn, border_radius=7)
        pygame.draw.rect(screen, (180, 74, 74), stop_btn, border_radius=7)
        pygame.draw.rect(screen, self.SURFACE, load_btn, border_radius=7)
        pygame.draw.rect(screen, self.BORDER_STRONG, load_btn, 1, border_radius=7)

        r_txt = sec_font.render("Đang chạy..." if self.lab_running else "Chạy thực nghiệm", True, self.ACCENT_TEXT)
        s_txt = sec_font.render("Dừng", True, (255, 255, 255))
        l_txt = small.render("Nạp lại kết quả có sẵn từ results/", True, self.ACCENT)
        self._blit_icon_text(
            screen, pygame, "refresh-cw" if self.lab_running else "play", 15, self.ACCENT_TEXT,
            r_txt, center_rect=run_btn, gap=7,
        )
        self._blit_icon_text(
            screen, pygame, "power", 14, (255, 255, 255),
            s_txt, center_rect=stop_btn, gap=6,
        )
        self._blit_icon_text(
            screen, pygame, "upload", 14, self.ACCENT,
            l_txt, center_rect=load_btn, gap=7,
        )

        # --- Vẽ Dropdown chọn Agent A / B nếu đang mở ---
        if self.lab_dropdown_open is not None and self.lab_scenario == "arena":
            drop_x = 18 if self.lab_dropdown_open == "a" else 176
            drop_y = 328
            visible_rows = 5
            row_h = 28
            list_h = visible_rows * row_h
            curr_aid = self.lab_agent_a if self.lab_dropdown_open == "a" else self.lab_agent_b
            d_box = pygame.Rect(drop_x, drop_y, 146, list_h)
            pygame.draw.rect(screen, self.TAB_INACTIVE, d_box, border_radius=7)
            pygame.draw.rect(screen, self.ACCENT, d_box, 2, border_radius=7)
            vis_agents = self.lab_agents[self.lab_dropdown_scroll : self.lab_dropdown_scroll + visible_rows]
            for r_i, aid in enumerate(vis_agents):
                row_rect = pygame.Rect(drop_x + 3, drop_y + r_i * row_h + 2, 130, row_h - 4)
                if aid == curr_aid:
                    pygame.draw.rect(screen, self.SELECTED_BG, row_rect, border_radius=5)
                screen.blit(
                    small.render(short_names.get(aid, aid), True, self.ACCENT if aid == curr_aid else self.TEXT),
                    (row_rect.x + 6, row_rect.y + 4),
                )
            max_sc = max(1, len(self.lab_agents) - visible_rows)
            sb = pygame.Rect(drop_x + 136, drop_y + 4, 6, list_h - 8)
            pygame.draw.rect(screen, self.CLOCK_BG, sb, border_radius=3)
            th_h = max(18, int(sb.height * (visible_rows / float(len(self.lab_agents)))))
            th_y = sb.y + int((sb.height - th_h) * (self.lab_dropdown_scroll / float(max_sc)))
            pygame.draw.rect(screen, self.ACCENT, pygame.Rect(sb.x, th_y, 6, th_h), border_radius=3)

        # --- KHUNG PHẢI: THANH SUB-TABS & BẢNG KẾT QUẢ / BIỂU ĐỒ ---
        pygame.draw.rect(screen, self.SIDEBAR, pygame.Rect(340, 44, 940, 44))
        view_tabs = [
            ("figures", "palette", "Biểu đồ"),
            ("logs", "database", "Nhật ký"),
        ]
        for index, (key, icon_name, title_v) in enumerate(view_tabs):
            rect = pygame.Rect(354 + index * 190, 50, 180, 32)
            selected = self.lab_view == key
            pygame.draw.rect(
                screen,
                self.SELECTED_BG if selected else self.SURFACE,
                rect,
                border_radius=7,
            )
            pygame.draw.rect(
                screen,
                self.ACCENT if selected else self.BORDER,
                rect,
                2 if selected else 1,
                border_radius=7,
            )
            txt_color = self.TEXT if selected else self.MUTED
            lbl_v = small.render(title_v, True, txt_color)
            self._blit_icon_text(
                screen, pygame, icon_name, 14, self.ACCENT if selected else self.MUTED,
                lbl_v, center_rect=rect, gap=6,
            )

        self._draw_lab_right_content(screen, pygame, font, sec_font, small, mono)

    def _get_mini_pieces(self, pygame: Any, target_px: int) -> dict[str, Any]:
        cache_key = (self.piece_set, target_px)
        if cache_key in self._mini_piece_cache:
            return self._mini_piece_cache[cache_key]
        piece_dir = Path(__file__).resolve().parent / "assets" / "piece" / self.piece_set
        names = {
            "K": "wK", "Q": "wQ", "R": "wR", "B": "wB", "N": "wN", "P": "wP",
            "k": "bK", "q": "bQ", "r": "bR", "b": "bB", "n": "bN", "p": "bP",
        }
        has_display = pygame.display.get_surface() is not None
        images: dict[str, Any] = {}
        for symbol, fname in names.items():
            for suffix in (".png", ".svg"):
                p = piece_dir / f"{fname}{suffix}"
                if p.exists():
                    try:
                        img = pygame.image.load(str(p))
                        if has_display:
                            img = img.convert_alpha()
                        images[symbol] = pygame.transform.smoothscale(img, (target_px, target_px))
                        break
                    except Exception:
                        continue
        self._mini_piece_cache[cache_key] = images
        return images

    def _render_mini_board(
        self,
        pygame: Any,
        fen: str,
        last_move_uci: Optional[str],
        board_px: int = 136,
    ) -> Any:
        key = (fen, last_move_uci, self.LIGHT, self.DARK, self.piece_set, board_px)
        if key in self._mini_board_cache:
            return self._mini_board_cache[key]
        import chess

        tile = board_px // 8
        actual = tile * 8
        surf = pygame.Surface((actual, actual))
        board = chess.Board(fen)
        last_sqs: set[int] = set()
        if last_move_uci:
            try:
                mv = chess.Move.from_uci(last_move_uci)
                last_sqs = {mv.from_square, mv.to_square}
            except Exception:
                pass
        pieces = self._get_mini_pieces(pygame, max(10, tile - 2))
        for sq in range(64):
            f_idx = chess.square_file(sq)
            r_idx = chess.square_rank(sq)
            col, row = f_idx, 7 - r_idx
            rect = pygame.Rect(col * tile, row * tile, tile, tile)
            color = self.LIGHT if (f_idx + r_idx) % 2 == 1 else self.DARK
            if sq in last_sqs:
                color = self.LAST_MOVE
            pygame.draw.rect(surf, color, rect)
            pc = board.piece_at(sq)
            if pc is not None:
                sp = pieces.get(pc.symbol())
                if sp is not None:
                    surf.blit(sp, sp.get_rect(center=rect.center))
        if len(self._mini_board_cache) > 96:
            self._mini_board_cache.clear()
        self._mini_board_cache[key] = surf
        return surf

    def _draw_lab_right_content(
        self, screen: Any, pygame: Any, font: Any, sec_font: Any, small: Any, mono: Any
    ) -> None:
        panel_rect = pygame.Rect(356, 98, 906, 646)
        pygame.draw.rect(screen, self.CLOCK_BG, panel_rect, border_radius=10)
        pygame.draw.rect(screen, self.BORDER, panel_rect, 1, border_radius=10)

        if self.lab_view == "arena":
            screen.blit(font.render("KẾT QUẢ ĐẤU CẶP ĐỐI XỨNG (ARENA PAIRED MATCHUP)", True, self.ACCENT), (376, 114))
            with self.lab_live_lock:
                data = dict(self.lab_results["arena"]) if isinstance(self.lab_results.get("arena"), dict) else None
                live_games = [dict(g) for g in self.lab_live_games]
            if isinstance(data, dict) and "agent_a" in data:
                a_name = data.get("agent_a", "Agent A")
                b_name = data.get("agent_b", "Agent B")
                games = int(data.get("games", 0))
                total_g = int(data.get("total_games", games) or games)
                wins = int(data.get("wins", 0))
                draws = int(data.get("draws", 0))
                losses = int(data.get("losses", 0))
                score = float(data.get("score", 0.0))
                w_ci = data.get("wilson_ci_95", [0.0, 0.0])
                b_ci = data.get("bootstrap_ci_95", [0.0, 0.0])

                screen.blit(
                    sec_font.render(
                        f"Cặp đấu:  {a_name}   vs   {b_name}   ({games}/{total_g} ván đối xứng 2 màu)",
                        True,
                        self.TEXT,
                    ),
                    (376, 146),
                )

                # Thanh tỷ lệ Thắng / Hòa / Thua trực quan
                bar_rect = pygame.Rect(376, 174, 860, 24)
                pygame.draw.rect(screen, self.SURFACE, bar_rect, border_radius=6)
                if games > 0:
                    w_w = int(860 * (wins / games))
                    d_w = int(860 * (draws / games))
                    l_w = 860 - w_w - d_w
                    if w_w > 0:
                        pygame.draw.rect(screen, self.GREEN, pygame.Rect(376, 174, w_w, 24), border_radius=5)
                    if d_w > 0:
                        pygame.draw.rect(screen, self.ORANGE, pygame.Rect(376 + w_w, 174, d_w, 24))
                    if l_w > 0:
                        pygame.draw.rect(screen, (239, 68, 68), pygame.Rect(376 + w_w + d_w, 174, l_w, 24), border_radius=5)

                # 4 thẻ chỉ số thống kê trực tiếp
                cards = [
                    ("Thắng / Hòa / Thua (A)", f"+{wins}  = {draws}  -{losses}  ({games} ván)"),
                    ("Điểm chuẩn hóa (S)", f"{score:.3f}  (W: {data.get('white_score', 0):.2f} | B: {data.get('black_score', 0):.2f})"),
                    ("Wilson / Bootstrap 95% CI", f"W:[{w_ci[0]:.3f}, {w_ci[1]:.3f}]  B:[{b_ci[0]:.3f}, {b_ci[1]:.3f}]"),
                    ("Độ trễ TB (A vs B)", f"A: {data.get('agent_a_avg_latency_ms', 0):.1f}ms  |  B: {data.get('agent_b_avg_latency_ms', 0):.1f}ms"),
                ]
                for idx, (k_lbl, v_lbl) in enumerate(cards):
                    col, row = idx % 2, idx // 2
                    c_rect = pygame.Rect(376 + col * 436, 206 + row * 48, 420, 42)
                    pygame.draw.rect(screen, self.SURFACE, c_rect, border_radius=8)
                    pygame.draw.rect(screen, self.BORDER, c_rect, 1, border_radius=8)
                    screen.blit(small.render(k_lbl, True, self.MUTED), (c_rect.x + 12, c_rect.y + 3))
                    screen.blit(mono.render(v_lbl, True, self.TEXT), (c_rect.x + 12, c_rect.y + 21))

                if live_games:
                    screen.blit(
                        sec_font.render(
                            f"DIỄN BIẾN CÁC VÁN ĐẤU ({games}/{total_g} hoàn tất · Cuộn chuột để xem tất cả)",
                            True,
                            self.ACCENT,
                        ),
                        (376, 308),
                    )
                    total_rows = (len(live_games) + 2) // 3
                    visible_rows = 2
                    max_sc = max(0, total_rows - visible_rows)
                    self.lab_games_scroll = max(0, min(max_sc, self.lab_games_scroll))

                    for r_i in range(visible_rows):
                        row_idx = self.lab_games_scroll + r_i
                        for col in range(3):
                            g_idx = row_idx * 3 + col
                            if g_idx >= len(live_games):
                                continue
                            g = live_games[g_idx]
                            cx = 376 + col * 284
                            cy = 332 + r_i * 202
                            card = pygame.Rect(cx, cy, 274, 192)
                            st = g.get("status", "waiting")
                            border_c = self.ACCENT if st == "playing" else (self.GREEN if st == "done" else self.BORDER)
                            pygame.draw.rect(screen, self.SURFACE, card, border_radius=8)
                            pygame.draw.rect(screen, border_c, card, 2 if st == "playing" else 1, border_radius=8)

                            w_lbl = "A" if g.get("a_is_white") else "B"
                            b_lbl = "B" if g.get("a_is_white") else "A"
                            title_g = f"#{g_idx + 1} · Trắng:{w_lbl} vs Đen:{b_lbl}"
                            screen.blit(small.render(title_g, True, self.TEXT), (cx + 10, cy + 6))

                            res_txt = g.get("result") or ("Đang đấu" if st == "playing" else "Chờ")
                            res_col = self.ACCENT if st == "playing" else (self.GREEN if g.get("result") == "1-0" else (self.ORANGE if g.get("result") == "1/2-1/2" else self.MUTED))
                            r_surf = mono.render(str(res_txt), True, res_col)
                            screen.blit(r_surf, (card.right - r_surf.get_width() - 8, cy + 7))

                            mini_surf = self._render_mini_board(
                                pygame,
                                str(g.get("fen", "")),
                                g.get("last_move"),
                                board_px=136,
                            )
                            screen.blit(mini_surf, (cx + (274 - mini_surf.get_width()) // 2, cy + 28))

                            plies_v = int(g.get("plies", 0))
                            foot = mono.render(f"Ply: {plies_v}  |  {g.get('opening_id', '')}", True, self.MUTED)
                            screen.blit(foot, (cx + 10, cy + 170))

                    # Thanh cuộn (Scrollbar) bên phải khu vực bàn cờ
                    sb = pygame.Rect(1234, 332, 10, 394)
                    pygame.draw.rect(screen, self.PANEL_2, sb, border_radius=5)
                    if max_sc > 0:
                        th_h = max(36, int(sb.height * (visible_rows / float(total_rows))))
                        th_y = sb.y + int((sb.height - th_h) * (self.lab_games_scroll / float(max_sc)))
                        pygame.draw.rect(screen, self.ACCENT, pygame.Rect(sb.x, th_y, 10, th_h), border_radius=5)
                else:
                    chart_surf = self._get_matplotlib_surface("arena_matchup.png", pygame, max_w=856, max_h=380)
                    if chart_surf is not None:
                        screen.blit(chart_surf, chart_surf.get_rect(center=(809, 535)))
            elif isinstance(data, dict) and "matchups" in data:
                matchups = data.get("matchups", [])
                headers = ["Cặp đấu (Agent A vs Agent B)", "Số ván", "W / D / L (A)", "Điểm S (A)", "Wilson 95% CI", "Bootstrap 95% CI", "Trễ TB A / B"]
                col_x = [376, 610, 675, 795, 880, 1015, 1145]
                pygame.draw.rect(screen, self.PANEL_2, pygame.Rect(370, 146, 876, 28), border_radius=6)
                for h_txt, cx in zip(headers, col_x):
                    screen.blit(sec_font.render(h_txt, True, self.ACCENT), (cx, 152))

                for idx, m in enumerate(matchups[:6]):
                    ry = 178 + idx * 30
                    row_rect = pygame.Rect(370, ry, 876, 27)
                    pygame.draw.rect(screen, self.SURFACE if idx % 2 == 0 else self.ROW_ALT, row_rect, border_radius=5)
                    w_ci = m.get("wilson_ci_95", [0, 0])
                    b_ci = m.get("bootstrap_ci_95", [0, 0])
                    a_short = str(m.get("agent_a", "")).replace("Level", "L")
                    b_short = str(m.get("agent_b", "")).replace("Level", "L")
                    vals = [
                        f"{a_short} vs {b_short}",
                        str(m.get("games", 0)),
                        f"+{m.get('wins', 0)}/={m.get('draws', 0)}/-{m.get('losses', 0)}",
                        f"{float(m.get('score', 0)):.3f}",
                        f"[{w_ci[0]:.2f}, {w_ci[1]:.2f}]",
                        f"[{b_ci[0]:.2f}, {b_ci[1]:.2f}]",
                        f"{float(m.get('agent_a_avg_latency_ms', 0)):.0f}/{float(m.get('agent_b_avg_latency_ms', 0)):.0f}ms",
                    ]
                    for v_txt, cx in zip(vals, col_x):
                        screen.blit(mono.render(v_txt, True, self.TEXT), (cx, ry + 5))

                chart_surf = self._get_matplotlib_surface("arena_matchup.png", pygame, max_w=856, max_h=365)
                if chart_surf is not None:
                    screen.blit(chart_surf, chart_surf.get_rect(center=(809, 550)))
            else:
                self._draw_empty_lab_hint(screen, small, "Chưa có kết quả Arena. Hãy chọn 2 Agent bên trái rồi bấm 'Chạy thực nghiệm'.")

        elif self.lab_view == "ablation1":
            screen.blit(font.render("ABLATION 1: HIỆU QUẢ CẮT TỈA ALPHA-BETA, TT & QUIESCENCE (WAC-50)", True, self.ACCENT), (376, 114))
            data = self.lab_results.get("ablation1")
            if isinstance(data, dict) and "part_1a_progressive_configs" in data:
                configs = data.get("part_1a_progressive_configs", [])
                headers = ["Cấu hình", "Độ sâu", "Giải đúng", "Accuracy", "Wilson 95% CI", "Nodes TB", "Giảm nút %", "Trễ TB (ms)"]
                col_x = [376, 478, 540, 625, 715, 865, 985, 1105]
                pygame.draw.rect(screen, self.PANEL_2, pygame.Rect(370, 146, 876, 28), border_radius=6)
                for h_txt, cx in zip(headers, col_x):
                    screen.blit(sec_font.render(h_txt, True, self.ACCENT), (cx, 152))

                for idx, cfg in enumerate(configs):
                    ry = 178 + idx * 32
                    row_rect = pygame.Rect(370, ry, 876, 29)
                    pygame.draw.rect(screen, self.SURFACE if idx % 2 == 0 else self.ROW_ALT, row_rect, border_radius=5)
                    ci = cfg.get("wilson_ci_95", [0, 0])
                    red = cfg.get("node_reduction_vs_minimax_pct", 0.0)
                    vals = [
                        str(cfg.get("name", "")),
                        f"d={cfg.get('depth', 3)}",
                        f"{cfg.get('solved_count', 0)}/{cfg.get('total_positions', 0)}",
                        f"{float(cfg.get('tactical_accuracy', 0)) * 100:.1f}%",
                        f"[{ci[0]:.2f}, {ci[1]:.2f}]",
                        f"{float(cfg.get('avg_nodes', 0)):,.0f}",
                        f"-{red:.1f}%" if red > 0 else "Baseline",
                        f"{float(cfg.get('avg_latency_ms', 0)):.1f} ms",
                    ]
                    for v_txt, cx in zip(vals, col_x):
                        screen.blit(mono.render(v_txt, True, self.TEXT), (cx, ry + 6))

                # Hiển thị trực tiếp biểu đồ Matplotlib Ablation 1A bên dưới bảng
                chart_surf = self._get_matplotlib_surface("ablation1_progressive.png", pygame, max_w=856, max_h=385)
                if chart_surf is not None:
                    screen.blit(chart_surf, chart_surf.get_rect(center=(809, 540)))
            else:
                self._draw_empty_lab_hint(screen, small, "Chưa có dữ liệu Ablation 1. Hãy bấm 'Chạy thực nghiệm' hoặc 'Nạp lại kết quả'.")

        elif self.lab_view == "ablation2":
            screen.blit(font.render("ABLATION 2: ĐỘ NHẠY NGÂN SÁCH MÔ PHỎNG MCTS (N_sim)", True, self.ACCENT), (376, 114))
            data = self.lab_results.get("ablation2")
            if isinstance(data, dict) and "part_2a_uct_level4" in data:
                curve = data.get("part_2a_uct_level4", [])
                headers = ["N_sim", "Số ván", "Thắng / Hòa / Thua", "Điểm S", "Wilson 95% CI", "Bootstrap 95% CI", "Độ trễ TB (ms)"]
                col_x = [376, 465, 555, 725, 835, 995, 1140]
                pygame.draw.rect(screen, self.PANEL_2, pygame.Rect(370, 146, 876, 28), border_radius=6)
                for h_txt, cx in zip(headers, col_x):
                    screen.blit(sec_font.render(h_txt, True, self.ACCENT), (cx, 152))

                for idx, row in enumerate(curve):
                    ry = 178 + idx * 30
                    row_rect = pygame.Rect(370, ry, 876, 27)
                    pygame.draw.rect(screen, self.SURFACE if idx % 2 == 0 else self.ROW_ALT, row_rect, border_radius=5)
                    w_ci = row.get("wilson_ci_95", [0, 0])
                    b_ci = row.get("bootstrap_ci_95", [0, 0])
                    vals = [
                        str(row.get("simulations", "")),
                        str(row.get("games", 0)),
                        f"+{row.get('wins', 0)} / ={row.get('draws', 0)} / -{row.get('losses', 0)}",
                        f"{float(row.get('score', 0)):.3f}",
                        f"[{w_ci[0]:.3f}, {w_ci[1]:.3f}]",
                        f"[{b_ci[0]:.3f}, {b_ci[1]:.3f}]",
                        f"{float(row.get('agent_a_avg_latency_ms', 0)):.1f} ms",
                    ]
                    for v_txt, cx in zip(vals, col_x):
                        screen.blit(mono.render(v_txt, True, self.TEXT), (cx, ry + 5))

                # Hiển thị trực tiếp biểu đồ Matplotlib Ablation 2 bên dưới bảng
                chart_surf = self._get_matplotlib_surface("ablation2_mcts_sensitivity.png", pygame, max_w=856, max_h=370)
                if chart_surf is not None:
                    screen.blit(chart_surf, chart_surf.get_rect(center=(809, 550)))
            else:
                self._draw_empty_lab_hint(screen, small, "Chưa có dữ liệu Ablation 2. Hãy bấm 'Chạy thực nghiệm' hoặc 'Nạp lại kết quả'.")

        elif self.lab_view == "rl_krk":
            screen.blit(font.render("CẤP 6 RL: HỌC TĂNG CƯỜNG CỜ TÀN KQK / KRK / KPK & REINFORCE", True, self.ACCENT), (376, 114))
            data = self.lab_results.get("rl_krk")
            if isinstance(data, dict) and "stage_summary" in data:
                summary = data.get("stage_summary", {})
                headers = ["Giai đoạn / Cờ tàn", "Số trạng thái Q", "Win Rate (Train)", "Win Rate (Eval)", "Số plies TB", "Thời gian chạy"]
                col_x = [376, 560, 710, 860, 1005, 1130]
                pygame.draw.rect(screen, self.PANEL_2, pygame.Rect(370, 146, 876, 28), border_radius=6)
                for h_txt, cx in zip(headers, col_x):
                    screen.blit(sec_font.render(h_txt, True, self.ACCENT), (cx, 152))

                for idx, (stage_key, info) in enumerate(summary.items()):
                    ry = 178 + idx * 32
                    row_rect = pygame.Rect(370, ry, 876, 29)
                    pygame.draw.rect(screen, self.SURFACE if idx % 2 == 0 else self.ROW_ALT, row_rect, border_radius=5)
                    vals = [
                        stage_key,
                        f"{int(info.get('q_states', 0)):,}" if "q_states" in info else "Policy Net",
                        f"{float(info.get('final_train_win_rate', 0)) * 100:.1f}%",
                        f"{float(info.get('greedy_win_rate', 0)) * 100:.1f}%" if "greedy_win_rate" in info else "-",
                        f"{float(info.get('greedy_avg_plies', info.get('final_train_avg_plies', 0))):.1f}",
                        f"{float(info.get('elapsed_sec', 0)):.1f}s",
                    ]
                    for v_txt, cx in zip(vals, col_x):
                        screen.blit(mono.render(v_txt, True, self.TEXT), (cx, ry + 6))

                # Hiển thị trực tiếp biểu đồ Matplotlib đường cong học tập RL bên dưới bảng
                chart_surf = self._get_matplotlib_surface("rl_krk_learning_curve.png", pygame, max_w=856, max_h=410)
                if chart_surf is not None:
                    screen.blit(chart_surf, chart_surf.get_rect(center=(809, 526)))
            else:
                self._draw_empty_lab_hint(screen, small, "Chưa có dữ liệu Cấp 6 RL. Hãy bấm 'Chạy thực nghiệm' hoặc 'Nạp lại kết quả'.")

        elif self.lab_view == "figures":
            fig_files = self._list_figure_files()
            if fig_files:
                self.lab_selected_figure_idx = min(self.lab_selected_figure_idx, len(fig_files) - 1)
                shown_files = fig_files[:8]
                for idx, (f_title, _) in enumerate(shown_files):
                    row, col = divmod(idx, 4)
                    btn = pygame.Rect(376 + col * 218, 106 + row * 32, 210, 28)
                    sel = idx == self.lab_selected_figure_idx
                    pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, btn, border_radius=6)
                    pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, btn, 1, border_radius=6)
                    lbl = small.render(f_title, True, self.TEXT if sel else self.MUTED)
                    screen.blit(lbl, lbl.get_rect(center=btn.center))

                has_two_rows = len(shown_files) > 4
                _, f_path = fig_files[self.lab_selected_figure_idx]
                cached = self._get_matplotlib_surface(
                    f_path.name,
                    pygame,
                    max_w=870,
                    max_h=545 if has_two_rows else 575,
                )
                if cached is not None:
                    img_rect = cached.get_rect(center=(809, 452 if has_two_rows else 440))
                    pygame.draw.rect(screen, self.BORDER_STRONG, img_rect.inflate(6, 6), 1, border_radius=8)
                    screen.blit(cached, img_rect)
            else:
                self._draw_empty_lab_hint(screen, small, "Không tìm thấy tệp biểu đồ PNG trong results/figures/.")

        elif self.lab_view == "logs":
            screen.blit(font.render("NHẬT KÝ TIẾN TRÌNH THỰC NGHIỆM (EXPERIMENT LOGS)", True, self.ACCENT), (376, 114))
            y = 152
            for line in self.lab_logs[-24:]:
                color = self.GREEN if "Hoàn tất" in line else (self.ORANGE if "Lỗi" in line else self.TEXT)
                screen.blit(mono.render(line[:108], True, color), (376, y))
                y += 23

    def _draw_empty_lab_hint(self, screen: Any, small: Any, hint_text: str) -> None:
        empty = small.render("Chưa có dữ liệu cho mục này", True, self.TEXT)
        screen.blit(empty, empty.get_rect(center=(809, 380)))
        hint = small.render(hint_text, True, self.MUTED)
        screen.blit(hint, hint.get_rect(center=(809, 408)))

    def _start_lab(self) -> None:
        if self.lab_running:
            return
        self.lab_running = True
        self.lab_stop_event.clear()
        self.lab_progress = 0.05
        self.lab_view = self.lab_scenario
        thread = threading.Thread(target=self._run_lab_worker, daemon=True)
        thread.start()

    def _run_lab_worker(self) -> None:
        sandbox_root = Path("results/ui_sandbox")
        sandbox_root.mkdir(parents=True, exist_ok=True)
        try:
            if self.lab_scenario == "ablation1":
                from chess_ai.experiments.ablation_search import run_ablation_search

                self.lab_message = f"Đang chạy WAC ({self.lab_ab1_positions} thế cờ, d={self.lab_ab1_depth})..."
                self._append_lab_log(
                    f"[UI Sandbox] Bắt đầu Ablation 1: max_positions={self.lab_ab1_positions}, base_depth={self.lab_ab1_depth}, skip_minimax={self.lab_ab1_skip_minimax}"
                )
                self.lab_progress = 0.25
                res = run_ablation_search(
                    output_path=str(sandbox_root / "ablation1_results.json"),
                    max_positions=self.lab_ab1_positions,
                    base_depth=self.lab_ab1_depth,
                    skip_minimax_if_large=self.lab_ab1_skip_minimax,
                )
                self.lab_results["ablation1"] = res
                self._append_lab_log("Hoàn tất Ablation 1 (Lưu tại results/ui_sandbox/ablation1_results.json).")

            elif self.lab_scenario == "ablation2":
                from chess_ai.experiments.ablation_mcts import run_ablation_mcts

                budgets = [50, 100, 200] if self.lab_ab2_Preset == "fast" else [50, 100, 200, 400, 800, 1000]
                self.lab_message = f"Đang chạy MCTS N_sim {budgets}..."
                self._append_lab_log(
                    f"[UI Sandbox] Bắt đầu Ablation 2: openings={self.lab_ab2_openings}, budgets={budgets}, workers={self.lab_workers}"
                )
                self.lab_progress = 0.2
                res = run_ablation_mcts(
                    output_path=str(sandbox_root / "ablation2_results.json"),
                    sim_budgets=budgets,
                    num_openings_2a=self.lab_ab2_openings,
                    num_openings_2b=self.lab_ab2_openings,
                    workers=self.lab_workers,
                )
                self.lab_results["ablation2"] = res
                self._append_lab_log("Hoàn tất Ablation 2 (Lưu tại results/ui_sandbox/ablation2_results.json).")

            elif self.lab_scenario == "arena":
                import chess
                from chess_ai.arena.match import play_single_match
                from chess_ai.arena.metrics import (
                    compute_normalized_score,
                    paired_bootstrap_confidence_interval,
                    wilson_confidence_interval,
                )
                from chess_ai.arena.pgn_exporter import append_pgn_file, export_game_to_pgn
                from chess_ai.arena.tournament import append_match_jsonl
                from chess_ai.utils.epd import load_epd_file

                num_openings = max(1, self.lab_num_games // 2)
                openings = load_epd_file("resources/openings_50.epd")[:num_openings]
                total_games = len(openings) * 2
                b_mode = "time_control" if self.lab_budget_mode == "time" else "workload_control"
                t_lim = self.lab_time_limit if self.lab_budget_mode == "time" else None
                w_lim = self.lab_workload if self.lab_budget_mode == "workload" else None

                sample_a = create_agent(self.lab_agent_a)
                sample_b = create_agent(self.lab_agent_b)
                a_name, b_name = sample_a.name, sample_b.name

                with self.lab_live_lock:
                    self.lab_games_scroll = 0
                    self.lab_live_games = []
                    for o_idx, rec in enumerate(openings):
                        for a_is_w in (True, False):
                            self.lab_live_games.append(
                                {
                                    "idx": len(self.lab_live_games),
                                    "opening_id": rec.record_id,
                                    "opening_fen": rec.fen,
                                    "a_is_white": a_is_w,
                                    "fen": rec.fen,
                                    "last_move": None,
                                    "plies": 0,
                                    "status": "waiting",
                                    "result": None,
                                }
                            )
                    self.lab_results["arena"] = {
                        "agent_a": a_name,
                        "agent_b": b_name,
                        "games": 0,
                        "total_games": total_games,
                        "wins": 0,
                        "draws": 0,
                        "losses": 0,
                        "score": 0.0,
                        "white_score": 0.0,
                        "black_score": 0.0,
                        "wilson_ci_95": [0.0, 0.0],
                        "bootstrap_ci_95": [0.0, 0.0],
                        "agent_a_avg_latency_ms": 0.0,
                        "agent_b_avg_latency_ms": 0.0,
                    }

                self.lab_message = f"Đang đấu {self.lab_agent_a} vs {self.lab_agent_b} ({total_games} ván)..."
                self._append_lab_log(
                    f"[UI Sandbox] Bắt đầu Arena trực tiếp: {self.lab_agent_a} vs {self.lab_agent_b} | {total_games} ván | mode={b_mode} | workers={self.lab_workers}"
                )

                pair_scores_map: dict[int, dict[bool, float]] = {}
                a_lats: list[float] = []
                b_lats: list[float] = []
                stats_acc = {"wins": 0, "draws": 0, "losses": 0, "games": 0, "w_pts": 0.0, "b_pts": 0.0}

                def _run_one_game(g_idx: int, rec: Any, a_is_w: bool, seed: int) -> dict[str, Any]:
                    ag_w = create_agent(self.lab_agent_a if a_is_w else self.lab_agent_b)
                    ag_b = create_agent(self.lab_agent_b if a_is_w else self.lab_agent_a)
                    last_push = [0.0]

                    def _on_move(fen: str, mv_uci: str, plies: int) -> None:
                        now = time.perf_counter()
                        if now - last_push[0] < 0.08:
                            return
                        last_push[0] = now
                        with self.lab_live_lock:
                            if g_idx < len(self.lab_live_games):
                                item = self.lab_live_games[g_idx]
                                item["fen"] = fen
                                item["last_move"] = mv_uci
                                item["plies"] = plies
                                item["status"] = "playing"

                    with self.lab_live_lock:
                        self.lab_live_games[g_idx]["status"] = "playing"

                    g = play_single_match(
                        white_agent=ag_w,
                        black_agent=ag_b,
                        initial_fen=rec.fen,
                        time_limit_sec=t_lim,
                        max_plies=400,
                        seed=seed,
                        white_workload=w_lim,
                        black_workload=w_lim,
                        on_move=_on_move,
                        stop_event=self.lab_stop_event,
                    )
                    g["opening_id"] = rec.record_id
                    g["budget_mode"] = b_mode
                    g["match_id"] = f"{a_name}_vs_{b_name}_{rec.record_id}_{'w' if a_is_w else 'b'}"
                    return g

                with ThreadPoolExecutor(max_workers=max(1, self.lab_workers)) as pool:
                    fut_map = {}
                    for o_idx, rec in enumerate(openings):
                        seed = 42 + (o_idx // 5)
                        for sub_i, a_is_w in enumerate((True, False)):
                            g_idx = o_idx * 2 + sub_i
                            fut = pool.submit(_run_one_game, g_idx, rec, a_is_w, seed)
                            fut_map[fut] = (g_idx, o_idx, a_is_w)

                    for fut in fut_map:
                        if self.lab_stop_event.is_set():
                            break
                        g_idx, o_idx, a_is_w = fut_map[fut]
                        g = fut.result()
                        s_a = float(g["white_score"] if a_is_w else g["black_score"])
                        append_match_jsonl(str(sandbox_root / "matches.jsonl"), g)
                        moves = [chess.Move.from_uci(u) for u in g["moves_uci"]]
                        pgn_txt = export_game_to_pgn(
                            moves=moves,
                            headers={
                                "Event": f"101_TTNTNC Arena ({b_mode})",
                                "Site": g["opening_id"],
                                "White": g["white"],
                                "Black": g["black"],
                                "Result": g["result"],
                            },
                            initial_fen=g["opening_fen"],
                        )
                        append_pgn_file(str(sandbox_root / "games.pgn"), pgn_txt)

                        with self.lab_live_lock:
                            item = self.lab_live_games[g_idx]
                            item["status"] = "done"
                            item["result"] = g["result"]
                            item["plies"] = int(g.get("plies", item["plies"]))
                            if g["moves_uci"]:
                                item["last_move"] = g["moves_uci"][-1]
                            try:
                                b_end = chess.Board(g["opening_fen"])
                                for u in g["moves_uci"]:
                                    b_end.push_uci(u)
                                item["fen"] = b_end.fen()
                            except Exception:
                                pass

                            stats_acc["games"] += 1
                            if s_a == 1.0:
                                stats_acc["wins"] += 1
                            elif s_a == 0.5:
                                stats_acc["draws"] += 1
                            else:
                                stats_acc["losses"] += 1
                            if a_is_w:
                                stats_acc["w_pts"] += s_a
                                a_lats.append(float(g["white_avg_latency_ms"]))
                                b_lats.append(float(g["black_avg_latency_ms"]))
                            else:
                                stats_acc["b_pts"] += s_a
                                a_lats.append(float(g["black_avg_latency_ms"]))
                                b_lats.append(float(g["white_avg_latency_ms"]))
                            pair_scores_map.setdefault(o_idx, {})[a_is_w] = s_a

                            done_g = stats_acc["games"]
                            w_cnt = stats_acc["wins"]
                            d_cnt = stats_acc["draws"]
                            l_cnt = stats_acc["losses"]
                            sc = compute_normalized_score(w_cnt, d_cnt, l_cnt)
                            w_ci = wilson_confidence_interval(sc, done_g)
                            completed_pairs = [
                                (ps[True] + ps[False]) / 2.0
                                for ps in pair_scores_map.values()
                                if True in ps and False in ps
                            ]
                            b_ci = (
                                paired_bootstrap_confidence_interval(completed_pairs, num_resamples=1000)
                                if completed_pairs
                                else (0.0, 0.0)
                            )
                            w_games = sum(1 for ps in pair_scores_map.values() if True in ps)
                            b_games = sum(1 for ps in pair_scores_map.values() if False in ps)
                            res_live = {
                                "agent_a": a_name,
                                "agent_b": b_name,
                                "games": done_g,
                                "total_games": total_games,
                                "wins": w_cnt,
                                "draws": d_cnt,
                                "losses": l_cnt,
                                "score": sc,
                                "white_score": stats_acc["w_pts"] / max(1, w_games),
                                "black_score": stats_acc["b_pts"] / max(1, b_games),
                                "wilson_ci_95": [w_ci[0], w_ci[1]],
                                "bootstrap_ci_95": [b_ci[0], b_ci[1]],
                                "agent_a_avg_latency_ms": sum(a_lats) / max(1, len(a_lats)),
                                "agent_b_avg_latency_ms": sum(b_lats) / max(1, len(b_lats)),
                            }
                            self.lab_results["arena"] = res_live
                            self.lab_progress = 0.05 + 0.95 * (done_g / float(max(1, total_games)))

                res = self.lab_results["arena"]
                (sandbox_root / "arena_matchup.json").write_text(
                    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                self._append_lab_log(
                    f"Hoàn tất Arena: {res.get('agent_a')} đạt S={res.get('score'):.3f} (+{res.get('wins')}/={res.get('draws')}/-{res.get('losses')})"
                )

            elif self.lab_scenario == "rl_krk":
                from chess_ai.training.train_rl_krk import train_krk_rl

                self.lab_message = f"Đang huấn luyện RL ({self.lab_rl_episodes} eps)..."
                self._append_lab_log(
                    f"[UI Sandbox] Bắt đầu huấn luyện Cấp 6 RL: Q-episodes={self.lab_rl_episodes}, REINFORCE={self.lab_rl_reinforce}"
                )
                self.lab_progress = 0.2
                res = train_krk_rl(
                    output_qtable=str(sandbox_root / "l6_krk_qtable_sandbox.pkl"),
                    output_metrics=str(sandbox_root / "krk_learning_curve.json"),
                    episodes_override=self.lab_rl_episodes,
                    reinforce_episodes=self.lab_rl_reinforce,
                    verbose=False,
                )
                self.lab_results["rl_krk"] = res
                self._append_lab_log("Hoàn tất huấn luyện Cấp 6 RL (Lưu tại results/ui_sandbox/).")

            self._regenerate_matplotlib_figures()
            self.lab_progress = 1.0
            self.lab_message = "Hoàn tất thực nghiệm!"
        except Exception as exc:
            self.lab_message = f"Lỗi: {exc}"
            self._append_lab_log(f"Lỗi thực nghiệm: {exc}")
        finally:
            self.lab_running = False

    # =========================================================================
    # TAB ANALYSIS: PHÂN TÍCH VÁN ĐẤU & ĐỀ XUẤT NƯỚC ĐI BẰNG ĐA AI AGENT
    # =========================================================================

    def _init_analysis_state(self) -> None:
        from collections import OrderedDict
        import chess

        self.analysis_source_mode = "play"  # "play" (mặc định) hoặc "upload"
        self.analysis_initial_fen = chess.STARTING_FEN
        self.analysis_env = ChessEnv(self.analysis_initial_fen)
        self.analysis_records: list[MoveRecord] = []
        self.analysis_base_records: list[MoveRecord] = []
        self.analysis_is_what_if = False
        self.analysis_index = 0
        self.analysis_history_scroll = 0
        self.analysis_selected_square: Optional[int] = None
        self.analysis_agent_id = (
            self.agent_id if self.agent_id in list_full_board_agents() else "level3"
        )
        self.analysis_agent_cache: dict[str, Any] = {}
        self._analysis_agent_locks: dict[str, threading.Lock] = {}
        self._analysis_cache_lock = threading.Lock()
        self.analysis_executor = ThreadPoolExecutor(max_workers=2)
        self._analysis_req_id = 0
        self.analysis_budget_mode = "time" if self.time_limit is not None else "workload"
        self.analysis_time_limit = float(self.time_limit if self.time_limit is not None else 1.0)
        self.analysis_workload = int(self.max_workload if self.max_workload is not None else 400)
        self.analysis_dropdown_open: Optional[str] = None  # "agent" hoặc "game"
        self.analysis_dropdown_scroll = 0
        self.analysis_auto_analyze = True
        self.analysis_future: Optional[Future[Any]] = None
        self.analysis_future_key: Optional[tuple[Any, ...]] = None
        self.analysis_multi_future: Optional[Future[Any]] = None
        self.analysis_scan_running = False
        self.analysis_scan_progress = 0.0
        self.analysis_scan_stop = threading.Event()
        self.analysis_cache: "OrderedDict[tuple[str, str, str, float], dict[str, Any]]" = OrderedDict()
        self._analysis_cache_max = 256
        self.analysis_multi_results: dict[str, list[dict[str, Any]]] = {}
        self.analysis_ply_evals: dict[int, float] = {0: 0.0}  # ply -> white perspective pawns [-10..+10]
        self.analysis_move_grades: dict[int, dict[str, Any]] = {}  # ply (1..N) -> classification info
        self.analysis_grade_source = "1-ply"
        self.analysis_loaded_games: list[dict[str, Any]] = []
        self.analysis_selected_game_idx = 0
        self.analysis_source_title = "Ván đấu từ Tab Play"
        self.analysis_headers: dict[str, str] = {
            "White": "Trắng",
            "Black": "Đen",
            "Result": "*",
            "Event": "Tab Play",
        }
        self.analysis_status = "Sẵn sàng phân tích"
        self.analysis_right_view = "single"  # "single" (Chi tiết Agent) hoặc "multi" (Hội đồng AI)

        # Trạng thái chế độ "Mô phỏng tư duy AI" (Sub-mode ngay trong Tab Analysis)
        self.analysis_submode = "review"  # "review" (Phân tích ván đấu) | "thinking" (Mô phỏng tư duy AI)
        self.thinking_trace: Optional[Any] = None
        self.thinking_trace_cache: dict[tuple[str, str], Any] = {}
        self.thinking_future: Optional[Future[Any]] = None
        self.thinking_future_key: Optional[tuple[Any, ...]] = None
        self.thinking_step_idx = 0
        self.thinking_playing = False
        self.thinking_speed = 1.0  # 0.5x, 1.0x, 2.0x, 4.0x
        self.thinking_last_tick = time.perf_counter()
        self.thinking_dropdown_open = False
        self.thinking_dropdown_scroll = 0
        self.thinking_pv_preview_plies = 0  # 0 = bàn gốc, 1..3 = xem trước thế cờ tưởng tượng theo PV
        self.thinking_status = "Sẵn sàng mô phỏng tư duy AI"
        # Trạng thái nội suy chuyển động (Animation Tweening Engine — 60 FPS)
        self._thinking_anim_last_step_key: Optional[tuple[Any, ...]] = None
        self._thinking_step_enter_t: float = time.perf_counter()
        self._thinking_pv_enter_t: float = time.perf_counter()
        self._thinking_last_pv_plies: int = 0
        self._thinking_last_frame_t: float = time.perf_counter()
        self._thinking_lerp_timeline: float = 0.0
        self._thinking_lerp_gauge: float = 50.0
        self._thinking_lerp_bars: dict[str, float] = {}

    def _get_analysis_agent_lock(self, agent_id: str) -> threading.Lock:
        with self._analysis_cache_lock:
            if agent_id not in self._analysis_agent_locks:
                self._analysis_agent_locks[agent_id] = threading.Lock()
            return self._analysis_agent_locks[agent_id]

    def _put_analysis_cache(self, key: tuple[str, str, str, float], value: dict[str, Any]) -> None:
        with self._analysis_cache_lock:
            if key in self.analysis_cache:
                self.analysis_cache.move_to_end(key)
            self.analysis_cache[key] = value
            while len(self.analysis_cache) > self._analysis_cache_max:
                self.analysis_cache.popitem(last=False)

    def _get_analysis_agent(self, agent_id: str) -> Any:
        with self._analysis_cache_lock:
            if agent_id not in self.analysis_agent_cache:
                self.analysis_agent_cache[agent_id] = create_agent(agent_id)
            return self.analysis_agent_cache[agent_id]

    def _enter_analysis_tab(self) -> None:
        self.active_tab = "analysis"
        self.analysis_dropdown_open = None
        if self.analysis_source_mode == "play":
            self._sync_analysis_from_play()
        elif not self.analysis_records and self.records:
            self._sync_analysis_from_play()
        if self.analysis_auto_analyze:
            self._trigger_position_analysis()
        if self.analysis_submode == "thinking":
            self._trigger_thinking_trace()

    def _sync_analysis_from_play(self) -> None:
        import chess

        self.analysis_scan_stop.set()
        self.analysis_source_mode = "play"
        self.analysis_initial_fen = chess.STARTING_FEN
        self.analysis_records = [
            MoveRecord(r.action, r.san, r.snapshot.clone(), r.elapsed)
            for r in self.records
        ]
        self.analysis_base_records = [
            MoveRecord(r.action, r.san, r.snapshot.clone(), r.elapsed)
            for r in self.records
        ]
        self.analysis_is_what_if = False
        w_name = "Người chơi" if self.player_color in ("white", "both") else getattr(self.white_agent, "name", "AI")
        b_name = "Người chơi" if self.player_color in ("black", "both") else getattr(self.black_agent, "name", "AI")
        self.analysis_headers = {
            "White": str(w_name),
            "Black": str(b_name),
            "Result": "*",
            "Event": "Ván đấu Tab Play",
        }
        self.analysis_source_title = f"Tab Play ({len(self.analysis_records)} plies)"
        self.analysis_ply_evals = {0: 0.0}
        self.analysis_move_grades.clear()
        self._quick_populate_eval_curve()
        target_idx = min(self.replay_index, len(self.analysis_records))
        self._set_analysis_index(target_idx, auto_run=self.analysis_auto_analyze)
        self.analysis_status = f"Đã đồng bộ {len(self.analysis_records)} nước đi từ Tab Play"

    def _quick_populate_eval_curve(self) -> None:
        """Tính ngay đường cong lượng giá và phân loại chất lượng cho toàn bộ nước đi ngay khi mở Tab Analysis."""
        from chess_ai.core.evaluation import MATE_VALUE, evaluate_board
        import chess

        self.analysis_ply_evals = {0: 0.0}
        self.analysis_move_grades.clear()
        self.analysis_grade_source = "Nhanh 1-ply"
        try:
            b0 = chess.Board(self.analysis_initial_fen)
            s0 = float(evaluate_board(b0))
            w_cp0 = s0 if b0.turn == chess.WHITE else -s0
            self.analysis_ply_evals[0] = max(-10.0, min(10.0, w_cp0 / 100.0))

            use_1ply_best = len(self.analysis_records) <= 100
            prev_board = b0.copy(stack=False)

            for idx, rec in enumerate(self.analysis_records, start=1):
                b_after = rec.snapshot.board
                sc_after = float(evaluate_board(b_after))
                w_cp_after = sc_after if b_after.turn == chess.WHITE else -sc_after
                self.analysis_ply_evals[idx] = max(-10.0, min(10.0, w_cp_after / 100.0))

                played_mv = rec.action
                played_uci = played_mv.uci()
                mover_is_white = prev_board.turn == chess.WHITE

                if use_1ply_best:
                    best_mv = played_mv
                    best_score = -float("inf")
                    played_score = -sc_after if not b_after.is_checkmate() else float(MATE_VALUE)
                    tmp_b = prev_board.copy(stack=False)
                    for cand in tmp_b.legal_moves:
                        tmp_b.push(cand)
                        if tmp_b.is_checkmate():
                            c_sc = float(MATE_VALUE)
                        elif tmp_b.is_stalemate() or tmp_b.is_insufficient_material():
                            c_sc = 0.0
                        else:
                            c_sc = -float(evaluate_board(tmp_b))
                        tmp_b.pop()
                        if c_sc > best_score:
                            best_score = c_sc
                            best_mv = cand
                    best_uci = best_mv.uci()
                    best_san = prev_board.san(best_mv) if best_mv in prev_board.legal_moves else best_uci
                    pawns_lost = 0.0 if played_uci == best_uci else max(0.0, (best_score - played_score) / 100.0)
                else:
                    prev_w = self.analysis_ply_evals.get(idx - 1, 0.0)
                    curr_w = self.analysis_ply_evals.get(idx, 0.0)
                    delta = (prev_w - curr_w) if mover_is_white else (curr_w - prev_w)
                    pawns_lost = max(0.0, delta)
                    best_uci = played_uci if pawns_lost <= 0.08 else ""
                    best_san = rec.san

                cls_label, cls_badge, cls_color = self._classify_move_delta(
                    played_uci, best_uci, pawns_lost
                )
                self.analysis_move_grades[idx] = {
                    "played_san": rec.san,
                    "played_uci": played_uci,
                    "best_san": best_san,
                    "best_uci": best_uci,
                    "pawns_lost": pawns_lost,
                    "label": cls_label,
                    "badge": cls_badge,
                    "color": cls_color,
                    "mover_is_white": mover_is_white,
                }
                prev_board = b_after.copy(stack=False)
        except Exception:
            pass

    def _set_analysis_index(self, index: int, auto_run: bool = True) -> None:
        self.analysis_index = max(0, min(index, len(self.analysis_records)))
        if self.analysis_index == 0:
            self.analysis_env = ChessEnv(self.analysis_initial_fen)
        else:
            self.analysis_env = self.analysis_records[self.analysis_index - 1].snapshot.clone()
        self.analysis_selected_square = None
        total_rows = (len(self.analysis_records) + 1) // 2
        visible_rows = 8
        max_scroll = max(0, total_rows - visible_rows)
        if self.analysis_index == 0:
            self.analysis_history_scroll = 0
        else:
            target_row = (self.analysis_index - 1) // 2
            if target_row < self.analysis_history_scroll:
                self.analysis_history_scroll = target_row
            elif target_row >= self.analysis_history_scroll + visible_rows:
                self.analysis_history_scroll = min(max_scroll, target_row - (visible_rows - 1))
            else:
                self.analysis_history_scroll = min(max_scroll, self.analysis_history_scroll)
        if auto_run and self.active_tab == "analysis":
            self._trigger_position_analysis()

    @staticmethod
    def _normalize_agent_eval_to_white_pawns(
        raw_eval: float, agent_name: str, turn_is_white: bool
    ) -> tuple[float, str, str, float]:
        """
        Chuẩn hóa điểm lượng giá của bất kỳ Agent nào về:
        - white_pawns: Điểm quy đổi theo góc nhìn bên Trắng [-10.0, +10.0]
        - display_str: Chuỗi hiển thị (+1.25, -0.40, +M3...)
        - unit_label: Nhãn đơn vị
        - win_prob_white: Xác suất thắng của Trắng [0..100%]
        """
        sign = 1.0 if turn_is_white else -1.0
        is_unit_scale = any(k in agent_name for k in ("MCTS", "PUCT", "Supervised", "AlphaZero"))
        if abs(raw_eval) >= 19000.0:
            mate_plies = max(1, int(round(20000.0 - abs(raw_eval))))
            mate_moves = (mate_plies + 1) // 2
            white_raw = raw_eval * sign
            display_str = f"+M{mate_moves}" if white_raw > 0 else f"-M{mate_moves}"
            white_pawns = 10.0 if white_raw > 0 else -10.0
            win_prob_white = 99.9 if white_raw > 0 else 0.1
            return white_pawns, display_str, "MATE IN N", win_prob_white
        if is_unit_scale:
            q_side = max(-1.0, min(1.0, raw_eval))
            q_white = q_side * sign
            white_pawns = max(-10.0, min(10.0, q_white * 6.0))
            display_str = f"{q_white:+.2f}"
            win_prob_white = 50.0 + 50.0 * q_white
            return white_pawns, display_str, "Q-VALUE (WHITE)", win_prob_white
        cp_white = raw_eval * sign
        white_pawns = max(-10.0, min(10.0, cp_white / 100.0))
        display_str = f"{cp_white / 100.0:+.2f}"
        win_prob_white = 50.0 + 50.0 * (cp_white / (abs(cp_white) + 250.0))
        return white_pawns, display_str, "PAWNS (WHITE)", win_prob_white

    @staticmethod
    def _classify_move_delta(
        played_uci: str,
        best_uci: str,
        pawns_lost: float,
    ) -> tuple[str, str, tuple[int, int, int]]:
        """Phân loại chất lượng nước đi dựa trên độ suy giảm lợi thế (Pawns lost)."""
        if played_uci == best_uci or pawns_lost <= 0.08:
            return "Best Move", "!!", (74, 222, 128)
        if pawns_lost <= 0.25:
            return "Excellent", "!", (56, 189, 248)
        if pawns_lost <= 0.55:
            return "Good", "+", (163, 230, 53)
        if pawns_lost <= 1.10:
            return "Inaccuracy", "?!", (250, 204, 21)
        if pawns_lost <= 2.20:
            return "Mistake", "?", (249, 115, 22)
        return "Blunder", "??", (239, 68, 68)

    def _current_analysis_cache_key(self, fen: Optional[str] = None, agent_id: Optional[str] = None) -> tuple[str, str, str, float]:
        f_str = fen if fen is not None else str(self.analysis_env.render("fen"))
        aid = agent_id if agent_id is not None else self.analysis_agent_id
        b_val = float(self.analysis_time_limit if self.analysis_budget_mode == "time" else self.analysis_workload)
        return (f_str, aid, self.analysis_budget_mode, b_val)

    def _evaluate_position_with_agent(
        self,
        fen: str,
        agent_id: str,
        budget_mode: str,
        time_limit: float,
        workload: int,
        played_move_action: Optional[Any] = None,
        collect_trace: bool = False,
    ) -> dict[str, Any]:
        import chess
        from chess_ai.core.evaluation import evaluate_board
        from chess_ai.ui.reasoning_tracer import run_agent_analysis_with_trace

        env = ChessEnv(fen)
        if env.is_terminal():
            res = env.result() or 0.0
            _, _, _, term_trace = run_agent_analysis_with_trace(
                fen=fen,
                agent_id=agent_id,
                agent=self._get_analysis_agent(agent_id),
                collect_trace=collect_trace,
            )
            return {
                "fen": fen,
                "agent_id": agent_id,
                "agent_name": agent_id,
                "best_move": None,
                "best_uci": "-",
                "best_san": "Kết thúc",
                "white_pawns": res * 10.0,
                "display_eval": "1-0" if res > 0 else ("0-1" if res < 0 else "½-½"),
                "unit_label": "TERMINAL",
                "win_prob_white": 100.0 if res > 0 else (0.0 if res < 0 else 50.0),
                "depth": 0,
                "nodes": 0,
                "simulations": 0,
                "tt_hits": 0,
                "latency_ms": 0.0,
                "top_candidates": [],
                "reasoning_trace": term_trace,
            }

        agent = self._get_analysis_agent(agent_id)
        agent_lock = self._get_analysis_agent_lock(agent_id)
        t_lim = time_limit if budget_mode == "time" else None
        w_lim = workload if budget_mode == "workload" else None
        started = time.perf_counter()
        with agent_lock:
            best_move, stats, top_candidates, trace = run_agent_analysis_with_trace(
                fen=fen,
                agent_id=agent_id,
                agent=agent,
                time_limit=t_lim,
                max_workload=w_lim,
                collect_trace=collect_trace,
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        raw_eval = float(stats.get("eval", 0.0))
        if "eval" not in stats:
            raw_eval = float(evaluate_board(env.board))
        turn_is_white = env.board.turn == chess.WHITE
        best_san = env.san(best_move) if best_move is not None else "-"
        best_uci = best_move.uci() if best_move is not None else "-"
        white_pawns, display_eval, unit_label, win_prob_white = self._normalize_agent_eval_to_white_pawns(
            raw_eval, getattr(agent, "name", agent_id), turn_is_white
        )

        if not top_candidates:
            top_candidates = [(best_san, best_uci, display_eval)]

        result_dict: dict[str, Any] = {
            "fen": fen,
            "agent_id": agent_id,
            "agent_name": getattr(agent, "name", agent_id),
            "best_move": best_move,
            "best_uci": best_uci,
            "best_san": best_san,
            "white_pawns": white_pawns,
            "display_eval": display_eval,
            "unit_label": unit_label,
            "win_prob_white": win_prob_white,
            "depth": int(stats.get("depth", 0)),
            "nodes": int(stats.get("nodes", 0)),
            "simulations": int(stats.get("simulations", 0)),
            "tt_hits": int(stats.get("tt_hits", 0)),
            "top_policy_prob": float(stats.get("top_policy_prob", 0.0)),
            "latency_ms": elapsed_ms,
            "top_candidates": top_candidates,
            "turn_is_white": turn_is_white,
            "reasoning_trace": trace,
        }

        # Đánh giá nước đi thực tế bằng chính điểm lượng giá của Agent (tránh sai lệch 1-ply tĩnh khi gặp đòn thí quân)
        if played_move_action is not None and best_move is not None:
            try:
                played_uci = played_move_action.uci()
                played_san = env.san(played_move_action)
                if played_uci == best_uci:
                    pawns_lost = 0.0
                else:
                    after_env = env.clone()
                    after_env.step(played_move_action)
                    if after_env.is_terminal():
                        term_res = after_env.result() or 0.0
                        after_white_pawns = term_res * 10.0
                    else:
                        with agent_lock:
                            _, st_after, _, _ = run_agent_analysis_with_trace(
                                fen=str(after_env.render("fen")),
                                agent_id=agent_id,
                                agent=agent,
                                time_limit=min(0.25, t_lim) if t_lim is not None else None,
                                max_workload=min(200, w_lim) if w_lim is not None else None,
                                collect_trace=False,
                            )
                        raw_after = float(st_after.get("eval", 0.0))
                        if "eval" not in st_after:
                            raw_after = float(evaluate_board(after_env.board))
                        after_white_pawns, _, _, _ = self._normalize_agent_eval_to_white_pawns(
                            raw_after,
                            getattr(agent, "name", agent_id),
                            after_env.board.turn == chess.WHITE,
                        )
                    delta = (
                        (white_pawns - after_white_pawns)
                        if turn_is_white
                        else (after_white_pawns - white_pawns)
                    )
                    pawns_lost = max(0.0, delta)
                cls_label, cls_badge, cls_color = self._classify_move_delta(
                    played_uci, best_uci, pawns_lost
                )
                result_dict["played_grade"] = {
                    "played_san": played_san,
                    "played_uci": played_uci,
                    "best_san": best_san,
                    "best_uci": best_uci,
                    "pawns_lost": pawns_lost,
                    "label": cls_label,
                    "badge": cls_badge,
                    "color": cls_color,
                    "mover_is_white": turn_is_white,
                }
            except Exception:
                pass

        return result_dict

    def _trigger_position_analysis(self, force: bool = False) -> None:
        fen = str(self.analysis_env.render("fen"))
        key = self._current_analysis_cache_key(fen)
        if not force and key in self.analysis_cache:
            cached = self.analysis_cache[key]
            self.analysis_ply_evals[self.analysis_index] = float(cached.get("white_pawns", 0.0))
            self.analysis_status = f"Đã có sẵn kết quả từ {cached.get('agent_name')}"
            return
        if self.analysis_future is not None and not self.analysis_future.done():
            if self.analysis_future_key == key and not force:
                return
        idx_at_submit = self.analysis_index
        agent_id = self.analysis_agent_id
        b_mode = self.analysis_budget_mode
        t_lim = self.analysis_time_limit
        w_lim = self.analysis_workload
        self._analysis_req_id += 1
        req_id = self._analysis_req_id
        self.analysis_status = f"Agent {agent_id.upper()} đang phân tích thế cờ..."
        self.analysis_future_key = key
        self._analysis_submitted_req_id = req_id
        self.analysis_future = self.analysis_executor.submit(
            self._evaluate_position_with_agent,
            fen,
            agent_id,
            b_mode,
            t_lim,
            w_lim,
            None,
            True,
        )
        self._analysis_submitted_ply = idx_at_submit

    def _trigger_multi_agent_comparison(self) -> None:
        if self.analysis_multi_future is not None and not self.analysis_multi_future.done():
            return
        fen = str(self.analysis_env.render("fen"))
        b_mode = self.analysis_budget_mode
        t_lim = min(1.5, self.analysis_time_limit)
        w_lim = min(800, self.analysis_workload)
        self.analysis_right_view = "multi"
        self.analysis_status = "Hội đồng AI (L2, L3, L4, L5, L7, L8) đang phân tích..."

        def _run_council() -> tuple[str, list[dict[str, Any]]]:
            council_ids = [
                aid for aid in ("level2", "level3", "level4", "level5", "level7", "level8")
                if aid in list_full_board_agents()
            ]
            rows: list[dict[str, Any]] = []
            for aid in council_ids:
                try:
                    res = self._evaluate_position_with_agent(fen, aid, b_mode, t_lim, w_lim, None, False)
                    rows.append(res)
                except Exception:
                    continue
            return fen, rows

        self.analysis_multi_future = self.analysis_executor.submit(_run_council)

    def _trigger_full_game_scan(self) -> None:
        if self.analysis_scan_running:
            self.analysis_scan_stop.set()
            self.analysis_status = "Đã dừng quét toàn ván"
            return
        if not self.analysis_records:
            self.analysis_status = "Chưa có nước đi nào để quét"
            return
        self.analysis_scan_running = True
        self.analysis_scan_progress = 0.0
        self.analysis_scan_stop.clear()
        records_snap = list(self.analysis_records)
        init_fen = self.analysis_initial_fen
        agent_id = self.analysis_agent_id
        b_mode = self.analysis_budget_mode
        t_lim = min(1.0, self.analysis_time_limit)
        w_lim = min(400, self.analysis_workload)

        def _scan_worker() -> None:
            import chess

            try:
                total = len(records_snap)
                # Quét đủ 0..total thế cờ bằng chính Agent đang chọn -> tính pawns_lost từ chính Eval của Agent!
                pos_results: list[dict[str, Any]] = []
                for ply_idx in range(total + 1):
                    if self.analysis_scan_stop.is_set():
                        break
                    fen_k = (
                        init_fen
                        if ply_idx == 0
                        else str(records_snap[ply_idx - 1].snapshot.render("fen"))
                    )
                    self.analysis_status = f"Đang quét thế cờ {ply_idx}/{total} bằng {agent_id.upper()}..."
                    res = self._evaluate_position_with_agent(
                        fen_k, agent_id, b_mode, t_lim, w_lim, None, False
                    )
                    key = (
                        fen_k,
                        agent_id,
                        b_mode,
                        float(self.analysis_time_limit if b_mode == "time" else self.analysis_workload),
                    )
                    self._put_analysis_cache(key, res)
                    self.analysis_ply_evals[ply_idx] = float(res.get("white_pawns", 0.0))
                    pos_results.append(res)

                    # Ngay khi có cả thế cờ trước (ply_idx - 1) và thế cờ sau (ply_idx), chấm điểm chính nước vừa đi!
                    if ply_idx >= 1:
                        prev_res = pos_results[ply_idx - 1]
                        rec = records_snap[ply_idx - 1]
                        played_uci = rec.action.uci()
                        best_uci = str(prev_res.get("best_uci", ""))
                        best_san = str(prev_res.get("best_san", rec.san))
                        mover_is_white = bool(prev_res.get("turn_is_white", True))
                        ev_before = float(prev_res.get("white_pawns", 0.0))
                        ev_after = float(res.get("white_pawns", 0.0))
                        if played_uci == best_uci:
                            pawns_lost = 0.0
                        else:
                            delta = (ev_before - ev_after) if mover_is_white else (ev_after - ev_before)
                            pawns_lost = max(0.0, delta)
                        cls_label, cls_badge, cls_color = self._classify_move_delta(
                            played_uci, best_uci, pawns_lost
                        )
                        self.analysis_move_grades[ply_idx] = {
                            "played_san": rec.san,
                            "played_uci": played_uci,
                            "best_san": best_san,
                            "best_uci": best_uci,
                            "pawns_lost": pawns_lost,
                            "label": cls_label,
                            "badge": cls_badge,
                            "color": cls_color,
                            "mover_is_white": mover_is_white,
                        }
                    self.analysis_scan_progress = (ply_idx + 1) / float(max(1, total + 1))

                if not self.analysis_scan_stop.is_set():
                    self.analysis_grade_source = agent_id.upper()
                    self.analysis_status = f"Hoàn tất quét {total} nước đi bằng {agent_id.upper()}!"
            except Exception as exc:
                self.analysis_status = f"Lỗi quét ván đấu: {exc}"
            finally:
                self.analysis_scan_running = False

        threading.Thread(target=_scan_worker, daemon=True).start()

    def _poll_analysis(self) -> None:
        if self.analysis_future is not None and self.analysis_future.done():
            fut, self.analysis_future = self.analysis_future, None
            key = self.analysis_future_key
            sub_req_id = getattr(self, "_analysis_submitted_req_id", self._analysis_req_id)
            try:
                res = fut.result()
                if key is not None:
                    self._put_analysis_cache(key, res)
                sub_ply = getattr(self, "_analysis_submitted_ply", self.analysis_index)
                self.analysis_ply_evals[sub_ply] = float(res.get("white_pawns", 0.0))
                if sub_req_id == self._analysis_req_id:
                    self.analysis_status = (
                        f"{res.get('agent_name')} đề xuất: {res.get('best_san')} ({res.get('display_eval')})"
                    )
                if (
                    self.analysis_submode == "thinking"
                    and key == self._current_analysis_cache_key()
                    and res.get("reasoning_trace") is not None
                ):
                    trace = res["reasoning_trace"]
                    self.thinking_trace = trace
                    self.thinking_step_idx = 0
                    self.thinking_pv_preview_plies = 0
                    self.thinking_playing = len(trace.steps) > 1
                    self.thinking_last_tick = time.perf_counter()
                    self.thinking_status = trace.summary
            except Exception as exc:
                self.analysis_status = f"Lỗi phân tích: {exc}"

        if self.analysis_multi_future is not None and self.analysis_multi_future.done():
            fut, self.analysis_multi_future = self.analysis_multi_future, None
            try:
                fen, rows = fut.result()
                self.analysis_multi_results[fen] = rows
                self.analysis_status = f"Đã so sánh {len(rows)} Agent trên thế cờ hiện tại"
            except Exception as exc:
                self.analysis_status = f"Lỗi so sánh đa Agent: {exc}"

        if self.thinking_future is not None and self.thinking_future.done():
            fut, self.thinking_future = self.thinking_future, None
            key = self.thinking_future_key
            try:
                res = fut.result()
                if isinstance(res, dict):
                    if key is not None:
                        self._put_analysis_cache(key, res)
                    trace = res.get("reasoning_trace")
                    self.analysis_status = (
                        f"{res.get('agent_name')} đề xuất: {res.get('best_san')} ({res.get('display_eval')})"
                    )
                else:
                    trace = res
                if trace is not None:
                    self.thinking_trace = trace
                    self.thinking_step_idx = 0
                    self.thinking_pv_preview_plies = 0
                    self.thinking_playing = len(trace.steps) > 1
                    self.thinking_last_tick = time.perf_counter()
                    self.thinking_status = trace.summary
            except Exception as exc:
                self.thinking_status = f"Lỗi mô phỏng tư duy: {exc}"

        # Tự động phát các bước mô phỏng khi đang bấm Play ở sub-mode "thinking"
        if (
            self.active_tab == "analysis"
            and self.analysis_submode == "thinking"
            and self.thinking_playing
            and self.thinking_trace is not None
            and self.thinking_trace.steps
        ):
            now = time.perf_counter()
            interval = max(0.25, 1.35 / float(max(0.25, self.thinking_speed)))
            if now - self.thinking_last_tick >= interval:
                self.thinking_last_tick = now
                if self.thinking_step_idx < len(self.thinking_trace.steps) - 1:
                    self.thinking_step_idx += 1
                    self.thinking_pv_preview_plies = 0
                else:
                    self.thinking_playing = False

    def _load_analysis_game_entry(self, entry: dict[str, Any]) -> None:
        import chess

        self.analysis_scan_stop.set()
        init_fen = entry.get("initial_fen") or chess.STARTING_FEN
        try:
            board = chess.Board(init_fen)
        except Exception:
            init_fen = chess.STARTING_FEN
            board = chess.Board(init_fen)

        self.analysis_initial_fen = init_fen
        env = ChessEnv(init_fen)
        records: list[MoveRecord] = []
        for mv in entry.get("moves", []):
            try:
                action = mv if isinstance(mv, chess.Move) else chess.Move.from_uci(str(mv))
                if action not in env.legal_actions():
                    break
                san = env.san(action)
                env.step(action)
                records.append(MoveRecord(action, san, env.clone(), 0.0))
            except Exception:
                break

        self.analysis_records = records
        self.analysis_base_records = [
            MoveRecord(r.action, r.san, r.snapshot.clone(), r.elapsed) for r in records
        ]
        self.analysis_is_what_if = False
        self.analysis_headers = dict(entry.get("headers", {}))
        self.analysis_source_title = str(entry.get("title", "Ván đấu đã tải"))
        self.analysis_ply_evals = {0: 0.0}
        self.analysis_move_grades.clear()
        self._quick_populate_eval_curve()
        self._set_analysis_index(0, auto_run=self.analysis_auto_analyze)

    def _parse_game_text_entries(self, raw_text: str, source_label: str = "Tệp tải lên") -> list[dict[str, Any]]:
        """Đọc linh hoạt các chuẩn lưu trữ ván đấu: PGN (1 hoặc nhiều ván), JSONL (Arena match), FEN, EPD hoặc danh sách nước đi SAN/UCI."""
        import chess
        import chess.pgn
        import io

        text = raw_text.strip()
        if not text:
            return []

        entries: list[dict[str, Any]] = []

        # 1. Thử parse định dạng JSONL (mỗi dòng 1 object có opening_fen / moves_uci từ Arena)
        first_line = text.splitlines()[0].strip()
        if first_line.startswith("{") and first_line.endswith("}"):
            for idx, line in enumerate(text.splitlines()):
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and ("moves_uci" in obj or "fen" in obj or "opening_fen" in obj):
                        init_fen = str(obj.get("opening_fen") or obj.get("fen") or chess.STARTING_FEN)
                        moves_uci = obj.get("moves_uci") or []
                        w = str(obj.get("white", "White"))
                        b = str(obj.get("black", "Black"))
                        res = str(obj.get("result", "*"))
                        op_id = str(obj.get("opening_id", f"Game #{idx + 1}"))
                        entries.append(
                            {
                                "title": f"#{idx + 1} {w} vs {b} ({res}) · {op_id}",
                                "initial_fen": init_fen,
                                "moves": [chess.Move.from_uci(u) for u in moves_uci],
                                "headers": {"White": w, "Black": b, "Result": res, "Event": source_label},
                            }
                        )
                except Exception:
                    continue
            if entries:
                return entries

        # 2. Thử parse định dạng FEN hoặc EPD (mỗi dòng là 1 thế cờ chuẩn 6 trường hoặc EPD có bm/id)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if lines and all("/" in ln.split()[0] and ln.split()[0].count("/") == 7 for ln in lines[:min(10, len(lines))]):
            for idx, ln in enumerate(lines[:100]):
                try:
                    board, ops = chess.Board.from_epd(ln)
                    rec_id = str(ops.get("id", f"Position #{idx + 1}"))
                    bm_list = ops.get("bm", [])
                    bm_str = f" (bm: {', '.join(board.san(m) for m in bm_list)})" if bm_list else ""
                    entries.append(
                        {
                            "title": f"{rec_id}{bm_str}",
                            "initial_fen": board.fen(),
                            "moves": [],
                            "headers": {"White": "FEN/EPD", "Black": rec_id, "Result": "*", "Event": source_label},
                        }
                    )
                except Exception:
                    try:
                        board = chess.Board(ln)
                        entries.append(
                            {
                                "title": f"FEN #{idx + 1}: {ln[:32]}...",
                                "initial_fen": board.fen(),
                                "moves": [],
                                "headers": {"White": "FEN", "Black": f"#{idx + 1}", "Result": "*", "Event": source_label},
                            }
                        )
                    except Exception:
                        continue
            if entries:
                return entries

        # 3. Parse định dạng chuẩn PGN (hỗ trợ nhiều ván trong cùng 1 tệp .pgn)
        pgn_io = io.StringIO(text)
        game_idx = 0
        while game_idx < 100:
            try:
                game = chess.pgn.read_game(pgn_io)
            except Exception:
                break
            if game is None:
                break
            game_idx += 1
            headers = dict(game.headers)
            init_fen = headers.get("FEN", chess.STARTING_FEN)
            moves = list(game.mainline_moves())
            if not moves and "FEN" not in headers and game_idx == 1:
                break
            w = headers.get("White", "White")
            b = headers.get("Black", "Black")
            res = headers.get("Result", "*")
            ev = headers.get("Event", source_label)
            entries.append(
                {
                    "title": f"#{game_idx} {w} vs {b} ({res}) · {len(moves)} plies",
                    "initial_fen": init_fen,
                    "moves": moves,
                    "headers": {"White": w, "Black": b, "Result": res, "Event": ev},
                }
            )
        return entries

    def _load_analysis_from_file(self, path: Path) -> bool:
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:
            self.analysis_status = f"Không đọc được tệp: {exc}"
            return False
        entries = self._parse_game_text_entries(content, source_label=path.name)
        if not entries:
            self.analysis_status = f"Tệp '{path.name}' không chứa PGN/FEN/EPD/JSONL hợp lệ"
            return False
        self.analysis_source_mode = "upload"
        self.analysis_loaded_games = entries
        self.analysis_selected_game_idx = 0
        self._load_analysis_game_entry(entries[0])
        self.analysis_status = f"Đã nạp {len(entries)} ván/thế cờ từ '{path.name}'"
        return True

    def _browse_and_load_analysis_file(self) -> None:
        chosen = self._browse_local_file(
            "Tải ván đấu hoặc thế cờ lên để phân tích (PGN / FEN / EPD / JSONL)",
            [
                ("Chuẩn cờ vua (PGN, FEN, EPD, JSONL)", "*.pgn *.fen *.epd *.jsonl *.txt"),
                ("Tệp PGN (*.pgn)", "*.pgn"),
                ("Thế cờ FEN / EPD (*.fen;*.epd)", "*.fen *.epd"),
                ("Nhật ký đấu giải JSONL (*.jsonl)", "*.jsonl"),
                ("Tất cả tệp (*.*)", "*.*"),
            ],
        )
        if chosen is not None:
            self._load_analysis_from_file(chosen)

    def _paste_analysis_from_clipboard(self) -> bool:
        clip_text = ""
        try:
            import tkinter as tk

            root = tk.Tk()
            root.withdraw()
            clip_text = str(root.clipboard_get())
            root.destroy()
        except Exception:
            try:
                if pygame.scrap.get_init():
                    raw = pygame.scrap.get(pygame.SCRAP_TEXT)
                    if raw:
                        clip_text = raw.decode("utf-8", errors="ignore")
            except Exception:
                pass
        if not clip_text.strip():
            self.analysis_status = "Clipboard trống hoặc không chứa văn bản PGN/FEN"
            return False
        entries = self._parse_game_text_entries(clip_text, source_label="Clipboard")
        if not entries:
            self.analysis_status = "Nội dung Clipboard không phải PGN / FEN / EPD hợp lệ"
            return False
        self.analysis_source_mode = "upload"
        self.analysis_loaded_games = entries
        self.analysis_selected_game_idx = 0
        self._load_analysis_game_entry(entries[0])
        self.analysis_status = f"Đã nạp ván đấu/thế cờ từ Clipboard ({len(self.analysis_records)} plies)"
        return True

    def _export_analysis_to_pgn(self, target_path: Optional[Path] = None) -> Optional[Path]:
        from chess_ai.arena.pgn_exporter import export_game_to_pgn

        if target_path is None:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            target_path = self._browse_save_file(
                title="Chọn nơi lưu dữ liệu ván đấu (PGN / FEN / JSONL)",
                defaultextension=".pgn",
                initialfile=f"analyzed_game_{stamp}.pgn",
                filetypes=[
                    ("Chuẩn biên bản PGN (*.pgn)", "*.pgn"),
                    ("Thế cờ hiện tại FEN (*.fen)", "*.fen"),
                    ("Dữ liệu ván đấu JSONL (*.jsonl)", "*.jsonl"),
                    ("Tất cả tệp (*.*)", "*.*"),
                ],
            )
            if target_path is None:
                self.analysis_status = "Đã hủy xuất dữ liệu ván đấu"
                return None

        target_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = target_path.suffix.lower()

        if suffix == ".fen":
            fen_text = str(self.analysis_env.render("fen"))
            target_path.write_text(fen_text + "\n", encoding="utf-8")
            self.analysis_status = f"Đã lưu FEN: {target_path.name}"
            return target_path

        if suffix == ".jsonl":
            payload = {
                "event": self.analysis_headers.get("Event", "101_TTNTNC AI Analysis"),
                "date": time.strftime("%Y.%m.%d"),
                "white": self.analysis_headers.get("White", "White"),
                "black": self.analysis_headers.get("Black", "Black"),
                "result": self.analysis_headers.get("Result", "*"),
                "annotator": self.analysis_agent_id.upper(),
                "opening_fen": self.analysis_initial_fen,
                "current_fen": str(self.analysis_env.render("fen")),
                "moves_uci": [r.action.uci() for r in self.analysis_records],
                "moves_san": [r.san for r in self.analysis_records],
                "ply_evals": {str(k): v for k, v in self.analysis_ply_evals.items()},
                "move_grades": {
                    str(k): {
                        "played_san": g.get("played_san"),
                        "best_san": g.get("best_san"),
                        "label": g.get("label"),
                        "pawns_lost": round(float(g.get("pawns_lost", 0.0)), 3),
                    }
                    for k, g in self.analysis_move_grades.items()
                },
            }
            target_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
            self.analysis_status = f"Đã lưu JSONL: {target_path.name}"
            return target_path

        moves = [r.action for r in self.analysis_records]
        headers = {
            "Event": self.analysis_headers.get("Event", "101_TTNTNC AI Analysis"),
            "Site": "ChessPygameApp Analysis Tab",
            "Date": time.strftime("%Y.%m.%d"),
            "White": self.analysis_headers.get("White", "White"),
            "Black": self.analysis_headers.get("Black", "Black"),
            "Result": self.analysis_headers.get("Result", "*"),
            "Annotator": self.analysis_agent_id.upper(),
        }
        pgn_str = export_game_to_pgn(moves=moves, headers=headers, initial_fen=self.analysis_initial_fen)
        target_path.write_text(pgn_str, encoding="utf-8")
        self.analysis_status = f"Đã lưu PGN: {target_path.name}"
        return target_path

    def _play_what_if_move_on_analysis_board(self, action: Any) -> None:
        """Đi thử 1 nước trên bàn cờ Analysis (nhánh giả định What-If) và tự động gọi AI phân tích thế cờ mới."""
        san = self.analysis_env.san(action)
        self.analysis_env.step(action)
        self.analysis_records = self.analysis_records[: self.analysis_index]
        self.analysis_records.append(MoveRecord(action, san, self.analysis_env.clone(), 0.0))
        self.analysis_is_what_if = True
        self._quick_populate_eval_curve()
        self._set_analysis_index(len(self.analysis_records), auto_run=self.analysis_auto_analyze)
        self.analysis_status = f"Nhánh thử nghiệm (What-If): vừa đi {san}"

    def _restore_original_analysis_line(self) -> None:
        """Khôi phục lại mạch ván đấu gốc trước khi thử nghiệm nhánh What-If."""
        if not self.analysis_is_what_if:
            return
        self.analysis_records = [
            MoveRecord(r.action, r.san, r.snapshot.clone(), r.elapsed)
            for r in self.analysis_base_records
        ]
        self.analysis_is_what_if = False
        self._quick_populate_eval_curve()
        self._set_analysis_index(min(self.analysis_index, len(self.analysis_records)), auto_run=self.analysis_auto_analyze)
        self.analysis_status = "Đã khôi phục mạch ván đấu gốc"

    def _handle_analysis_key(self, key: int, pygame: Any) -> bool:
        if key == pygame.K_t:
            if self.analysis_submode == "thinking":
                self.analysis_submode = "review"
                self.thinking_playing = False
            else:
                self._enter_thinking_submode()
            return True
        if self.analysis_submode == "thinking":
            return self._handle_thinking_key(key, pygame)
        if key == pygame.K_ESCAPE:
            if self.analysis_dropdown_open is not None:
                self.analysis_dropdown_open = None
            else:
                self.analysis_selected_square = None
            return True
        if key == pygame.K_LEFT:
            self._set_analysis_index(self.analysis_index - 1)
        elif key == pygame.K_RIGHT:
            self._set_analysis_index(self.analysis_index + 1)
        elif key == pygame.K_HOME:
            self._set_analysis_index(0)
        elif key == pygame.K_END:
            self._set_analysis_index(len(self.analysis_records))
        elif key == pygame.K_f:
            self.flipped = not self.flipped
        elif key == pygame.K_SPACE:
            self._trigger_position_analysis(force=True)
        elif key == pygame.K_c:
            self._trigger_multi_agent_comparison()
        return True

    def _handle_analysis_mousewheel(self, wheel_y: int) -> None:
        if self.analysis_submode == "thinking":
            if self.thinking_dropdown_open:
                max_sc = max(0, len(list_full_board_agents()) - 5)
                self.thinking_dropdown_scroll = max(0, min(max_sc, self.thinking_dropdown_scroll - wheel_y))
            elif self.thinking_trace is not None and self.thinking_trace.steps:
                self.thinking_playing = False
                self.thinking_step_idx = max(
                    0, min(len(self.thinking_trace.steps) - 1, self.thinking_step_idx - wheel_y)
                )
                self.thinking_pv_preview_plies = 0
            return
        if self.analysis_dropdown_open == "agent":
            max_sc = max(0, len(list_full_board_agents()) - 5)
            self.analysis_dropdown_scroll = max(0, min(max_sc, self.analysis_dropdown_scroll - wheel_y))
            return
        if self.analysis_dropdown_open == "game":
            max_sc = max(0, len(self.analysis_loaded_games) - 5)
            self.analysis_dropdown_scroll = max(0, min(max_sc, self.analysis_dropdown_scroll - wheel_y))
            return
        total_rows = (len(self.analysis_records) + 1) // 2
        max_scroll = max(0, total_rows - 8)
        self.analysis_history_scroll = max(0, min(max_scroll, self.analysis_history_scroll - wheel_y))

    def _handle_analysis_click(self, x: int, y: int, pygame_mod: Any = None) -> None:
        if self.analysis_submode == "thinking":
            self._handle_thinking_click(x, y)
            return
        # 1. Nếu đang mở dropdown chọn Agent hoặc chọn Ván đấu trong tệp tải lên
        if self.analysis_dropdown_open == "agent":
            drop_x, drop_y, drop_w, row_h, vis_rows = 12, 336, 246, 30, 5
            list_h = row_h * vis_rows
            agents = list_full_board_agents()
            max_sc = max(0, len(agents) - vis_rows)
            if drop_x <= x <= drop_x + drop_w and drop_y <= y <= drop_y + list_h:
                if x >= drop_x + drop_w - 14 and max_sc > 0:
                    ratio = max(0.0, min(1.0, (y - drop_y) / float(list_h)))
                    self.analysis_dropdown_scroll = round(ratio * max_sc)
                    return
                idx = self.analysis_dropdown_scroll + (y - drop_y) // row_h
                if 0 <= idx < len(agents):
                    self.analysis_agent_id = agents[idx]
                    if self.analysis_auto_analyze:
                        self._trigger_position_analysis()
                self.analysis_dropdown_open = None
                return
            self.analysis_dropdown_open = None
            return

        if self.analysis_dropdown_open == "game":
            drop_x, drop_y, drop_w, row_h, vis_rows = 12, 250, 246, 30, 5
            list_h = row_h * vis_rows
            games = self.analysis_loaded_games
            max_sc = max(0, len(games) - vis_rows)
            if drop_x <= x <= drop_x + drop_w and drop_y <= y <= drop_y + list_h:
                if x >= drop_x + drop_w - 14 and max_sc > 0:
                    ratio = max(0.0, min(1.0, (y - drop_y) / float(list_h)))
                    self.analysis_dropdown_scroll = round(ratio * max_sc)
                    return
                idx = self.analysis_dropdown_scroll + (y - drop_y) // row_h
                if 0 <= idx < len(games):
                    self.analysis_selected_game_idx = idx
                    self._load_analysis_game_entry(games[idx])
                self.analysis_dropdown_open = None
                return
            self.analysis_dropdown_open = None
            return

        # 2. Cột trái (x < 270): Nguồn ván đấu & Cấu hình Agent phân tích
        if x < self.LEFT_WIDTH:
            # Hai nút chọn nguồn ván đấu: [1. Ván Tab Play] | [2. Tải ván đấu lên]
            if 12 <= x <= 258 and 82 <= y <= 116:
                self._sync_analysis_from_play()
                return
            if 12 <= x <= 258 and 122 <= y <= 156:
                self.analysis_source_mode = "upload"
                self._browse_and_load_analysis_file()
                return
            # Nút phụ: [Dán FEN/PGN] | [Lưu PGN] | [Mẫu WAC]
            if 164 <= y <= 194:
                if 12 <= x <= 92:
                    self._paste_analysis_from_clipboard()
                    return
                if 98 <= x <= 176:
                    self._export_analysis_to_pgn()
                    return
                if 182 <= x <= 258:
                    wac_path = Path("resources/benchmark_positions.epd")
                    if wac_path.exists():
                        self._load_analysis_from_file(wac_path)
                    return
            # Hộp chọn ván trong file đã tải (nếu có nhiều ván/thế cờ)
            if 12 <= x <= 258 and 216 <= y <= 248 and self.analysis_loaded_games:
                self.analysis_dropdown_open = "game"
                self.analysis_dropdown_scroll = max(
                    0, min(max(0, len(self.analysis_loaded_games) - 5), self.analysis_selected_game_idx - 1)
                )
                return
            # Mở Dropdown chọn Agent phân tích
            if 12 <= x <= 258 and 300 <= y <= 334:
                self.analysis_dropdown_open = "agent"
                agents = list_full_board_agents()
                c_idx = agents.index(self.analysis_agent_id) if self.analysis_agent_id in agents else 0
                self.analysis_dropdown_scroll = max(0, min(max(0, len(agents) - 5), c_idx - 1))
                return
            # Thanh trượt Time / Workload cho Agent phân tích
            if 12 <= x <= 258 and 346 <= y <= 382:
                self.dragging_slider = "analysis_time"
                self._update_slider_from_mouse(x, y)
                return
            if 12 <= x <= 258 and 390 <= y <= 426:
                self.dragging_slider = "analysis_workload"
                self._update_slider_from_mouse(x, y)
                return
            # Bật/tắt Tự động phân tích khi chuyển nước
            if 12 <= x <= 258 and 434 <= y <= 462:
                self.analysis_auto_analyze = not self.analysis_auto_analyze
                if self.analysis_auto_analyze:
                    self._trigger_position_analysis()
                return
            # Nút [Đề xuất nước tốt nhất]
            if 12 <= x <= 258 and 472 <= y <= 512:
                self.analysis_right_view = "single"
                self._trigger_position_analysis(force=True)
                return
            # Nút [So sánh Hội đồng AI]
            if 12 <= x <= 258 and 520 <= y <= 556:
                self._trigger_multi_agent_comparison()
                return
            # Nút [Quét toàn bộ ván đấu]
            if 12 <= x <= 258 and 564 <= y <= 600:
                self._trigger_full_game_scan()
                return
            # Nút [Đi thử nước AI đề xuất] hoặc [Khôi phục ván gốc]
            if 12 <= x <= 258 and 608 <= y <= 640:
                if self.analysis_is_what_if:
                    self._restore_original_analysis_line()
                else:
                    cached = self.analysis_cache.get(self._current_analysis_cache_key())
                    best_mv = cached.get("best_move") if cached else None
                    if best_mv is not None and best_mv in self.analysis_env.legal_actions():
                        self._play_what_if_move_on_analysis_board(best_mv)
                return
            # Nút [Đảo bàn cờ (F)]
            if 12 <= x <= 258 and 648 <= y <= 680:
                self.flipped = not self.flipped
                return
            # Nút [Mô phỏng tư duy AI (T)] -> mở sub-mode trực quan hóa quá trình suy luận của Agent
            if 12 <= x <= 258 and 686 <= y <= 722:
                self._enter_thinking_submode()
                return
            return

        # 3. Cột giữa (270 <= x < 940): Bàn cờ tương tác & Biểu đồ biến thiên thế trận (Eval Graph)
        if x < self.LEFT_WIDTH + self.ARENA_WIDTH:
            arena_x = self.LEFT_WIDTH
            board_x = arena_x + (self.ARENA_WIDTH - self.BOARD_SIZE) // 2
            board_y = self.TAB_HEIGHT + 42
            if board_x <= x < board_x + self.BOARD_SIZE and board_y <= y < board_y + self.BOARD_SIZE:
                sq = self._square_at(x - board_x, y - board_y)
                legal_moves = self.analysis_env.legal_actions()
                if self.analysis_selected_square is None:
                    if any(m.from_square == sq for m in legal_moves):
                        self.analysis_selected_square = sq
                    return
                chosen = next(
                    (
                        m for m in legal_moves
                        if m.from_square == self.analysis_selected_square
                        and m.to_square == sq
                        and (m.promotion is None or m.promotion == 5)
                    ),
                    None,
                )
                if chosen is not None:
                    self._play_what_if_move_on_analysis_board(chosen)
                else:
                    self.analysis_selected_square = (
                        sq if any(m.from_square == sq for m in legal_moves) else None
                    )
                return

            # Click trên Biểu đồ biến thiên thế trận (Eval Curve Graph) để nhảy tới nước đi tương ứng
            graph_rect = pygame.Rect(arena_x + 63, self.TAB_HEIGHT + 632, 544, 72)
            if graph_rect.collidepoint(x, y) and self.analysis_records:
                ratio = max(0.0, min(1.0, (x - (graph_rect.x + 12)) / float(max(1, graph_rect.width - 24))))
                target_ply = round(ratio * len(self.analysis_records))
                self._set_analysis_index(target_ply)
                return
            return

        # 4. Cột phải (x >= 940): Chuyển tab Chi tiết / Hội đồng AI, Click chọn nước đi trong Move History & Replay
        if 952 <= x <= 1268 and 54 <= y <= 82:
            if x < 1110:
                self.analysis_right_view = "single"
            else:
                self.analysis_right_view = "multi"
                fen = str(self.analysis_env.render("fen"))
                if fen not in self.analysis_multi_results:
                    self._trigger_multi_agent_comparison()
            return

        # Click trên bảng Hội đồng AI (Multi-Agent) để đổi sang Agent đó (ry = 124 + r_i * 46, h = 40)
        if self.analysis_right_view == "multi" and 952 <= x <= 1268 and 124 <= y <= 400:
            fen = str(self.analysis_env.render("fen"))
            rows = self.analysis_multi_results.get(fen, [])
            rel_y = y - 124
            r_idx = rel_y // 46
            if 0 <= r_idx < len(rows) and (rel_y % 46) <= 40:
                chosen_aid = rows[r_idx].get("agent_id")
                if chosen_aid in list_full_board_agents():
                    self.analysis_agent_id = chosen_aid
                    self.analysis_right_view = "single"
                    self._trigger_position_analysis()
            return

        # Click hoặc kéo thanh cuộn trong danh sách MOVE HISTORY của Tab Analysis (y: 450..652)
        if 952 <= x <= 1268 and 450 <= y <= 652:
            total_rows = (len(self.analysis_records) + 1) // 2
            visible_rows = 8
            max_scroll = max(0, total_rows - visible_rows)
            if x >= 1248 and max_scroll > 0:
                self.dragging_slider = "analysis_history_scroll"
                self._update_slider_from_mouse(x, y)
                return
            row_offset = (y - 460) // 23
            if 0 <= row_offset < visible_rows:
                turn_idx = self.analysis_history_scroll + row_offset
                if 0 <= turn_idx < total_rows:
                    w_ply = turn_idx * 2 + 1
                    b_ply = turn_idx * 2 + 2
                    if x >= 1094 and b_ply <= len(self.analysis_records):
                        self._set_analysis_index(b_ply)
                    elif w_ply <= len(self.analysis_records):
                        self._set_analysis_index(w_ply)
            return

        # Hàng nút điều hướng Replay ở đáy cột phải (y: 675..709)
        if 675 <= y <= 709 and 952 <= x <= 1268:
            btn_idx = (x - 952) // 64
            if btn_idx == 0:
                self._set_analysis_index(0)
            elif btn_idx == 1:
                self._set_analysis_index(self.analysis_index - 1)
            elif btn_idx == 2:
                self._trigger_position_analysis(force=True)
            elif btn_idx == 3:
                self._set_analysis_index(self.analysis_index + 1)
            elif btn_idx == 4:
                self._set_analysis_index(len(self.analysis_records))

    def _draw_board_arrow(
        self,
        screen: Any,
        pygame: Any,
        board_x: int,
        board_y: int,
        from_sq: int,
        to_sq: int,
        color: tuple[int, int, int, int],
        width: int = 10,
    ) -> None:
        """Vẽ mũi tên bán trong suốt nối từ ô `from_sq` tới ô `to_sq` trên bàn cờ phân tích."""
        import math

        tile = self.BOARD_SIZE // 8
        fx, fy = self._screen_square(from_sq)
        tx, ty = self._screen_square(to_sq)
        start_x = board_x + fx * tile + tile // 2
        start_y = board_y + fy * tile + tile // 2
        end_x = board_x + tx * tile + tile // 2
        end_y = board_y + ty * tile + tile // 2

        dx = end_x - start_x
        dy = end_y - start_y
        dist = math.hypot(dx, dy)
        if dist < 4.0:
            return
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux

        head_len = 22.0
        head_half_w = 14.0
        half_shaft = width / 2.0
        shaft_end_x = end_x - ux * head_len
        shaft_end_y = end_y - uy * head_len

        overlay = pygame.Surface(self.WINDOW_SIZE, pygame.SRCALPHA)
        shaft_pts = [
            (start_x + px * half_shaft, start_y + py * half_shaft),
            (shaft_end_x + px * half_shaft, shaft_end_y + py * half_shaft),
            (shaft_end_x - px * half_shaft, shaft_end_y - py * half_shaft),
            (start_x - px * half_shaft, start_y - py * half_shaft),
        ]
        head_pts = [
            (end_x, end_y),
            (shaft_end_x + px * head_half_w, shaft_end_y + py * head_half_w),
            (shaft_end_x - px * head_half_w, shaft_end_y - py * head_half_w),
        ]
        pygame.draw.polygon(overlay, color, shaft_pts)
        pygame.draw.polygon(overlay, color, head_pts)
        pygame.draw.circle(overlay, color, (int(start_x), int(start_y)), int(half_shaft))
        screen.blit(overlay, (0, 0))

    def _draw_analysis_tab(self, screen: Any, pygame: Any) -> None:
        if self.analysis_submode == "thinking":
            self._draw_thinking_submode(screen, pygame)
            return
        # Bố cục 3 cột đồng nhất với Tab Play: Trái (270px) | Giữa (670px) | Phải (340px)
        self._draw_analysis_left_panel(screen, pygame)
        self._draw_analysis_center_arena(screen, pygame)
        self._draw_analysis_right_panel(screen, pygame)

    def _draw_analysis_left_panel(self, screen: Any, pygame: Any) -> None:
        rect = pygame.Rect(0, self.TAB_HEIGHT, self.LEFT_WIDTH, 716)
        pygame.draw.rect(screen, self.SIDEBAR, rect)
        pygame.draw.line(screen, self.BORDER, (269, 44), (269, 760), 1)
        font = pygame.font.SysFont("segoeui", 14, bold=True)
        sec_font = pygame.font.SysFont("segoeui", 13, bold=True)
        small = pygame.font.SysFont("segoeui", 12)
        mono = pygame.font.SysFont("consolas", 11, bold=True)

        # 1. NGUỒN VÁN ĐẤU (GAME SOURCE)
        self._blit_icon_text(
            screen, pygame, "database", 15, self.MUTED,
            font.render("1. NGUỒN VÁN ĐẤU", True, self.MUTED),
            pos=(14, 54), gap=7,
        )

        is_play_src = self.analysis_source_mode == "play"
        btn_play_src = pygame.Rect(12, 82, 246, 34)
        btn_upload_src = pygame.Rect(12, 122, 246, 34)

        for btn, active, icon_name, label in (
            (btn_play_src, is_play_src, "play", f"1. Ván vừa chơi (Tab Play · {len(self.records)}p)"),
            (btn_upload_src, not is_play_src, "upload", "2. Tải ván đấu lên (PGN/FEN/EPD)"),
        ):
            pygame.draw.rect(screen, self.SELECTED_BG if active else self.SURFACE, btn, border_radius=7)
            pygame.draw.rect(screen, self.ACCENT if active else self.BORDER, btn, 2 if active else 1, border_radius=7)
            self._blit_icon_text(
                screen, pygame, icon_name, 14, self.ACCENT if active else self.MUTED,
                small.render(label, True, self.TEXT if active else self.MUTED),
                pos=(btn.x + 10, btn.y + 8), gap=7,
            )

        # Hàng nút tiện ích nhanh: Dán Clipboard | Xuất file (chọn nơi lưu) | Tập WAC mẫu
        quick_btns = [
            (pygame.Rect(12, 164, 80, 28), "Dán FEN/PGN"),
            (pygame.Rect(98, 164, 78, 28), "Xuất file"),
            (pygame.Rect(182, 164, 76, 28), "WAC-50"),
        ]
        for q_rect, q_lbl in quick_btns:
            pygame.draw.rect(screen, self.PANEL_2, q_rect, border_radius=6)
            pygame.draw.rect(screen, self.BORDER, q_rect, 1, border_radius=6)
            s_txt = small.render(q_lbl, True, self.ACCENT)
            screen.blit(s_txt, s_txt.get_rect(center=q_rect.center))

        # Hiển thị thông tin nguồn ván đấu hoặc dropdown chọn ván nếu tệp có nhiều ván
        screen.blit(small.render("Ván / Thế cờ đang mở:", True, self.MUTED), (14, 198))
        game_box = pygame.Rect(12, 216, 246, 30)
        is_game_open = self.analysis_dropdown_open == "game"
        pygame.draw.rect(screen, self.SELECTED_BG if is_game_open else self.CARD_DARK, game_box, border_radius=6)
        pygame.draw.rect(screen, self.ACCENT if is_game_open else self.BORDER, game_box, 1, border_radius=6)
        title_trim = self.analysis_source_title[:30]
        screen.blit(small.render(title_trim, True, self.TEXT), (20, 223))
        if len(self.analysis_loaded_games) > 1:
            screen.blit(small.render("▲" if is_game_open else "▼", True, self.ACCENT), (240, 223))

        # 2. CHỌN AI AGENT ĐỀ XUẤT NƯỚC ĐI
        self._blit_icon_text(
            screen, pygame, "bot", 15, self.MUTED,
            font.render("2. CHỌN AI AGENT PHÂN TÍCH", True, self.MUTED),
            pos=(14, 274), gap=7,
        )
        short_names = {
            "level1": "L1 · Random Baseline",
            "level2": "L2 · Heuristic 6-Tier",
            "level3": "L3 · Alpha-Beta + TT + QS",
            "level4": "L4 · MCTS (Pure UCT)",
            "level5": "L5 · Supervised ResNet",
            "level7": "L7 · Guided MCTS (PUCT)",
            "level8": "L8 · AlphaZero Self-Play",
        }
        agent_box = pygame.Rect(12, 300, 246, 34)
        is_ag_open = self.analysis_dropdown_open == "agent"
        pygame.draw.rect(screen, self.SELECTED_BG if is_ag_open else self.SURFACE, agent_box, border_radius=7)
        pygame.draw.rect(screen, self.ACCENT if is_ag_open else self.BORDER_STRONG, agent_box, 2 if is_ag_open else 1, border_radius=7)
        self._blit_icon_text(
            screen, pygame, "bot", 15, self.ACCENT,
            sec_font.render(short_names.get(self.analysis_agent_id, self.analysis_agent_id), True, self.TEXT),
            pos=(22, 308), gap=8,
        )
        screen.blit(small.render("▲" if is_ag_open else "▼", True, self.ACCENT), (240, 309))

        # Thanh trượt Time Limit & Workload cho Agent phân tích
        is_time = self.analysis_budget_mode == "time"
        self._draw_slider_control(
            screen, pygame, small, mono,
            x=12, y=346, width=246,
            title="Thời gian / nước",
            value_text=f"{self.analysis_time_limit:.1f}s",
            steps=self.TIME_STEPS,
            current_val=self.analysis_time_limit,
            active=is_time,
        )
        self._draw_slider_control(
            screen, pygame, small, mono,
            x=12, y=390, width=246,
            title="Số Nodes / Sims",
            value_text=f"{self.analysis_workload}",
            steps=self.WORKLOAD_STEPS,
            current_val=self.analysis_workload,
            active=not is_time,
        )

        # Checkbox tự động phân tích khi chuyển nước
        auto_rect = pygame.Rect(12, 434, 246, 28)
        pygame.draw.rect(screen, self.SELECTED_BG if self.analysis_auto_analyze else self.SURFACE, auto_rect, border_radius=6)
        pygame.draw.rect(screen, self.ACCENT if self.analysis_auto_analyze else self.BORDER, auto_rect, 1, border_radius=6)
        chk = "☑" if self.analysis_auto_analyze else "☐"
        screen.blit(small.render(f"{chk} Tự động phân tích khi chuyển nước", True, self.TEXT), (20, 440))

        # Các nút tác vụ phân tích
        analyze_btn = pygame.Rect(12, 472, 246, 40)
        pygame.draw.rect(screen, self.ACCENT, analyze_btn, border_radius=7)
        self._blit_icon_text(
            screen, pygame, "play", 15, self.ACCENT_TEXT,
            sec_font.render("Đề xuất nước tốt nhất [Space]", True, self.ACCENT_TEXT),
            center_rect=analyze_btn, gap=7,
        )

        council_btn = pygame.Rect(12, 520, 246, 36)
        pygame.draw.rect(screen, self.SURFACE, council_btn, border_radius=7)
        pygame.draw.rect(screen, self.ACCENT, council_btn, 1, border_radius=7)
        self._blit_icon_text(
            screen, pygame, "trophy", 14, self.ACCENT,
            sec_font.render("So sánh Hội đồng AI [C]", True, self.ACCENT),
            center_rect=council_btn, gap=7,
        )

        scan_btn = pygame.Rect(12, 564, 246, 36)
        pygame.draw.rect(
            screen,
            (160, 62, 62) if self.analysis_scan_running else self.SURFACE,
            scan_btn,
            border_radius=7,
        )
        pygame.draw.rect(screen, self.BORDER_STRONG, scan_btn, 1, border_radius=7)
        scan_lbl = (
            f"Dừng quét ({int(self.analysis_scan_progress * 100)}%)"
            if self.analysis_scan_running
            else "Quét đánh giá toàn ván đấu"
        )
        self._blit_icon_text(
            screen, pygame, "refresh-cw", 14, self.TEXT,
            small.render(scan_lbl, True, self.TEXT),
            center_rect=scan_btn, gap=7,
        )

        whatif_btn = pygame.Rect(12, 608, 246, 32)
        pygame.draw.rect(
            screen,
            self.SELECTED_BG if self.analysis_is_what_if else self.PANEL_2,
            whatif_btn,
            border_radius=6,
        )
        pygame.draw.rect(
            screen,
            self.ORANGE if self.analysis_is_what_if else self.BORDER,
            whatif_btn,
            1,
            border_radius=6,
        )
        w_lbl = "Khôi phục mạch ván gốc" if self.analysis_is_what_if else "Đi thử nước đề xuất của AI"
        w_col = self.ORANGE if self.analysis_is_what_if else self.TEXT
        screen.blit(small.render(w_lbl, True, w_col), small.render(w_lbl, True, w_col).get_rect(center=whatif_btn.center))

        flip_btn = pygame.Rect(12, 648, 246, 32)
        pygame.draw.rect(screen, self.SURFACE, flip_btn, border_radius=6)
        pygame.draw.rect(screen, self.BORDER, flip_btn, 1, border_radius=6)
        self._blit_icon_text(
            screen, pygame, "refresh-cw", 13, self.MUTED,
            small.render("Đảo chiều bàn cờ [F]", True, self.TEXT),
            center_rect=flip_btn, gap=7,
        )

        # Nút mở chế độ Mô phỏng tư duy AI ngay trong Tab Analysis
        think_btn = pygame.Rect(12, 686, 246, 36)
        pygame.draw.rect(screen, self.SELECTED_BG, think_btn, border_radius=7)
        pygame.draw.rect(screen, self.GREEN, think_btn, 2, border_radius=7)
        self._blit_icon_text(
            screen, pygame, "eclipse", 15, self.GREEN,
            sec_font.render("Mô phỏng tư duy AI [T]", True, self.GREEN),
            center_rect=think_btn, gap=7,
        )

        # Dòng trạng thái dưới cùng cột trái
        screen.blit(small.render(self.analysis_status[:36], True, self.MUTED), (14, 728))

        # Vẽ danh sách Dropdown đè lên trên nếu đang mở
        if self.analysis_dropdown_open == "agent":
            agents = list_full_board_agents()
            vis_rows, row_h = 5, 30
            d_rect = pygame.Rect(12, 336, 246, vis_rows * row_h)
            pygame.draw.rect(screen, self.CARD_DARK, d_rect, border_radius=7)
            pygame.draw.rect(screen, self.ACCENT, d_rect, 2, border_radius=7)
            for r_i, aid in enumerate(agents[self.analysis_dropdown_scroll : self.analysis_dropdown_scroll + vis_rows]):
                ir = pygame.Rect(16, 338 + r_i * row_h, 224, row_h - 4)
                sel = aid == self.analysis_agent_id
                if sel:
                    pygame.draw.rect(screen, self.SELECTED_BG, ir, border_radius=5)
                screen.blit(
                    small.render(short_names.get(aid, aid), True, self.ACCENT if sel else self.TEXT),
                    (ir.x + 8, ir.y + 5),
                )
            max_sc = max(1, len(agents) - vis_rows)
            sb = pygame.Rect(246, 340, 6, vis_rows * row_h - 8)
            pygame.draw.rect(screen, self.CLOCK_BG, sb, border_radius=3)
            th_h = max(20, int(sb.height * (vis_rows / float(max(1, len(agents))))))
            th_y = sb.y + int((sb.height - th_h) * (self.analysis_dropdown_scroll / float(max_sc)))
            pygame.draw.rect(screen, self.ACCENT, pygame.Rect(sb.x, th_y, 6, th_h), border_radius=3)

        elif self.analysis_dropdown_open == "game" and self.analysis_loaded_games:
            games = self.analysis_loaded_games
            vis_rows = min(5, len(games))
            row_h = 30
            d_rect = pygame.Rect(12, 250, 246, vis_rows * row_h)
            pygame.draw.rect(screen, self.CARD_DARK, d_rect, border_radius=7)
            pygame.draw.rect(screen, self.ACCENT, d_rect, 2, border_radius=7)
            for r_i, g_item in enumerate(games[self.analysis_dropdown_scroll : self.analysis_dropdown_scroll + vis_rows]):
                idx = self.analysis_dropdown_scroll + r_i
                ir = pygame.Rect(16, 252 + r_i * row_h, 224, row_h - 4)
                sel = idx == self.analysis_selected_game_idx
                if sel:
                    pygame.draw.rect(screen, self.SELECTED_BG, ir, border_radius=5)
                screen.blit(
                    small.render(str(g_item.get("title", ""))[:30], True, self.ACCENT if sel else self.TEXT),
                    (ir.x + 6, ir.y + 5),
                )

    def _draw_analysis_center_arena(self, screen: Any, pygame: Any) -> None:
        import chess

        arena_x = self.LEFT_WIDTH
        rect = pygame.Rect(arena_x, self.TAB_HEIGHT, self.ARENA_WIDTH, 716)
        self._draw_background_layer(screen, pygame, rect)
        board_x = arena_x + (self.ARENA_WIDTH - self.BOARD_SIZE) // 2
        board_y = self.TAB_HEIGHT + 42

        font = pygame.font.SysFont("segoeui", 14, bold=True)
        small = pygame.font.SysFont("segoeui", 12)
        mono = pygame.font.SysFont("consolas", 12, bold=True)

        # Thanh tiêu đề thông tin cặp đấu & chú thích mũi tên phía trên bàn cờ
        header_bar = pygame.Rect(board_x, self.TAB_HEIGHT + 6, self.BOARD_SIZE, 30)
        pygame.draw.rect(screen, self.SURFACE, header_bar, border_radius=7)
        pygame.draw.rect(screen, self.BORDER, header_bar, 1, border_radius=7)
        w_hdr = self.analysis_headers.get("White", "Trắng")
        b_hdr = self.analysis_headers.get("Black", "Đen")
        match_str = f"{w_hdr} vs {b_hdr}"
        if self.analysis_is_what_if:
            match_str += "  [Nhánh thử nghiệm What-If]"
        screen.blit(font.render(match_str[:38], True, self.ORANGE if self.analysis_is_what_if else self.TEXT), (header_bar.x + 12, header_bar.y + 5))

        # Chú thích màu mũi tên (Xanh lá: Nước AI đề xuất | Cam: Nước thực tế đã đi)
        pygame.draw.circle(screen, self.GREEN, (header_bar.right - 190, header_bar.centery), 5)
        screen.blit(small.render("AI Best", True, self.MUTED), (header_bar.right - 180, header_bar.y + 6))
        pygame.draw.circle(screen, self.ORANGE, (header_bar.right - 110, header_bar.centery), 5)
        screen.blit(small.render("Nước trong ván", True, self.MUTED), (header_bar.right - 100, header_bar.y + 6))

        # Tạm thời chuyển self.env sang self.analysis_env để tái sử dụng hàm _draw_board chuẩn
        saved_env = self.env
        saved_records = self.records
        saved_replay_idx = self.replay_index
        saved_sel_sq = self.selected_square
        saved_promo = self.promotion_pending
        saved_dismissed = self.game_over_dismissed
        try:
            self.env = self.analysis_env
            self.records = self.analysis_records
            self.replay_index = self.analysis_index
            self.selected_square = self.analysis_selected_square
            self.promotion_pending = None
            self.game_over_dismissed = True
            self._draw_board(screen, pygame, board_x, board_y)
        finally:
            self.env = saved_env
            self.records = saved_records
            self.replay_index = saved_replay_idx
            self.selected_square = saved_sel_sq
            self.promotion_pending = saved_promo
            self.game_over_dismissed = saved_dismissed

        # Vẽ thanh Eval Bar dọc bên trái bàn cờ (theo chuẩn công cụ phân tích cờ vua)
        cached = self.analysis_cache.get(self._current_analysis_cache_key())
        white_pawns = float(
            cached.get("white_pawns", self.analysis_ply_evals.get(self.analysis_index, 0.0))
            if cached is not None
            else self.analysis_ply_evals.get(self.analysis_index, 0.0)
        )
        eval_bar_rect = pygame.Rect(board_x - 28, board_y, 18, self.BOARD_SIZE)
        pygame.draw.rect(screen, (32, 38, 50), eval_bar_rect, border_radius=4)
        ratio_w = max(0.03, min(0.97, (white_pawns + 10.0) / 20.0))
        white_h = int(self.BOARD_SIZE * ratio_w)
        if not self.flipped:
            w_rect = pygame.Rect(eval_bar_rect.x, eval_bar_rect.bottom - white_h, eval_bar_rect.width, white_h)
        else:
            w_rect = pygame.Rect(eval_bar_rect.x, eval_bar_rect.y, eval_bar_rect.width, white_h)
        pygame.draw.rect(screen, (238, 240, 245), w_rect, border_radius=4)
        pygame.draw.rect(screen, self.BORDER_STRONG, eval_bar_rect, 1, border_radius=4)
        mid_y = eval_bar_rect.centery
        pygame.draw.line(screen, self.ACCENT, (eval_bar_rect.x, mid_y), (eval_bar_rect.right, mid_y), 2)

        # Vẽ Mũi tên trên bàn cờ:
        # 1) Mũi tên màu Cam cho nước đi thực tế tiếp theo trong ván (nếu đang ở ply < cuối ván)
        if self.analysis_index < len(self.analysis_records):
            actual_next = self.analysis_records[self.analysis_index].action
            self._draw_board_arrow(
                screen,
                pygame,
                board_x,
                board_y,
                actual_next.from_square,
                actual_next.to_square,
                (245, 158, 11, 165),
                width=8,
            )

        # 2) Mũi tên màu Xanh lá cho nước đi tốt nhất mà AI Agent đề xuất
        if cached is not None and cached.get("best_move") is not None:
            best_mv = cached["best_move"]
            self._draw_board_arrow(
                screen,
                pygame,
                board_x,
                board_y,
                best_mv.from_square,
                best_mv.to_square,
                (74, 222, 128, 215),
                width=11,
            )

        # Thanh FEN ở ngay dưới bàn cờ
        fen_bar = pygame.Rect(board_x, self.TAB_HEIGHT + 592, self.BOARD_SIZE, 30)
        pygame.draw.rect(screen, self.CARD_DARK, fen_bar, border_radius=6)
        pygame.draw.rect(screen, self.BORDER, fen_bar, 1, border_radius=6)
        fen_str = str(self.analysis_env.render("fen"))
        s_mono = pygame.font.SysFont("consolas", 11)
        screen.blit(s_mono.render("FEN", True, self.ACCENT), (fen_bar.x + 10, fen_bar.y + 8))
        screen.blit(s_mono.render(fen_str[:68], True, self.TEXT), (fen_bar.x + 44, fen_bar.y + 8))

        # Biểu đồ biến thiên thế trận (Mini Evaluation Graph) có thể click để nhảy tới bước ngoặt
        graph_rect = pygame.Rect(board_x, self.TAB_HEIGHT + 628, self.BOARD_SIZE, 76)
        pygame.draw.rect(screen, self.CARD_DARK, graph_rect, border_radius=8)
        pygame.draw.rect(screen, self.BORDER, graph_rect, 1, border_radius=8)
        mid_gy = graph_rect.centery + 4
        pygame.draw.line(screen, self.BORDER, (graph_rect.x + 10, mid_gy), (graph_rect.right - 10, mid_gy), 1)
        screen.blit(
            pygame.font.SysFont("segoeui", 11, bold=True).render(
                "BIỂU ĐỒ BIẾN THIÊN LƯỢNG GIÁ (Click để nhảy tới nước đi)", True, self.MUTED
            ),
            (graph_rect.x + 10, graph_rect.y + 4),
        )

        total_plies = len(self.analysis_records)
        if total_plies > 0:
            gx0 = graph_rect.x + 12
            gw = graph_rect.width - 24
            gh_half = 24.0
            pts: list[tuple[int, int]] = []
            for p_i in range(total_plies + 1):
                ev_p = max(-8.0, min(8.0, float(self.analysis_ply_evals.get(p_i, 0.0))))
                px = gx0 + int(gw * (p_i / float(max(1, total_plies))))
                py = int(mid_gy - (ev_p / 8.0) * gh_half)
                pts.append((px, py))
            if len(pts) >= 2:
                pygame.draw.lines(screen, self.ACCENT, False, pts, 2)
            # Đánh dấu các điểm Blunder / Mistake trên đồ thị
            for p_i, grade in self.analysis_move_grades.items():
                if 0 <= p_i <= total_plies and grade.get("label") in ("Blunder", "Mistake"):
                    gx, gy = pts[p_i]
                    pygame.draw.circle(screen, grade.get("color", (239, 68, 68)), (gx, gy), 4)
            # Đường dọc đánh dấu vị trí nước đi hiện tại đang xem
            curr_x, curr_y = pts[min(self.analysis_index, len(pts) - 1)]
            pygame.draw.line(screen, self.ORANGE, (curr_x, graph_rect.y + 20), (curr_x, graph_rect.bottom - 6), 2)
            pygame.draw.circle(screen, self.ORANGE, (curr_x, curr_y), 5)

    def _draw_analysis_right_panel(self, screen: Any, pygame: Any) -> None:
        rect = pygame.Rect(self.LEFT_WIDTH + self.ARENA_WIDTH, self.TAB_HEIGHT, self.RIGHT_WIDTH, 716)
        pygame.draw.rect(screen, self.SIDEBAR, rect)
        pygame.draw.line(screen, self.BORDER, (940, 44), (940, 760), 1)
        font = pygame.font.SysFont("segoeui", 13, bold=True)
        small = pygame.font.SysFont("segoeui", 12)
        mono = pygame.font.SysFont("consolas", 12, bold=True)

        # 2 Sub-tab ở đỉnh cột phải: [Đề xuất của Agent] | [Hội đồng AI (6 Agents)]
        for idx, (v_key, v_label) in enumerate((("single", "Đề xuất của Agent"), ("multi", "Hội đồng AI (So sánh)"))):
            t_rect = pygame.Rect(952 + idx * 160, 54, 156, 28)
            sel = self.analysis_right_view == v_key
            pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, t_rect, border_radius=6)
            pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, t_rect, 2 if sel else 1, border_radius=6)
            lbl = small.render(v_label, True, self.ACCENT if sel else self.TEXT)
            screen.blit(lbl, lbl.get_rect(center=t_rect.center))

        fen = str(self.analysis_env.render("fen"))
        cached = self.analysis_cache.get(self._current_analysis_cache_key(fen))

        if self.analysis_right_view == "single":
            # Thẻ AI Recommendation & Evaluation
            card = pygame.Rect(952, 90, 316, 174)
            pygame.draw.rect(screen, self.SURFACE, card, border_radius=9)
            pygame.draw.rect(screen, self.BORDER, card, 1, border_radius=9)

            if cached is not None:
                ag_name = str(cached.get("agent_name", self.analysis_agent_id))
                best_san = str(cached.get("best_san", "-"))
                best_uci = str(cached.get("best_uci", "-"))
                disp_eval = str(cached.get("display_eval", "0.00"))
                win_p = float(cached.get("win_prob_white", 50.0))
                depth = int(cached.get("depth", 0))
                nodes = int(cached.get("nodes", 0))
                sims = int(cached.get("simulations", 0))
                lat = float(cached.get("latency_ms", 0.0))

                screen.blit(font.render(f"AI ENGINE: {ag_name}", True, self.ACCENT), (964, 98))
                # Huy hiệu Nước đề xuất tốt nhất
                best_box = pygame.Rect(964, 122, 180, 42)
                pygame.draw.rect(screen, self.SELECTED_BG, best_box, border_radius=7)
                pygame.draw.rect(screen, self.GREEN, best_box, 2, border_radius=7)
                screen.blit(small.render("NƯỚC TỐT NHẤT:", True, self.MUTED), (972, 125))
                big_font = pygame.font.SysFont("consolas", 18, bold=True)
                screen.blit(big_font.render(f"{best_san} ({best_uci})", True, self.GREEN), (972, 141))

                # Điểm Eval & Win% bên phải
                eval_box = pygame.Rect(1152, 122, 104, 42)
                pygame.draw.rect(screen, self.CLOCK_BG, eval_box, border_radius=7)
                pygame.draw.rect(screen, self.BORDER, eval_box, 1, border_radius=7)
                screen.blit(big_font.render(disp_eval, True, self.TEXT), (1160, 124))
                screen.blit(small.render(f"Win W: {win_p:.1f}%", True, self.ACCENT), (1160, 144))

                # Top ứng viên (Top Candidates)
                cands = cached.get("top_candidates", [])
                cand_str = "  |  ".join(f"{ idx + 1 }. {s} ({ev})" for idx, (s, _, ev) in enumerate(cands[:3]))
                screen.blit(small.render("Top lựa chọn:", True, self.MUTED), (964, 170))
                screen.blit(pygame.font.SysFont("consolas", 11).render(cand_str[:42], True, self.TEXT), (964, 188))

                # Dòng thông số tìm kiếm (Depth / Nodes / Sims / Latency)
                meta_str = f"Depth: {depth}  ·  Nodes: {nodes}  ·  Sims: {sims}  ·  {lat:.0f}ms"
                screen.blit(pygame.font.SysFont("consolas", 11).render(meta_str, True, self.MUTED), (964, 208))

                # Đánh giá chính nước vừa đi (ply == analysis_index) thay vì chấm nhầm nước kế tiếp
                grade = self.analysis_move_grades.get(self.analysis_index) if self.analysis_index > 0 else None
                if grade is not None:
                    g_rect = pygame.Rect(964, 228, 292, 28)
                    g_col = grade.get("color", self.ACCENT)
                    pygame.draw.rect(screen, self.CLOCK_BG, g_rect, border_radius=6)
                    pygame.draw.rect(screen, g_col, g_rect, 1, border_radius=6)
                    alt_note = ""
                    if grade.get("best_san") and grade.get("played_uci") != grade.get("best_uci"):
                        alt_note = f" | Nên: {grade['best_san']}"
                    g_txt = (
                        f"Vừa đi {grade['played_san']}: {grade['label']} {grade['badge']} "
                        f"(-{grade['pawns_lost']:.2f}P){alt_note}"
                    )
                    screen.blit(pygame.font.SysFont("segoeui", 11, bold=True).render(g_txt[:46], True, g_col), (970, 235))
                elif self.analysis_index == 0:
                    screen.blit(
                        small.render("Thế cờ khởi đầu — bấm > hoặc click nước đi bên dưới.", True, self.MUTED),
                        (964, 234),
                    )
                else:
                    screen.blit(
                        small.render("Bấm lên nước đi bên dưới hoặc kéo quân trên bàn để thử.", True, self.MUTED),
                        (964, 234),
                    )
            else:
                is_busy = self.analysis_future is not None and not self.analysis_future.done()
                msg = "AI Agent đang tính toán nước đi tối ưu..." if is_busy else "Bấm 'Đề xuất nước tốt nhất' để phân tích."
                screen.blit(small.render(msg, True, self.ACCENT if is_busy else self.MUTED), (968, 165))

            # Thẻ Thống kê chất lượng nước đi tách riêng Trắng & Đen kèm Accuracy %
            sum_card = pygame.Rect(952, 272, 316, 152)
            pygame.draw.rect(screen, self.SURFACE, sum_card, border_radius=9)
            pygame.draw.rect(screen, self.BORDER, sum_card, 1, border_radius=9)

            import math

            w_counts = {"Best Move": 0, "Excellent": 0, "Good": 0, "Inaccuracy": 0, "Mistake": 0, "Blunder": 0}
            b_counts = {"Best Move": 0, "Excellent": 0, "Good": 0, "Inaccuracy": 0, "Mistake": 0, "Blunder": 0}
            w_accs: list[float] = []
            b_accs: list[float] = []
            for ply_k, g in self.analysis_move_grades.items():
                lbl = g.get("label", "")
                is_w = bool(g.get("mover_is_white", (ply_k % 2 == 1)))
                loss = max(0.0, float(g.get("pawns_lost", 0.0)))
                mv_acc = 100.0 * math.exp(-0.45 * loss)
                if is_w:
                    if lbl in w_counts:
                        w_counts[lbl] += 1
                    w_accs.append(mv_acc)
                else:
                    if lbl in b_counts:
                        b_counts[lbl] += 1
                    b_accs.append(mv_acc)

            w_acc_str = f"{sum(w_accs) / len(w_accs):.1f}%" if w_accs else "--"
            b_acc_str = f"{sum(b_accs) / len(b_accs):.1f}%" if b_accs else "--"
            src_lbl = getattr(self, "analysis_grade_source", "1-ply")
            screen.blit(
                pygame.font.SysFont("segoeui", 12, bold=True).render(f"CHẤT LƯỢNG ({src_lbl})", True, self.MUTED),
                (962, 278),
            )
            acc_font = pygame.font.SysFont("consolas", 11, bold=True)
            w_badge = acc_font.render(f"Trắng {w_acc_str}", True, self.TEXT)
            b_badge = acc_font.render(f"Đen {b_acc_str}", True, self.ACCENT)
            screen.blit(w_badge, (1106, 279))
            screen.blit(b_badge, (1260 - b_badge.get_width(), 279))

            # Bảng đối xứng 6 hạng: Trắng | Nhãn chất lượng | Đen
            rows_spec = [
                ("Best Move", "!! Best Move", (74, 222, 128)),
                ("Excellent", "! Excellent", (56, 189, 248)),
                ("Good", "+ Good", (163, 230, 53)),
                ("Inaccuracy", "?! Inaccuracy", (250, 204, 21)),
                ("Mistake", "? Mistake", (249, 115, 22)),
                ("Blunder", "?? Blunder", (239, 68, 68)),
            ]
            tiny = pygame.font.SysFont("segoeui", 11, bold=True)
            sy = 299
            for r_i, (key_lbl, disp_lbl, col) in enumerate(rows_spec):
                row_r = pygame.Rect(960, sy, 300, 19)
                if r_i % 2 == 0:
                    pygame.draw.rect(screen, self.CARD_DARK, row_r, border_radius=4)
                wc_s = acc_font.render(str(w_counts[key_lbl]), True, self.TEXT if w_counts[key_lbl] > 0 else self.MUTED)
                bc_s = acc_font.render(str(b_counts[key_lbl]), True, self.TEXT if b_counts[key_lbl] > 0 else self.MUTED)
                mid_s = tiny.render(disp_lbl, True, col)
                screen.blit(wc_s, (986 - wc_s.get_width() // 2, sy + 3))
                screen.blit(mid_s, mid_s.get_rect(center=(1110, sy + 9)))
                screen.blit(bc_s, (1234 - bc_s.get_width() // 2, sy + 3))
                sy += 20

        else:
            # Chế độ xem "Hội đồng AI" (So sánh đề xuất của nhiều Agent trên cùng thế cờ)
            council_card = pygame.Rect(952, 90, 316, 332)
            pygame.draw.rect(screen, self.SURFACE, council_card, border_radius=9)
            pygame.draw.rect(screen, self.BORDER, council_card, 1, border_radius=9)
            screen.blit(font.render("HỘI ĐỒNG AI ĐỀ XUẤT (Click để chọn Agent)", True, self.ACCENT), (962, 98))

            rows = self.analysis_multi_results.get(fen, [])
            if not rows:
                busy = self.analysis_multi_future is not None and not self.analysis_multi_future.done()
                txt = "Đang chạy L2, L3, L4, L5, L7, L8..." if busy else "Bấm 'So sánh Hội đồng AI' để đối chiếu."
                screen.blit(small.render(txt, True, self.ACCENT if busy else self.MUTED), (966, 235))
            else:
                for r_i, item in enumerate(rows[:6]):
                    ry = 124 + r_i * 46
                    r_box = pygame.Rect(960, ry, 300, 40)
                    is_curr = item.get("agent_id") == self.analysis_agent_id
                    pygame.draw.rect(screen, self.SELECTED_BG if is_curr else self.CARD_DARK, r_box, border_radius=6)
                    pygame.draw.rect(screen, self.ACCENT if is_curr else self.BORDER, r_box, 1, border_radius=6)
                    ag_short = str(item.get("agent_name", "")).replace("Level", "L")[:18]
                    screen.blit(small.render(ag_short, True, self.TEXT), (968, ry + 4))
                    aid_i = str(item.get("agent_id", ""))
                    lat_i = float(item.get("latency_ms", 0.0))
                    if aid_i == "level3":
                        sub_metric = f"d={item.get('depth', 0)} · {item.get('nodes', 0)}n · {lat_i:.0f}ms"
                    elif aid_i in ("level4", "level7", "level8"):
                        sub_metric = f"{item.get('simulations', 0)} sims · d={item.get('depth', 0)} · {lat_i:.0f}ms"
                    elif aid_i == "level5":
                        p_top = float(item.get("top_policy_prob", 0.0)) * 100.0
                        sub_metric = f"P={p_top:.0f}% · 1-pass · {lat_i:.0f}ms"
                    elif aid_i == "level2":
                        sub_metric = f"6-Tier · {item.get('nodes', 0)}n · {lat_i:.0f}ms"
                    else:
                        sub_metric = f"{lat_i:.0f}ms"
                    screen.blit(
                        pygame.font.SysFont("consolas", 10).render(sub_metric, True, self.MUTED),
                        (968, ry + 22),
                    )
                    mv_surf = mono.render(f"{item.get('best_san', '-')}", True, self.GREEN)
                    ev_surf = mono.render(f"{item.get('display_eval', '0.00')}", True, self.ACCENT)
                    screen.blit(mv_surf, (1145, ry + 11))
                    screen.blit(ev_surf, (1252 - ev_surf.get_width(), ry + 11))

        # DANH SÁCH NƯỚC ĐI CÓ THANH CUỘN (SCROLLABLE MOVE HISTORY)
        screen.blit(font.render("MOVE HISTORY (Click nước đi để phân tích)", True, self.MUTED), (956, 430))
        total_rows = (len(self.analysis_records) + 1) // 2
        visible_rows = 8
        max_scroll = max(0, total_rows - visible_rows)
        self.analysis_history_scroll = max(0, min(max_scroll, self.analysis_history_scroll))

        hist_card = pygame.Rect(952, 452, 316, 206)
        pygame.draw.rect(screen, self.CARD_DARK, hist_card, border_radius=9)
        pygame.draw.rect(screen, self.BORDER, hist_card, 1, border_radius=9)

        y = 462
        for vis_i in range(visible_rows):
            turn_idx = self.analysis_history_scroll + vis_i
            if turn_idx >= total_rows:
                break
            w_idx = turn_idx * 2
            b_idx = w_idx + 1
            row_rect = pygame.Rect(960, y - 4, 286, 22)
            if turn_idx % 2 == 0:
                pygame.draw.rect(screen, self.SURFACE, row_rect, border_radius=5)
            screen.blit(mono.render(f"{turn_idx + 1}.", True, self.MUTED), (966, y))

            # Nước Trắng + nhãn đánh giá (nếu đã quét)
            w_ply = w_idx + 1
            w_grade = self.analysis_move_grades.get(w_ply)
            w_badge = f" {w_grade['badge']}" if w_grade else ""
            w_col = w_grade["color"] if w_grade else (self.ACCENT if self.analysis_index == w_ply else self.TEXT)
            w_box = pygame.Rect(1002, y - 3, 88, 20)
            if self.analysis_index == w_ply:
                pygame.draw.rect(screen, self.SELECTED_BG, w_box, border_radius=4)
                pygame.draw.rect(screen, self.ACCENT, w_box, 1, border_radius=4)
            screen.blit(mono.render(f"{self.analysis_records[w_idx].san}{w_badge}"[:10], True, w_col), (1008, y))

            # Nước Đen + nhãn đánh giá (nếu có)
            if b_idx < len(self.analysis_records):
                b_ply = b_idx + 1
                b_grade = self.analysis_move_grades.get(b_ply)
                b_badge = f" {b_grade['badge']}" if b_grade else ""
                b_col = b_grade["color"] if b_grade else (self.ACCENT if self.analysis_index == b_ply else self.TEXT)
                b_box = pygame.Rect(1094, y - 3, 88, 20)
                if self.analysis_index == b_ply:
                    pygame.draw.rect(screen, self.SELECTED_BG, b_box, border_radius=4)
                    pygame.draw.rect(screen, self.ACCENT, b_box, 1, border_radius=4)
                screen.blit(mono.render(f"{self.analysis_records[b_idx].san}{b_badge}"[:10], True, b_col), (1100, y))

            # Điểm lượng giá ở cột cuối dòng
            row_ev = self.analysis_ply_evals.get(min(len(self.analysis_records), b_idx + 1), 0.0)
            ev_lbl = pygame.font.SysFont("consolas", 10).render(f"{row_ev:+.1f}", True, self.MUTED)
            screen.blit(ev_lbl, (1240 - ev_lbl.get_width(), y + 2))
            y += 23

        # Thanh cuộn dọc bên phải Move History
        sb_track = pygame.Rect(1254, 458, 8, 192)
        pygame.draw.rect(screen, self.CLOCK_BG, sb_track, border_radius=4)
        if total_rows > visible_rows:
            th_h = max(24, int(sb_track.height * (visible_rows / float(total_rows))))
            th_y = sb_track.y + int((sb_track.height - th_h) * (self.analysis_history_scroll / float(max(1, max_scroll))))
            pygame.draw.rect(screen, self.ACCENT, pygame.Rect(sb_track.x, th_y, 8, th_h), border_radius=4)
        else:
            pygame.draw.rect(screen, self.PANEL_3, sb_track, border_radius=4)

        # Hàng nút điều hướng Replay dưới cùng cột phải
        replay_y = 675
        labels = ["|<", "<", "AI", ">", ">|"]
        for index, label in enumerate(labels):
            b_rect = pygame.Rect(952 + index * 64, replay_y, 58, 34)
            is_ai_btn = index == 2
            pygame.draw.rect(screen, self.SELECTED_BG if is_ai_btn else self.SURFACE, b_rect, border_radius=7)
            pygame.draw.rect(screen, self.ACCENT if is_ai_btn else self.BORDER, b_rect, 1, border_radius=7)
            l_surf = mono.render(label, True, self.ACCENT if is_ai_btn else self.TEXT)
            screen.blit(l_surf, l_surf.get_rect(center=b_rect.center))

    # =========================================================================
    # SUB-MODE TRONG TAB ANALYSIS: MÔ PHỎNG TƯ DUY AI (EXPLAINABLE AI VISUALIZER)
    # =========================================================================

    def _enter_thinking_submode(self, force: bool = False) -> None:
        self.analysis_submode = "thinking"
        self.analysis_dropdown_open = None
        self.thinking_dropdown_open = False
        self.thinking_pv_preview_plies = 0
        self._trigger_thinking_trace(force=force)

    def _trigger_thinking_trace(self, force: bool = False) -> None:
        fen = str(self.analysis_env.render("fen"))
        agent_id = self.analysis_agent_id
        key = self._current_analysis_cache_key(fen, agent_id)

        # Single Source of Truth: ưu tiên lấy trực tiếp vết tư duy đã ghi từ lượt chạy của Tab Analysis (0ms, 100% đồng nhất)
        if not force and key in self.analysis_cache:
            cached = self.analysis_cache[key]
            cached_trace = cached.get("reasoning_trace")
            if cached_trace is not None:
                self.thinking_trace = cached_trace
                self.thinking_step_idx = 0
                self.thinking_pv_preview_plies = 0
                self.thinking_playing = len(cached_trace.steps) > 1
                self.thinking_last_tick = time.perf_counter()
                self.thinking_status = cached_trace.summary
                return

        # Nếu Tab Analysis đang chạy dở đúng thế cờ + Agent + ngân sách này, chờ kết quả chung chứ không chạy trùng
        if (
            not force
            and self.analysis_future is not None
            and not self.analysis_future.done()
            and self.analysis_future_key == key
        ):
            self.thinking_playing = False
            self.thinking_trace = None
            self.thinking_step_idx = 0
            self.thinking_pv_preview_plies = 0
            self.thinking_status = f"Đang đồng bộ kết quả từ {agent_id.upper()}..."
            return

        if self.thinking_future is not None and not self.thinking_future.done():
            if self.thinking_future_key == key and not force:
                return

        played_next = (
            self.analysis_records[self.analysis_index].action
            if self.analysis_index < len(self.analysis_records)
            else None
        )
        b_mode = self.analysis_budget_mode
        t_lim = self.analysis_time_limit
        w_lim = self.analysis_workload

        self.thinking_playing = False
        self.thinking_trace = None
        self.thinking_step_idx = 0
        self.thinking_pv_preview_plies = 0
        self.thinking_future_key = key
        self.thinking_status = f"Đang chạy {agent_id.upper()} & ghi vết tư duy thật..."

        self.thinking_future = self.analysis_executor.submit(
            self._evaluate_position_with_agent,
            fen,
            agent_id,
            b_mode,
            t_lim,
            w_lim,
            None,
            True,
        )

    def _handle_thinking_key(self, key: int, pygame: Any) -> bool:
        if key == pygame.K_ESCAPE:
            if self.thinking_dropdown_open:
                self.thinking_dropdown_open = False
            else:
                self.analysis_submode = "review"
                self.thinking_playing = False
            return True
        if key == pygame.K_f:
            self.flipped = not self.flipped
            return True
        if self.thinking_trace is None or not self.thinking_trace.steps:
            return True
        total = len(self.thinking_trace.steps)
        if key == pygame.K_SPACE:
            if self.thinking_step_idx >= total - 1:
                self.thinking_step_idx = 0
            self.thinking_playing = not self.thinking_playing
            self.thinking_last_tick = time.perf_counter()
        elif key == pygame.K_LEFT:
            self.thinking_playing = False
            self.thinking_step_idx = max(0, self.thinking_step_idx - 1)
            self.thinking_pv_preview_plies = 0
        elif key == pygame.K_RIGHT:
            self.thinking_playing = False
            self.thinking_step_idx = min(total - 1, self.thinking_step_idx + 1)
            self.thinking_pv_preview_plies = 0
        elif key == pygame.K_HOME:
            self.thinking_playing = False
            self.thinking_step_idx = 0
            self.thinking_pv_preview_plies = 0
        elif key == pygame.K_END:
            self.thinking_playing = False
            self.thinking_step_idx = total - 1
            self.thinking_pv_preview_plies = 0
        return True

    def _handle_thinking_click(self, x: int, y: int) -> None:
        # 1. Dropdown chọn Agent trong thanh điều khiển trên cùng của Thinking Sub-mode
        if self.thinking_dropdown_open:
            drop_x, drop_y, drop_w, row_h, vis_rows = 382, 86, 214, 30, 5
            list_h = row_h * vis_rows
            agents = list_full_board_agents()
            max_sc = max(0, len(agents) - vis_rows)
            if drop_x <= x <= drop_x + drop_w and drop_y <= y <= drop_y + list_h:
                if x >= drop_x + drop_w - 14 and max_sc > 0:
                    ratio = max(0.0, min(1.0, (y - drop_y) / float(list_h)))
                    self.thinking_dropdown_scroll = round(ratio * max_sc)
                    return
                idx = self.thinking_dropdown_scroll + (y - drop_y) // row_h
                if 0 <= idx < len(agents):
                    self.analysis_agent_id = agents[idx]
                    self.thinking_dropdown_open = False
                    self._trigger_thinking_trace()
                    return
            self.thinking_dropdown_open = False
            return

        # 2. Thanh điều khiển trên cùng (y: 52..84)
        if 52 <= y <= 84:
            # Chuyển về chế độ Phân tích ván đấu
            if 14 <= x <= 186:
                self.analysis_submode = "review"
                self.thinking_playing = False
                return
            # Mở dropdown chọn Agent để so sánh cách tư duy giữa các cấp L1..L8
            if 382 <= x <= 596:
                self.thinking_dropdown_open = True
                agents = list_full_board_agents()
                c_idx = agents.index(self.analysis_agent_id) if self.analysis_agent_id in agents else 0
                self.thinking_dropdown_scroll = max(0, min(max(0, len(agents) - 5), c_idx - 1))
                return
            # Các nút phát lại: |< | < | Play/Pause | > | >|
            if 608 <= x <= 828 and self.thinking_trace is not None and self.thinking_trace.steps:
                total = len(self.thinking_trace.steps)
                b_idx = (x - 608) // 44
                if b_idx == 0:
                    self.thinking_playing = False
                    self.thinking_step_idx = 0
                    self.thinking_pv_preview_plies = 0
                elif b_idx == 1:
                    self.thinking_playing = False
                    self.thinking_step_idx = max(0, self.thinking_step_idx - 1)
                    self.thinking_pv_preview_plies = 0
                elif b_idx == 2:
                    if self.thinking_step_idx >= total - 1:
                        self.thinking_step_idx = 0
                    self.thinking_playing = not self.thinking_playing
                    self.thinking_last_tick = time.perf_counter()
                elif b_idx == 3:
                    self.thinking_playing = False
                    self.thinking_step_idx = min(total - 1, self.thinking_step_idx + 1)
                    self.thinking_pv_preview_plies = 0
                elif b_idx == 4:
                    self.thinking_playing = False
                    self.thinking_step_idx = total - 1
                    self.thinking_pv_preview_plies = 0
                return
            # Tốc độ phát: 0.5x | 1x | 2x | 4x
            if 840 <= x <= 1000:
                speeds = [0.5, 1.0, 2.0, 4.0]
                s_idx = (x - 840) // 40
                if 0 <= s_idx < len(speeds):
                    self.thinking_speed = speeds[s_idx]
                return
            # Nút Chạy lại mô phỏng
            if 1012 <= x <= 1134:
                self._trigger_thinking_trace(force=True)
                return
            # Nút Đảo bàn cờ
            if 1142 <= x <= 1266:
                self.flipped = not self.flipped
                return

        # 3. Thanh Timeline Scrubber (y: 96..126, x: 14..1266) -> click để nhảy tới bước bất kỳ
        if 96 <= y <= 126 and 14 <= x <= 1266 and self.thinking_trace is not None and self.thinking_trace.steps:
            total = len(self.thinking_trace.steps)
            if total > 1:
                ratio = max(0.0, min(1.0, (x - 344) / 904.0))
                if x >= 336:
                    self.thinking_playing = False
                    self.thinking_step_idx = round(ratio * (total - 1))
                    self.thinking_pv_preview_plies = 0
            return

        # 4. Click trên các nút PV Pills (xem trước thế cờ tưởng tượng của Alpha-Beta / MCTS)
        if self.thinking_trace is not None and self.thinking_trace.steps:
            step = self.thinking_trace.steps[min(self.thinking_step_idx, len(self.thinking_trace.steps) - 1)]
            pv_sans = step.payload.get("pv_sans") or []
            if pv_sans and 18 <= x <= 448 and 710 <= y <= 738:
                if 18 <= x <= 86:
                    self.thinking_pv_preview_plies = 0
                else:
                    p_idx = (x - 92) // 74 + 1
                    if 1 <= p_idx <= min(4, len(pv_sans)):
                        self.thinking_pv_preview_plies = p_idx
                return

    @staticmethod
    def _wrap_text_lines(text: str, font: Any, max_width: int, max_lines: int = 5) -> list[str]:
        words = text.split()
        lines: list[str] = []
        current = ""
        for word in words:
            trial = f"{current} {word}".strip()
            if font.size(trial)[0] <= max_width:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = word
                if len(lines) >= max_lines - 1:
                    break
        if current and len(lines) < max_lines:
            lines.append(current)
        return lines

    def _get_font(self, pygame: Any, name: str, size: int, bold: bool = False) -> Any:
        key = (name, int(size), bool(bold))
        cached = self._font_cache.get(key)
        if cached is None:
            cached = pygame.font.SysFont(name, int(size), bold=bool(bold))
            self._font_cache[key] = cached
        return cached

    @staticmethod
    def _fmt_q(val: float) -> str:
        v = 0.0 if abs(float(val)) < 0.005 else float(val)
        return f"{v:+.2f}"

    @staticmethod
    def _ease_out_cubic(t: float) -> float:
        c = max(0.0, min(1.0, float(t)))
        return 1.0 - (1.0 - c) ** 3

    @staticmethod
    def _bezier_point(
        p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], t: float
    ) -> tuple[float, float]:
        u = 1.0 - t
        return (
            u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
            u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
        )

    def _draw_bezier_curve(
        self,
        screen: Any,
        pygame: Any,
        p0: tuple[float, float],
        p1: tuple[float, float],
        p2: tuple[float, float],
        color: tuple[int, int, int],
        width: int = 1,
        steps: int = 14,
    ) -> None:
        pts = [self._bezier_point(p0, p1, p2, i / float(steps)) for i in range(steps + 1)]
        if width <= 1:
            pygame.draw.aalines(screen, color, False, pts)
        else:
            pygame.draw.lines(screen, color, False, pts, width)

    @staticmethod
    def _draw_glow_dot(
        screen: Any,
        pygame: Any,
        pos: tuple[float, float],
        color: tuple[int, int, int],
        radius: int = 5,
    ) -> None:
        ix, iy = int(pos[0]), int(pos[1])
        outer = (
            min(255, int(color[0] * 0.55 + 40)),
            min(255, int(color[1] * 0.55 + 40)),
            min(255, int(color[2] * 0.55 + 40)),
        )
        pygame.draw.circle(screen, outer, (ix, iy), radius + 3, 2)
        pygame.draw.circle(screen, color, (ix, iy), radius)
        pygame.draw.circle(screen, (245, 250, 255), (ix, iy), max(2, radius - 2))

    def _lerp_bar(self, key: str, target: float, alpha: float, initial: float = 0.0) -> float:
        if len(self._thinking_lerp_bars) > 256:
            self._thinking_lerp_bars.clear()
        cur = self._thinking_lerp_bars.get(key, initial)
        nxt = cur + (target - cur) * alpha
        if abs(target - nxt) < 1e-4:
            nxt = target
        self._thinking_lerp_bars[key] = nxt
        return nxt

    def _draw_thinking_arrow_on_overlay(
        self,
        overlay: Any,
        screen: Any,
        pygame: Any,
        board_x: int,
        board_y: int,
        board_size: int,
        from_sq: int,
        to_sq: int,
        color: tuple[int, int, int, int],
        width: int = 9,
        label: str = "",
        grow_t: float = 1.0,
        pulse_phase: Optional[float] = None,
    ) -> None:
        import math

        tile = board_size // 8
        fx, fy = self._screen_square(from_sq)
        tx, ty = self._screen_square(to_sq)
        sx0 = fx * tile + tile // 2
        sy0 = fy * tile + tile // 2
        ex_full = tx * tile + tile // 2
        ey_full = ty * tile + tile // 2

        g = max(0.08, min(1.0, float(grow_t)))
        end_x = sx0 + (ex_full - sx0) * g
        end_y = sy0 + (ey_full - sy0) * g
        dx, dy = end_x - sx0, end_y - sy0
        dist = math.hypot(dx, dy)
        if dist < 4.0:
            return
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        head_len = min(18.0, dist * 0.45)
        head_half_w = 11.5 * min(1.0, 0.6 + 0.4 * g)
        half_shaft = width / 2.0
        shaft_end_x = end_x - ux * head_len
        shaft_end_y = end_y - uy * head_len

        shaft_pts = [
            (sx0 + px * half_shaft, sy0 + py * half_shaft),
            (shaft_end_x + px * half_shaft, shaft_end_y + py * half_shaft),
            (shaft_end_x - px * half_shaft, shaft_end_y - py * half_shaft),
            (sx0 - px * half_shaft, sy0 - py * half_shaft),
        ]
        head_pts = [
            (end_x, end_y),
            (shaft_end_x + px * head_half_w, shaft_end_y + py * head_half_w),
            (shaft_end_x - px * head_half_w, shaft_end_y - py * head_half_w),
        ]
        pygame.draw.polygon(overlay, color, shaft_pts)
        pygame.draw.polygon(overlay, color, head_pts)
        pygame.draw.circle(overlay, color, (int(sx0), int(sy0)), int(half_shaft))

        # Chỉ chế độ Nâng cao (Cinematic) mới vẽ vệt sáng chạy dọc thân mũi tên
        if pulse_phase is not None and g > 0.85:
            pt_x = sx0 + (shaft_end_x - sx0) * pulse_phase
            pt_y = sy0 + (shaft_end_y - sy0) * pulse_phase
            pygame.draw.circle(overlay, (255, 255, 255, 210), (int(pt_x), int(pt_y)), max(3, int(half_shaft)))

        if label and g > 0.65:
            badge_font = self._get_font(pygame, "consolas", 10, bold=True)
            lbl_s = badge_font.render(label, True, (255, 255, 255))
            mid_x = int(board_x + sx0 * 0.38 + end_x * 0.62)
            mid_y = int(board_y + sy0 * 0.38 + end_y * 0.62)
            pill = pygame.Rect(0, 0, lbl_s.get_width() + 8, 16)
            pill.center = (mid_x, mid_y)
            pygame.draw.rect(screen, (15, 23, 38), pill, border_radius=4)
            pygame.draw.rect(screen, color[:3], pill, 1, border_radius=4)
            screen.blit(lbl_s, lbl_s.get_rect(center=pill.center))

    def _draw_thinking_board(
        self,
        screen: Any,
        pygame: Any,
        board_x: int,
        board_y: int,
        board_size: int,
        fen: str,
        heatmap: dict[int, float],
        arrows: list[dict[str, Any]],
        slide_move: Optional[tuple[int, int, str, float]] = None,
        arrow_grow_t: float = 1.0,
        heatmap_fade: float = 1.0,
        is_cinematic: bool = False,
        elapsed: float = 1.0,
        step_dur: float = 1.15,
    ) -> None:
        import chess

        tile = board_size // 8
        frame = pygame.Rect(board_x - 3, board_y - 3, board_size + 6, board_size + 6)
        pygame.draw.rect(screen, self.CARD_DARK, frame, border_radius=5)
        pygame.draw.rect(screen, self.BORDER_STRONG, frame, 2, border_radius=5)

        board = chess.Board(fen)
        pieces_sprites = self._get_mini_pieces(pygame, max(20, tile - 6))

        # Dùng lại duy nhất 1 lớp overlay đúng cỡ bàn cờ (416×416) thay vì tạo Surface 1280×720 mỗi mũi tên
        if self._thinking_board_overlay is None or self._thinking_board_overlay.get_size() != (board_size, board_size):
            self._thinking_board_overlay = pygame.Surface((board_size, board_size), pygame.SRCALPHA)
        overlay = self._thinking_board_overlay
        overlay.fill((0, 0, 0, 0))

        # 1. Vẽ nền 64 ô + gom lớp Heatmap vào chung 1 overlay (fade-in 1 lần rồi giữ ổn định, không nhấp nháy vô hạn)
        hm_mul = max(0.0, min(1.0, float(heatmap_fade)))
        for sq in range(64):
            sx, sy = self._screen_square(sq)
            rect = pygame.Rect(board_x + sx * tile, board_y + sy * tile, tile, tile)
            color = self.LIGHT if (sx + sy) % 2 == 0 else self.DARK
            pygame.draw.rect(screen, color, rect)

            if sq in heatmap and hm_mul > 0.01:
                intensity = max(0.0, min(1.0, float(heatmap[sq])))
                if intensity > 0.65:
                    h_col = (249, 115, 22, int((90 + 115 * intensity) * hm_mul))
                elif intensity > 0.35:
                    h_col = (250, 204, 21, int((75 + 100 * intensity) * hm_mul))
                else:
                    h_col = (56, 189, 248, int((65 + 85 * intensity) * hm_mul))
                pygame.draw.rect(overlay, h_col, pygame.Rect(sx * tile, sy * tile, tile, tile))

        if heatmap:
            screen.blit(overlay, (board_x, board_y))
            overlay.fill((0, 0, 0, 0))

        # 2. Vẽ quân cờ (nếu đang trượt quân PV thì ẩn quân ở ô đích và vẽ bóng trượt mượt)
        hide_dest_sq = slide_move[1] if (slide_move is not None and slide_move[3] < 0.999) else -1
        for sq in range(64):
            if sq == hide_dest_sq:
                continue
            pc = board.piece_at(sq)
            if pc is not None:
                sx, sy = self._screen_square(sq)
                rect = pygame.Rect(board_x + sx * tile, board_y + sy * tile, tile, tile)
                sym = pc.symbol()
                sp = pieces_sprites.get(sym)
                if sp is not None:
                    screen.blit(sp, sp.get_rect(center=rect.center))
                else:
                    gf = self._get_font(pygame, "segoeuisymbol", max(22, tile - 10))
                    glyph = {
                        "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
                        "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟",
                    }[sym]
                    t_s = gf.render(glyph, True, (245, 248, 250) if sym.isupper() else (25, 32, 42))
                    screen.blit(t_s, t_s.get_rect(center=rect.center))

        if slide_move is not None and slide_move[3] < 0.999:
            s_from, s_to, s_sym, s_prog = slide_move
            fx, fy = self._screen_square(s_from)
            tx, ty = self._screen_square(s_to)
            cx = board_x + (fx + (tx - fx) * s_prog) * tile + tile // 2
            cy = board_y + (fy + (ty - fy) * s_prog) * tile + tile // 2
            sp = pieces_sprites.get(s_sym)
            if sp is not None:
                screen.blit(sp, sp.get_rect(center=(int(cx), int(cy))))

        # 3. Tọa độ bàn cờ a-h / 1-8
        c_font = self._get_font(pygame, "segoeui", 10, bold=True)
        files = "abcdefgh" if not self.flipped else "hgfedcba"
        ranks = "12345678" if self.flipped else "87654321"
        for i, f_ch in enumerate(files):
            col_c = self.DARK if (i + 7) % 2 == 0 else self.LIGHT
            lbl = c_font.render(f_ch, True, col_c)
            screen.blit(lbl, (board_x + i * tile + tile - 11, board_y + board_size - 13))
        for i, r_ch in enumerate(ranks):
            col_c = self.DARK if i % 2 == 0 else self.LIGHT
            lbl = c_font.render(r_ch, True, col_c)
            screen.blit(lbl, (board_x + 3, board_y + i * tile + 2))

        # 4. Vẽ tất cả mũi tên vào chung 1 overlay rồi blit 1 lần duy nhất
        if arrows:
            # Chế độ Nâng cao: tia sáng chạy ĐÚNG 1 LẦN dọc mũi tên chính ngay sau khi mũi tên mọc xong rồi tắt hẳn
            pulse_val: Optional[float] = None
            if is_cinematic:
                p_dur = max(0.18, float(step_dur) * 0.45)
                t_p = (elapsed - 0.18) / p_dur
                if 0.0 <= t_p <= 1.0:
                    pulse_val = t_p
            pending_labels: list[dict[str, Any]] = []
            for a_idx, arr in enumerate(arrows):
                self._draw_thinking_arrow_on_overlay(
                    overlay,
                    screen,
                    pygame,
                    board_x,
                    board_y,
                    board_size,
                    arr["from_sq"],
                    arr["to_sq"],
                    arr["color"],
                    width=int(arr.get("width", 9)),
                    label="",
                    grow_t=arrow_grow_t,
                    pulse_phase=pulse_val if (is_cinematic and a_idx == 0) else None,
                )
                if arr.get("label") and arrow_grow_t > 0.65:
                    pending_labels.append(arr)
            screen.blit(overlay, (board_x, board_y))
            badge_font = self._get_font(pygame, "consolas", 10, bold=True)
            for arr in pending_labels:
                fx, fy = self._screen_square(arr["from_sq"])
                tx, ty = self._screen_square(arr["to_sq"])
                sx0 = board_x + fx * tile + tile // 2
                sy0 = board_y + fy * tile + tile // 2
                ex0 = board_x + tx * tile + tile // 2
                ey0 = board_y + ty * tile + tile // 2
                ex_cur = sx0 + (ex0 - sx0) * arrow_grow_t
                ey_cur = sy0 + (ey0 - sy0) * arrow_grow_t
                lbl_s = badge_font.render(str(arr.get("label", "")), True, (255, 255, 255))
                mid_x = int(sx0 * 0.38 + ex_cur * 0.62)
                mid_y = int(sy0 * 0.38 + ey_cur * 0.62)
                pill = pygame.Rect(0, 0, lbl_s.get_width() + 8, 16)
                pill.center = (mid_x, mid_y)
                pygame.draw.rect(screen, (15, 23, 38), pill, border_radius=4)
                pygame.draw.rect(screen, arr["color"][:3], pill, 1, border_radius=4)
                screen.blit(lbl_s, lbl_s.get_rect(center=pill.center))

    def _draw_thinking_submode(self, screen: Any, pygame: Any) -> None:
        import chess
        import math

        self._draw_background_layer(screen, pygame, pygame.Rect(0, self.TAB_HEIGHT, 1280, 716))
        font = self._get_font(pygame, "segoeui", 14, bold=True)
        sec_font = self._get_font(pygame, "segoeui", 13, bold=True)
        small = self._get_font(pygame, "segoeui", 12)
        mono = self._get_font(pygame, "consolas", 12, bold=True)

        # --- 1. THANH ĐIỀU KHIỂN TRÊN CÙNG (y: 44..92) ---
        top_bar = pygame.Rect(0, self.TAB_HEIGHT, 1280, 48)
        pygame.draw.rect(screen, self.SIDEBAR, top_bar)
        pygame.draw.line(screen, self.BORDER, (0, 91), (1280, 91), 1)

        # Nút chuyển đổi Sub-mode: [<- Phân tích ván đấu] | [Mô phỏng tư duy AI]
        back_btn = pygame.Rect(14, 52, 172, 32)
        active_pill = pygame.Rect(192, 52, 176, 32)
        pygame.draw.rect(screen, self.SURFACE, back_btn, border_radius=7)
        pygame.draw.rect(screen, self.BORDER, back_btn, 1, border_radius=7)
        b_lbl = small.render("← Phân tích ván đấu [T]", True, self.TEXT)
        screen.blit(b_lbl, b_lbl.get_rect(center=back_btn.center))

        pygame.draw.rect(screen, self.SELECTED_BG, active_pill, border_radius=7)
        pygame.draw.rect(screen, self.GREEN, active_pill, 2, border_radius=7)
        self._blit_icon_text(
            screen, pygame, "eclipse", 14, self.GREEN,
            sec_font.render("Mô phỏng tư duy AI", True, self.GREEN),
            center_rect=active_pill, gap=6,
        )

        # Hộp chọn Agent ngay trong thanh điều khiển
        short_names = {
            "level1": "L1 · Random",
            "level2": "L2 · Heuristic 6-Tier",
            "level3": "L3 · Alpha-Beta + TT",
            "level4": "L4 · MCTS Pure UCT",
            "level5": "L5 · Supervised ResNet",
            "level7": "L7 · Guided MCTS PUCT",
            "level8": "L8 · AlphaZero Self-Play",
        }
        ag_box = pygame.Rect(382, 52, 214, 32)
        pygame.draw.rect(screen, self.SELECTED_BG if self.thinking_dropdown_open else self.SURFACE, ag_box, border_radius=7)
        pygame.draw.rect(screen, self.ACCENT if self.thinking_dropdown_open else self.BORDER_STRONG, ag_box, 1, border_radius=7)
        self._blit_icon_text(
            screen, pygame, "bot", 14, self.ACCENT,
            small.render(short_names.get(self.analysis_agent_id, self.analysis_agent_id), True, self.TEXT),
            pos=(392, 60), gap=6,
        )
        screen.blit(small.render("▲" if self.thinking_dropdown_open else "▼", True, self.ACCENT), (578, 60))

        # Cụm nút phát lại (Playback): |< | < | Play/Pause | > | >|
        for idx, lbl in enumerate(("|<", "<", "", ">", ">|")):
            pb = pygame.Rect(608 + idx * 44, 52, 40, 32)
            is_play = idx == 2
            pygame.draw.rect(
                screen,
                self.SELECTED_BG if (is_play and self.thinking_playing) else self.SURFACE,
                pb,
                border_radius=6,
            )
            pygame.draw.rect(
                screen,
                self.GREEN if (is_play and self.thinking_playing) else self.BORDER,
                pb,
                2 if (is_play and self.thinking_playing) else 1,
                border_radius=6,
            )
            if is_play:
                ic_col = self.GREEN if self.thinking_playing else self.TEXT
                ic_name = "square-pause" if self.thinking_playing else "play"
                ic_surf = self._get_icon(pygame, ic_name, 15, ic_col)
                if ic_surf is not None:
                    screen.blit(ic_surf, ic_surf.get_rect(center=pb.center))
                elif self.thinking_playing:
                    pygame.draw.rect(screen, ic_col, pygame.Rect(pb.centerx - 5, pb.centery - 6, 3, 12), border_radius=1)
                    pygame.draw.rect(screen, ic_col, pygame.Rect(pb.centerx + 2, pb.centery - 6, 3, 12), border_radius=1)
                else:
                    pts = [(pb.centerx - 4, pb.centery - 6), (pb.centerx - 4, pb.centery + 6), (pb.centerx + 6, pb.centery)]
                    pygame.draw.polygon(screen, ic_col, pts)
            else:
                t_s = mono.render(lbl, True, self.TEXT)
                screen.blit(t_s, t_s.get_rect(center=pb.center))

        # Tốc độ phát: 0.5x | 1x | 2x | 4x
        for idx, spd in enumerate((0.5, 1.0, 2.0, 4.0)):
            sb = pygame.Rect(840 + idx * 40, 52, 36, 32)
            sel = abs(self.thinking_speed - spd) < 0.01
            pygame.draw.rect(screen, self.SELECTED_BG if sel else self.SURFACE, sb, border_radius=6)
            pygame.draw.rect(screen, self.ACCENT if sel else self.BORDER, sb, 1, border_radius=6)
            s_lbl = f"{spd:g}x"
            t_s = mono.render(s_lbl, True, self.ACCENT if sel else self.MUTED)
            screen.blit(t_s, t_s.get_rect(center=sb.center))

        # Nút Chạy lại & Đảo bàn
        rerun_btn = pygame.Rect(1012, 52, 122, 32)
        flip_btn = pygame.Rect(1142, 52, 124, 32)
        pygame.draw.rect(screen, self.ACCENT, rerun_btn, border_radius=6)
        r_s = small.render("Chạy lại mô phỏng", True, self.ACCENT_TEXT)
        screen.blit(r_s, r_s.get_rect(center=rerun_btn.center))

        pygame.draw.rect(screen, self.SURFACE, flip_btn, border_radius=6)
        pygame.draw.rect(screen, self.BORDER, flip_btn, 1, border_radius=6)
        f_s = small.render("Đảo bàn cờ [F]", True, self.TEXT)
        screen.blit(f_s, f_s.get_rect(center=flip_btn.center))

        # --- 2. THANH TIMELINE SCRUBBER (y: 96..126) ---
        tl_box = pygame.Rect(14, 96, 1252, 30)
        pygame.draw.rect(screen, self.PANEL, tl_box, border_radius=7)
        pygame.draw.rect(screen, self.BORDER, tl_box, 1, border_radius=7)

        trace = self.thinking_trace
        if trace is None or not trace.steps:
            busy = self.thinking_future is not None and not self.thinking_future.done()
            msg = self.thinking_status if busy else "Chưa có dữ liệu mô phỏng. Bấm 'Chạy lại mô phỏng'."
            screen.blit(sec_font.render(msg, True, self.ACCENT if busy else self.MUTED), (28, 102))
            self._draw_thinking_board(
                screen, pygame, 26, 140, 416, str(self.analysis_env.render("fen")), {}, []
            )
            wait_panel = pygame.Rect(468, 136, 798, 610)
            pygame.draw.rect(screen, self.PANEL, wait_panel, border_radius=10)
            pygame.draw.rect(screen, self.BORDER, wait_panel, 1, border_radius=10)
            w_t = font.render(msg, True, self.ACCENT if busy else self.MUTED)
            screen.blit(w_t, w_t.get_rect(center=wait_panel.center))
        else:
            total_steps = len(trace.steps)
            self.thinking_step_idx = max(0, min(total_steps - 1, self.thinking_step_idx))
            step = trace.steps[self.thinking_step_idx]

            # Tính bộ đếm thời gian & hệ số nội suy chuyển động (Standard vs Cinematic)
            now = time.perf_counter()
            dt = max(0.001, min(0.05, now - self._thinking_last_frame_t))
            self._thinking_last_frame_t = now
            step_key = (id(trace), self.thinking_step_idx)
            if step_key != self._thinking_anim_last_step_key:
                prev_trace_id = self._thinking_anim_last_step_key[0] if self._thinking_anim_last_step_key else None
                self._thinking_anim_last_step_key = step_key
                self._thinking_step_enter_t = now
                if prev_trace_id != id(trace):
                    self._thinking_lerp_bars.clear()
                    self._thinking_lerp_timeline = 0.0
                    self._thinking_lerp_gauge = 50.0
            if self.thinking_pv_preview_plies != self._thinking_last_pv_plies:
                self._thinking_last_pv_plies = self.thinking_pv_preview_plies
                self._thinking_pv_enter_t = now

            elapsed = max(0.0, now - self._thinking_step_enter_t)
            pv_elapsed = max(0.0, now - self._thinking_pv_enter_t)
            lerp_alpha = 1.0 - math.exp(-13.0 * dt)
            is_cinematic = self.thinking_anim_mode == "cinematic"
            step_interval = max(0.25, 1.35 / float(max(0.25, self.thinking_speed)))
            step_dur = max(0.24, min(1.18, step_interval * 0.88))
            flow_t = min(1.0, elapsed / step_dur)
            flow_active = elapsed < step_dur
            arrow_grow_t = self._ease_out_cubic(elapsed / min(0.24, step_dur * 0.35))
            heatmap_fade = self._ease_out_cubic(elapsed / min(0.32, step_dur * 0.40)) if is_cinematic else 1.0
            anim_ctx = {
                "now": now,
                "dt": dt,
                "elapsed": elapsed,
                "step_dur": step_dur,
                "flow_t": flow_t,
                "flow_active": flow_active,
                "lerp_alpha": lerp_alpha,
                "is_cinematic": is_cinematic,
                "step_idx": self.thinking_step_idx,
            }

            # Nhãn pha (Phase Badge) + bộ đếm bước
            phase_colors = {
                "INIT": self.ACCENT,
                "TIER_SCAN": (56, 189, 248),
                "CONFLICT": (249, 115, 22),
                "ID_DEPTH": (167, 139, 250),
                "NODE_EVAL": (56, 189, 248),
                "BETA_CUTOFF": (239, 68, 68),
                "PV_UPDATE": (74, 222, 128),
                "TENSOR": (167, 139, 250),
                "POLICY_HEAD": (56, 189, 248),
                "VALUE_HEAD": (74, 222, 128),
                "SELECTION": (56, 189, 248),
                "EXPANSION": (167, 139, 250),
                "NN_EVAL": (56, 189, 248),
                "BACKPROP": (245, 158, 11),
                "RANDOM_DRAW": (148, 163, 184),
                "DECISION": (74, 222, 128),
            }
            p_col = phase_colors.get(step.phase, self.ACCENT)
            badge_r = pygame.Rect(22, 101, 116, 20)
            pygame.draw.rect(screen, self.CLOCK_BG, badge_r, border_radius=5)
            pygame.draw.rect(screen, p_col, badge_r, 2 if (is_cinematic and flow_active and flow_t < 0.35) else 1, border_radius=5)
            b_t = self._get_font(pygame, "consolas", 11, bold=True).render(step.phase, True, p_col)
            screen.blit(b_t, b_t.get_rect(center=badge_r.center))

            step_cnt = mono.render(f"Bước {self.thinking_step_idx + 1}/{total_steps}", True, self.TEXT)
            screen.blit(step_cnt, (148, 104))
            screen.blit(small.render("Click thanh để tua:", True, self.MUTED), (236, 103))

            # Thanh trượt tiến trình các bước tư duy (nội suy mượt trong cả 2 chế độ)
            track_x, track_w, track_y = 344, 904, 111
            pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(track_x, track_y - 3, track_w, 6), border_radius=3)
            target_ratio = self.thinking_step_idx / float(max(1, total_steps - 1))
            self._thinking_lerp_timeline += (target_ratio - self._thinking_lerp_timeline) * lerp_alpha
            if abs(target_ratio - self._thinking_lerp_timeline) < 0.002:
                self._thinking_lerp_timeline = target_ratio
            fill_w = int(track_w * self._thinking_lerp_timeline)
            if fill_w > 0:
                pygame.draw.rect(screen, p_col, pygame.Rect(track_x, track_y - 3, fill_w, 6), border_radius=3)
            for i in range(total_steps):
                dx = track_x + int(track_w * (i / float(max(1, total_steps - 1))))
                dot_c = p_col if i <= self.thinking_step_idx else self.BORDER_STRONG
                pygame.draw.circle(screen, dot_c, (dx, track_y), 3)
            cur_dx = track_x + fill_w
            if is_cinematic and flow_active:
                pygame.draw.circle(screen, p_col, (cur_dx, track_y), 8, 1)
            pygame.draw.circle(screen, p_col, (cur_dx, track_y), 5)

            # --- 3. CỘT TRÁI: BÀN CỜ TƯ DUY (416×416) & KHUNG GIẢI THÍCH ---
            left_card = pygame.Rect(14, 134, 440, 612)
            pygame.draw.rect(screen, self.SIDEBAR, left_card, border_radius=10)
            pygame.draw.rect(screen, self.BORDER, left_card, 1, border_radius=10)

            # Tính thế cờ hiển thị + thông tin trượt quân cờ mượt khi bấm xem trước PV
            display_fen = step.preview_fen
            display_arrows = step.arrows
            display_heat = step.heatmap
            slide_move: Optional[tuple[int, int, str, float]] = None
            pv_sans = step.payload.get("pv_sans") or []
            if self.thinking_pv_preview_plies > 0 and pv_sans:
                try:
                    b_pv = chess.Board(step.preview_fen)
                    last_pv_mv = None
                    last_sym = ""
                    for san_s in pv_sans[: self.thinking_pv_preview_plies]:
                        mv_p = b_pv.parse_san(san_s)
                        pc_before = b_pv.piece_at(mv_p.from_square)
                        last_sym = pc_before.symbol() if pc_before is not None else ""
                        b_pv.push(mv_p)
                        last_pv_mv = mv_p
                    display_fen = b_pv.fen()
                    display_heat = {}
                    if last_pv_mv is not None:
                        pv_prog = self._ease_out_cubic(pv_elapsed / 0.22)
                        if last_sym and pv_prog < 0.999:
                            slide_move = (last_pv_mv.from_square, last_pv_mv.to_square, last_sym, pv_prog)
                        display_arrows = [
                            {
                                "from_sq": last_pv_mv.from_square,
                                "to_sq": last_pv_mv.to_square,
                                "color": (56, 189, 248, 220),
                                "width": 10,
                                "label": f"PV#{self.thinking_pv_preview_plies}",
                            }
                        ]
                    else:
                        display_arrows = []
                except Exception:
                    pass

            self._draw_thinking_board(
                screen,
                pygame,
                26,
                144,
                416,
                display_fen,
                display_heat,
                display_arrows,
                slide_move=slide_move,
                arrow_grow_t=arrow_grow_t if self.thinking_pv_preview_plies == 0 else self._ease_out_cubic(pv_elapsed / 0.22),
                heatmap_fade=heatmap_fade,
                is_cinematic=is_cinematic,
                elapsed=elapsed,
                step_dur=step_dur,
            )

            # Thẻ giải thích bằng ngôn ngữ tự nhiên phía dưới bàn cờ
            exp_rect = pygame.Rect(24, 570, 420, 132)
            pygame.draw.rect(screen, self.CARD_DARK, exp_rect, border_radius=8)
            exp_border_w = 2 if (is_cinematic and flow_active and flow_t < 0.35) else 1
            pygame.draw.rect(screen, p_col, exp_rect, exp_border_w, border_radius=8)
            screen.blit(sec_font.render(step.title[:54], True, p_col), (34, 578))

            wrapped = self._wrap_text_lines(step.explanation, small, 400, max_lines=4)
            ey = 600
            for ln in wrapped:
                screen.blit(small.render(ln, True, self.TEXT), (34, ey))
                ey += 19

            # Dòng kết luận Best Move + Eval (gọn gàng, không bao giờ bị cắt xén)
            foot_font = self._get_font(pygame, "consolas", 11, bold=True)
            if trace.family == "random":
                foot_str = f"Chốt: {trace.best_move_san} ({trace.best_move_uci})  |  Eval: {trace.eval_display}"
            else:
                foot_str = f"Chốt: {trace.best_move_san} ({trace.best_move_uci})  |  Eval (Trắng): {trace.eval_display}"
            screen.blit(foot_font.render(foot_str[:62], True, self.GREEN), (34, 682))

            # Thanh chọn xem trước thế cờ tưởng tượng theo PV (nếu có PV)
            if pv_sans:
                root_pill = pygame.Rect(24, 710, 62, 26)
                is_r = self.thinking_pv_preview_plies == 0
                pygame.draw.rect(screen, self.SELECTED_BG if is_r else self.SURFACE, root_pill, border_radius=5)
                pygame.draw.rect(screen, self.ACCENT if is_r else self.BORDER, root_pill, 1, border_radius=5)
                rt = small.render("Bàn gốc", True, self.ACCENT if is_r else self.MUTED)
                screen.blit(rt, rt.get_rect(center=root_pill.center))
                for p_i, san_s in enumerate(pv_sans[:4], start=1):
                    pr = pygame.Rect(92 + (p_i - 1) * 74, 710, 68, 26)
                    sel_p = self.thinking_pv_preview_plies == p_i
                    pygame.draw.rect(screen, self.SELECTED_BG if sel_p else self.SURFACE, pr, border_radius=5)
                    pygame.draw.rect(screen, self.GREEN if sel_p else self.BORDER, pr, 1, border_radius=5)
                    pt = mono.render(f"{p_i}.{san_s}"[:8], True, self.GREEN if sel_p else self.TEXT)
                    screen.blit(pt, pt.get_rect(center=pr.center))
            else:
                hint = small.render("Phím: [Space] Phát/Dừng · [←/→] Từng bước · [T] Về phân tích", True, self.MUTED)
                screen.blit(hint, (26, 715))

            # --- 4. CỘT PHẢI: KHUNG GIẢI PHẪU THUẬT TOÁN CHUYÊN BIỆT THEO HỌ AGENT ---
            right_panel = pygame.Rect(468, 134, 798, 612)
            pygame.draw.rect(screen, self.SIDEBAR, right_panel, border_radius=10)
            pygame.draw.rect(screen, self.BORDER, right_panel, 1, border_radius=10)

            if trace.family == "random":
                self._draw_thinking_random(screen, pygame, right_panel, step, font, sec_font, small, mono, anim_ctx)
            elif trace.family == "heuristic":
                self._draw_thinking_heuristic(screen, pygame, right_panel, step, font, sec_font, small, mono, anim_ctx)
            elif trace.family == "alphabeta":
                self._draw_thinking_alphabeta(screen, pygame, right_panel, step, font, sec_font, small, mono, anim_ctx)
            elif trace.family == "neural":
                self._draw_thinking_neural(screen, pygame, right_panel, step, font, sec_font, small, mono, anim_ctx)
            elif trace.family == "mcts":
                self._draw_thinking_mcts(screen, pygame, right_panel, step, font, sec_font, small, mono, anim_ctx)

        # Vẽ Dropdown chọn Agent trên cùng nếu đang mở
        if self.thinking_dropdown_open:
            agents = list_full_board_agents()
            vis_rows, row_h = 5, 30
            d_rect = pygame.Rect(382, 86, 214, vis_rows * row_h)
            pygame.draw.rect(screen, self.CARD_DARK, d_rect, border_radius=7)
            pygame.draw.rect(screen, self.ACCENT, d_rect, 2, border_radius=7)
            for r_i, aid in enumerate(agents[self.thinking_dropdown_scroll : self.thinking_dropdown_scroll + vis_rows]):
                ir = pygame.Rect(386, 88 + r_i * row_h, 192, row_h - 4)
                sel = aid == self.analysis_agent_id
                if sel:
                    pygame.draw.rect(screen, self.SELECTED_BG, ir, border_radius=5)
                screen.blit(
                    small.render(short_names.get(aid, aid), True, self.ACCENT if sel else self.TEXT),
                    (ir.x + 8, ir.y + 5),
                )
            max_sc = max(1, len(agents) - vis_rows)
            sb = pygame.Rect(584, 90, 6, vis_rows * row_h - 8)
            pygame.draw.rect(screen, self.CLOCK_BG, sb, border_radius=3)
            th_h = max(20, int(sb.height * (vis_rows / float(max(1, len(agents))))))
            th_y = sb.y + int((sb.height - th_h) * (self.thinking_dropdown_scroll / float(max_sc)))
            pygame.draw.rect(screen, self.ACCENT, pygame.Rect(sb.x, th_y, 6, th_h), border_radius=3)

    def _draw_thinking_random(
        self,
        screen: Any,
        pygame: Any,
        panel: Any,
        step: Any,
        font: Any,
        sec_font: Any,
        small: Any,
        mono: Any,
        anim_ctx: dict[str, Any],
    ) -> None:
        import math

        x0, y0 = panel.x + 18, panel.y + 16
        screen.blit(font.render("LEVEL 1 · RANDOM BASELINE (PHÂN PHỐI ĐỒNG ĐỀU 1/N)", True, self.ACCENT), (x0, y0))
        payload = step.payload
        legal_cnt = int(payload.get("legal_count", 0))
        u_prob = float(payload.get("uniform_prob", 0.0))
        pool = payload.get("pool", [])[:12]
        elapsed = float(anim_ctx["elapsed"])
        lerp_alpha = float(anim_ctx["lerp_alpha"])
        is_cinematic = bool(anim_ctx["is_cinematic"])

        info_box = pygame.Rect(x0, y0 + 30, panel.width - 36, 56)
        pygame.draw.rect(screen, self.CARD_DARK, info_box, border_radius=8)
        pygame.draw.rect(screen, self.BORDER, info_box, 1, border_radius=8)
        screen.blit(
            sec_font.render(
                f"Tổng số nước hợp lệ: {legal_cnt}   ·   Xác suất mỗi nước: P = 1/{max(1, legal_cnt)} = {u_prob * 100:.2f}%",
                True,
                self.TEXT,
            ),
            (info_box.x + 14, info_box.y + 10),
        )
        screen.blit(
            small.render(
                "Không sử dụng hàm lượng giá, không xây cây tìm kiếm, không học mạng nơ-ron.",
                True,
                self.MUTED,
            ),
            (info_box.x + 14, info_box.y + 32),
        )

        # Chế độ Nâng cao: hiệu ứng con trỏ quay xổ số (Roulette Sweep) chạy 1 lần chậm dần rồi dừng hẳn ở ô được chọn
        step_dur = float(anim_ctx.get("step_dur", 1.15))
        flow_active = bool(anim_ctx.get("flow_active", False))
        sweep_dur = min(0.72, step_dur * 0.68)
        roulette_idx = -1
        roulette_settled = True
        if is_cinematic and step.phase == "RANDOM_DRAW" and pool:
            sel_idx = next((i for i, it in enumerate(pool) if it.get("selected")), 0)
            if elapsed < sweep_dur:
                roulette_settled = False
                total_hops = len(pool) * 2 + sel_idx
                cur_hop = int(self._ease_out_cubic(elapsed / max(0.05, sweep_dur)) * total_hops)
                roulette_idx = cur_hop % len(pool)

        # Biểu đồ thanh phân phối đều của tập nước đi hợp lệ
        target_ratio = min(1.0, u_prob * 4.0)
        y = y0 + 106
        for idx, item in enumerate(pool):
            is_sel = bool(item.get("selected", False)) and roulette_settled
            is_sweep = (idx == roulette_idx) and (not roulette_settled)
            row_r = pygame.Rect(x0, y, panel.width - 36, 32)
            bg_c = self.SELECTED_BG if (is_sel or is_sweep) else self.SURFACE
            bd_c = self.GREEN if is_sel else (self.ORANGE if is_sweep else self.BORDER)
            bd_w = 2 if (is_sel or is_sweep) else 1
            pygame.draw.rect(screen, bg_c, row_r, border_radius=6)
            pygame.draw.rect(screen, bd_c, row_r, bd_w, border_radius=6)

            screen.blit(
                mono.render(f"{item['san']:<8} ({item['uci']})", True, self.GREEN if is_sel else (self.ORANGE if is_sweep else self.TEXT)),
                (row_r.x + 12, row_r.y + 8),
            )
            bar_bg = pygame.Rect(row_r.x + 175, row_r.y + 10, 450, 12)
            pygame.draw.rect(screen, self.CLOCK_BG, bar_bg, border_radius=5)
            sm_ratio = self._lerp_bar(f"rand_{idx}", target_ratio, lerp_alpha)
            bar_w = max(8, int(450 * sm_ratio))
            bar_col = self.GREEN if is_sel else (self.ORANGE if is_sweep else self.ACCENT)
            pygame.draw.rect(screen, bar_col, pygame.Rect(bar_bg.x, bar_bg.y, bar_w, 12), border_radius=5)
            if is_cinematic and is_sel and flow_active:
                self._draw_glow_dot(screen, pygame, (bar_bg.x + bar_w, bar_bg.centery), self.GREEN, radius=4)

            tag = "ĐƯỢC CHỌN" if is_sel else ("QUÉT..." if is_sweep else f"{u_prob * 100:.1f}%")
            t_s = mono.render(tag, True, self.GREEN if is_sel else (self.ORANGE if is_sweep else self.MUTED))
            screen.blit(t_s, (row_r.right - t_s.get_width() - 12, row_r.y + 8))
            y += 38

    def _draw_thinking_heuristic(
        self,
        screen: Any,
        pygame: Any,
        panel: Any,
        step: Any,
        font: Any,
        sec_font: Any,
        small: Any,
        mono: Any,
        anim_ctx: dict[str, Any],
    ) -> None:
        import math

        x0, y0 = panel.x + 18, panel.y + 16
        screen.blit(font.render("LEVEL 2 · PHỄU 6 TẦNG LUẬT HEURISTIC & GIẢI QUYẾT XUNG ĐỘT", True, self.ACCENT), (x0, y0))
        payload = step.payload
        tier_counts = payload.get("tier_counts", {})
        candidates = payload.get("candidates", [])
        conflicts = payload.get("conflicts", [])
        active_san = payload.get("active_san")
        active_tier = payload.get("active_tier")
        elapsed = float(anim_ctx["elapsed"])
        is_cinematic = bool(anim_ctx["is_cinematic"])

        # 1. Phễu 6 tầng ưu tiên (T1 -> T6)
        tier_meta = [
            (1, "T1 · Mate-1", (74, 222, 128)),
            (2, "T2 · SEE/Promo", (56, 189, 248)),
            (3, "T3 · Positional", (163, 230, 53)),
            (4, "T4 · Avoid Rep", (250, 204, 21)),
            (5, "T5 · Avoid Stale", (249, 115, 22)),
            (6, "T6 · Avoid Mate", (239, 68, 68)),
        ]
        # Chế độ Nâng cao: quét 1 lượt tuần tự T1 -> T6 ở pha INIT rồi dừng hẳn (không lặp vô hạn)
        flow_t = float(anim_ctx.get("flow_t", 1.0))
        flow_active = bool(anim_ctx.get("flow_active", False))
        scan_tier_idx = min(5, int((flow_t / 0.88) * 6)) if (is_cinematic and step.phase == "INIT" and flow_active and flow_t < 0.88) else -1
        card_w = 122
        for idx, (t_num, t_lbl, t_col) in enumerate(tier_meta):
            bx = x0 + idx * (card_w + 6)
            by = y0 + 28
            cnt = int(tier_counts.get(t_num, 0))
            is_act = active_tier == t_num or (idx == scan_tier_idx)
            cr = pygame.Rect(bx, by, card_w, 56)
            pygame.draw.rect(screen, self.SELECTED_BG if is_act else self.CARD_DARK, cr, border_radius=7)
            pygame.draw.rect(screen, t_col if (is_act or cnt > 0) else self.BORDER, cr, 2 if is_act else 1, border_radius=7)
            screen.blit(small.render(t_lbl, True, t_col if (cnt > 0 or is_act) else self.MUTED), (bx + 8, by + 6))
            c_txt = font.render(f"{cnt} nước", True, self.TEXT if cnt > 0 else self.MUTED)
            screen.blit(c_txt, (bx + 8, by + 28))
            if is_cinematic and is_act and flow_active and flow_t < 0.72:
                self._draw_glow_dot(screen, pygame, (cr.right - 12, cr.y + 12), t_col, radius=3)

        # 2. Bảng giải trình điểm thành phần của Top ứng viên
        screen.blit(sec_font.render("BẢNG PHÂN RÃ ĐIỂM THÀNH PHẦN (TOP 8 ỨNG VIÊN)", True, self.MUTED), (x0, y0 + 96))
        hdr = pygame.Rect(x0, y0 + 118, panel.width - 36, 26)
        pygame.draw.rect(screen, self.PANEL_2, hdr, border_radius=6)
        cols = [
            ("Nước", x0 + 10),
            ("Tier", x0 + 78),
            ("Luật kích hoạt", x0 + 128),
            ("Static", x0 + 312),
            ("Center", x0 + 402),
            ("Rủi ro SEE", x0 + 492),
            ("Tổng điểm", x0 + 610),
            ("Xung đột", x0 + 706),
        ]
        for h_txt, cx in cols:
            screen.blit(small.render(h_txt, True, self.ACCENT), (cx, hdr.y + 4))

        ry = y0 + 148
        for idx, row in enumerate(candidates[:8]):
            is_act = row.get("san") == active_san
            rr = pygame.Rect(x0, ry, panel.width - 36, 30)
            pygame.draw.rect(
                screen,
                self.SELECTED_BG if is_act else (self.SURFACE if idx % 2 == 0 else self.ROW_ALT),
                rr,
                border_radius=5,
            )
            if is_act:
                pygame.draw.rect(screen, self.GREEN, rr, 2 if is_cinematic else 1, border_radius=5)
                if is_cinematic:
                    # Thanh đèn nhấn chạy dọc lề trái hàng đang xét
                    pygame.draw.rect(screen, self.GREEN, pygame.Rect(rr.x + 2, rr.y + 4, 4, rr.height - 8), border_radius=2)
            t_num = int(row.get("tier", 3))
            t_col = tier_meta[max(0, min(5, t_num - 1))][2]
            threat_val = float(row.get("threat", 0))
            threat_txt = f"-{threat_val:.0f}" if threat_val >= 0.5 else "0"
            vals = [
                (str(row.get("san", "")), self.GREEN if idx == 0 else self.TEXT),
                (f"T{t_num}", t_col),
                (str(row.get("rule", ""))[:20], self.TEXT),
                (f"{float(row.get('static_eval', 0)):+.0f}", self.TEXT),
                (f"{float(row.get('center_bonus', 0)):+.0f}", self.ACCENT),
                (threat_txt, (239, 68, 68) if threat_val >= 100 else self.MUTED),
                (f"{float(row.get('score', 0)):+.0f}", self.GREEN if idx == 0 else self.TEXT),
                ("CÓ" if row.get("is_conflict") else "-", (249, 115, 22) if row.get("is_conflict") else self.MUTED),
            ]
            for (v_txt, v_col), (_, cx) in zip(vals, cols):
                screen.blit(mono.render(v_txt, True, v_col), (cx, ry + 7))
            ry += 33

        # 3. Khung Xung đột luật đã phát hiện
        conf_box = pygame.Rect(x0, y0 + 424, panel.width - 36, 154)
        pygame.draw.rect(screen, self.CARD_DARK, conf_box, border_radius=8)
        conf_hi = bool(conflicts) and (step.phase == "CONFLICT" or (is_cinematic and flow_active and flow_t < 0.55))
        pygame.draw.rect(
            screen,
            (249, 115, 22) if conflicts else self.BORDER,
            conf_box,
            2 if conf_hi else 1,
            border_radius=8,
        )
        screen.blit(
            sec_font.render(f"PHÁT HIỆN XUNG ĐỘT LUẬT ({len(conflicts)} trường hợp)", True, (249, 115, 22) if conflicts else self.MUTED),
            (conf_box.x + 12, conf_box.y + 8),
        )
        if not conflicts:
            screen.blit(
                small.render("Không có xung đột luật nào trong thế cờ này — các tín hiệu chiến thuật đều đồng thuận.", True, self.MUTED),
                (conf_box.x + 12, conf_box.y + 42),
            )
        else:
            cy = conf_box.y + 34
            for c_item in conflicts[:4]:
                line = f"• {c_item['san']} (Tier {c_item['tier']}): {c_item['detail']}"
                screen.blit(mono.render(line[:86], True, self.TEXT), (conf_box.x + 12, cy))
                cy += 26

    def _draw_thinking_alphabeta(
        self,
        screen: Any,
        pygame: Any,
        panel: Any,
        step: Any,
        font: Any,
        sec_font: Any,
        small: Any,
        mono: Any,
        anim_ctx: dict[str, Any],
    ) -> None:
        import math

        x0, y0 = panel.x + 18, panel.y + 16
        payload = step.payload
        depth = int(payload.get("depth", 1))
        nodes = int(payload.get("nodes", 0))
        cutoffs = int(payload.get("cutoffs", 0))
        tt_hits = int(payload.get("tt_hits", 0))
        id_hist = payload.get("id_history", [])
        tree_nodes = payload.get("tree_nodes", [])
        pv_sans = payload.get("pv_sans", [])
        elapsed = float(anim_ctx["elapsed"])
        is_cinematic = bool(anim_ctx["is_cinematic"])

        c_mono11 = self._get_font(pygame, "consolas", 11)
        c_mono10 = self._get_font(pygame, "consolas", 10)
        c_mono10b = self._get_font(pygame, "consolas", 10, bold=True)
        c_mono9b = self._get_font(pygame, "consolas", 9, bold=True)

        screen.blit(font.render("LEVEL 3 · CÂY TÌM KIẾM ALPHA-BETA, CẮT TỈA BETA CUTOFF & ITERATIVE DEEPENING", True, self.ACCENT), (x0, y0))

        # 1. Dải KPI tìm kiếm
        kpis = [
            ("Độ sâu hiện tại", f"Depth d = {depth}", self.ACCENT),
            ("Nút đã duyệt", f"{nodes:,}", self.TEXT),
            ("Nhánh cắt tỉa (Beta)", f"{cutoffs:,}", (239, 68, 68)),
            ("Trúng bảng TT", f"{tt_hits:,}", (167, 139, 250)),
        ]
        kw = 184
        for idx, (k_lbl, k_val, k_col) in enumerate(kpis):
            kr = pygame.Rect(x0 + idx * (kw + 8), y0 + 28, kw, 48)
            pygame.draw.rect(screen, self.CARD_DARK, kr, border_radius=7)
            pygame.draw.rect(screen, self.BORDER, kr, 1, border_radius=7)
            screen.blit(small.render(k_lbl, True, self.MUTED), (kr.x + 10, kr.y + 5))
            screen.blit(font.render(k_val, True, k_col), (kr.x + 10, kr.y + 23))

        # 2. Sơ đồ cây tìm kiếm Alpha-Beta trực quan (Root -> Depth 1 -> Depth 2)
        tree_box = pygame.Rect(x0, y0 + 88, panel.width - 36, 360)
        pygame.draw.rect(screen, self.CARD_DARK, tree_box, border_radius=9)
        pygame.draw.rect(screen, self.BORDER, tree_box, 1, border_radius=9)

        # Chú thích màu sắc của cây tìm kiếm
        legend_items = [
            ("Nhánh PV tối ưu", (74, 222, 128)),
            ("Đã duyệt (Eval)", (86, 166, 255)),
            ("Bị cắt tỉa (Beta Cutoff)", (239, 68, 68)),
        ]
        lx = tree_box.x + 14
        for l_txt, l_col in legend_items:
            pygame.draw.circle(screen, l_col, (lx + 5, tree_box.y + 15), 5)
            screen.blit(small.render(l_txt, True, self.MUTED), (lx + 15, tree_box.y + 7))
            lx += 168
        persp_t = small.render("Điểm theo bên Trắng", True, self.MUTED)
        screen.blit(persp_t, (tree_box.right - persp_t.get_width() - 12, tree_box.y + 7))

        # Vẽ nút gốc (ROOT) rõ lượt đi Trắng (MAX) hay Đen (MIN trong hệ quy chiếu Trắng)
        turn_is_white = bool(payload.get("turn_is_white", True))
        root_rect = pygame.Rect(tree_box.centerx - 82, tree_box.y + 34, 164, 34)
        pygame.draw.rect(screen, self.SELECTED_BG, root_rect, border_radius=8)
        pygame.draw.rect(screen, self.ACCENT, root_rect, 2, border_radius=8)
        root_lbl_txt = "ROOT (Trắng · MAX)" if turn_is_white else "ROOT (Đen · MIN)"
        r_lbl = mono.render(root_lbl_txt, True, self.TEXT)
        screen.blit(r_lbl, r_lbl.get_rect(center=root_rect.center))

        if not tree_nodes:
            h_s = small.render("Đang sắp xếp nước đi gốc (Move Ordering) trước khi mở rộng nhánh...", True, self.MUTED)
            screen.blit(h_s, h_s.get_rect(center=(tree_box.centerx, tree_box.y + 200)))
        else:
            n_d1 = len(tree_nodes)
            slot_w = (tree_box.width - 28) // max(1, n_d1)
            flow_t = float(anim_ctx.get("flow_t", 1.0))
            flow_active = bool(anim_ctx.get("flow_active", False))
            is_decision = step.phase == "DECISION"
            # Các nhánh phụ (không phải PV) sẽ được duyệt tuần tự từ trái sang phải trong khoảng [0.44 .. 0.98]
            non_pv_indices = [i for i, nd in enumerate(tree_nodes) if nd.get("status") != "pv"]
            non_pv_rank = {i: r for r, i in enumerate(non_pv_indices)}
            n_non_pv = max(1, len(non_pv_indices))
            pending_packets: list[tuple[tuple[float, float], tuple[int, int, int], int]] = []

            for idx, node in enumerate(tree_nodes):
                cx = tree_box.x + 14 + idx * slot_w + slot_w // 2
                cy = tree_box.y + 132
                st = node.get("status", "eval")
                final_col = (74, 222, 128) if st == "pv" else ((239, 68, 68) if st == "pruned" else (86, 166, 255))
                n_rect = pygame.Rect(cx - 52, cy, 104, 46)
                children = node.get("children", [])[:4]
                sub_y = cy + 68
                child_rects = [pygame.Rect(cx - 50, sub_y + c_i * 32, 100, 26) for c_i in range(len(children))]

                p0 = (float(root_rect.centerx), float(root_rect.bottom))
                p2 = (float(n_rect.centerx), float(n_rect.top))
                p1 = (float(n_rect.centerx), float((root_rect.bottom + n_rect.top) * 0.5))

                # Trạng thái hiển thị theo đúng tiến trình duyệt thực tế (không đổi màu đỏ sớm trước khi hạt quét tới!)
                # node_vis_state: "pending" (chưa duyệt tới) | "scanning" (đang duyệt) | "done" (đã duyệt xong)
                node_vis_state = "done"
                visible_d2_count = len(children)
                active_d2_idx = -1
                active_d2_col: Optional[tuple[int, int, int]] = None
                show_slash = False
                slash_flash = False

                if is_cinematic:
                    if is_decision or (not flow_active):
                        # Đã hoàn tất bước (hoặc ở màn hình chốt DECISION): hiển thị đầy đủ trạng thái kết quả
                        node_vis_state = "done"
                        visible_d2_count = len(children)
                        show_slash = st == "pruned"
                        if is_decision and flow_active and st == "pv" and flow_t < 0.72:
                            # Một lượt xác nhận xanh duy nhất dọc biến chính PV ở bước DECISION rồi dừng hẳn
                            u = flow_t / 0.72
                            if u < 0.28:
                                pt = self._bezier_point(p0, p1, p2, u / 0.28)
                                pending_packets.append((pt, (74, 222, 128), 4))
                            elif u < 0.74 and child_rects:
                                seg = (u - 0.28) / 0.46
                                py_dot = float(n_rect.bottom) + (float(child_rects[0].centery) - float(n_rect.bottom)) * min(1.0, seg * 1.4)
                                active_d2_idx = 0
                                active_d2_col = (74, 222, 128)
                                pending_packets.append(((float(cx), py_dot), (74, 222, 128), 4))
                            else:
                                back_u = (u - 0.74) / 0.26
                                pt = self._bezier_point(p0, p1, p2, max(0.0, 1.0 - back_u))
                                pending_packets.append((pt, (74, 222, 128), 4))
                    else:
                        # Đang chạy luồng duyệt của bước tìm kiếm (ID_DEPTH / PV_UPDATE / BETA_CUTOFF):
                        # Chỉ hé lộ & đổi màu từng nhánh đúng lúc hạt sáng đi qua!
                        if st == "pv":
                            pv_end = 0.44
                            if flow_t < pv_end:
                                u = flow_t / pv_end
                                if u < 0.26:
                                    node_vis_state = "scanning"
                                    visible_d2_count = 0
                                    pt = self._bezier_point(p0, p1, p2, u / 0.26)
                                    pending_packets.append((pt, (74, 222, 128), 4))
                                elif u < 0.74 and child_rects:
                                    node_vis_state = "done"
                                    sub_u = (u - 0.26) / 0.48
                                    scan_cnt = len(child_rects)
                                    active_d2_idx = min(scan_cnt - 1, int(sub_u * scan_cnt))
                                    visible_d2_count = active_d2_idx + 1
                                    active_d2_col = (74, 222, 128)
                                    target_r = child_rects[active_d2_idx]
                                    start_y = float(n_rect.bottom) if active_d2_idx == 0 else float(child_rects[active_d2_idx - 1].centery)
                                    seg_u = (sub_u * scan_cnt) - active_d2_idx
                                    py_dot = start_y + (float(target_r.centery) - start_y) * min(1.0, seg_u * 1.35)
                                    pending_packets.append(((float(cx), py_dot), (74, 222, 128), 4))
                                else:
                                    node_vis_state = "done"
                                    visible_d2_count = len(children)
                                    back_u = (u - 0.74) / 0.26
                                    if back_u < 0.40 and child_rects:
                                        b_seg = back_u / 0.40
                                        from_y = float(child_rects[-1].centery)
                                        py_dot = from_y + (float(n_rect.top) - from_y) * b_seg
                                        pending_packets.append(((float(cx), py_dot), (74, 222, 128), 4))
                                    else:
                                        b_seg = (back_u - 0.40) / 0.60 if child_rects else back_u
                                        pt = self._bezier_point(p0, p1, p2, max(0.0, 1.0 - b_seg))
                                        pending_packets.append((pt, (74, 222, 128), 4))
                            else:
                                node_vis_state = "done"
                                visible_d2_count = len(children)
                        else:
                            # Nhánh phụ (eval hoặc pruned): giữ nguyên trạng thái CHỜ DUYỆT (xám trung tính)
                            # cho đến đúng lượt hạt sáng đi vào nhánh đó!
                            r_idx = non_pv_rank.get(idx, 0)
                            slice_w = 0.54 / float(n_non_pv)
                            t_start = 0.44 + r_idx * slice_w
                            t_end = t_start + slice_w
                            if flow_t < t_start:
                                node_vis_state = "pending"
                                visible_d2_count = 0
                            elif flow_t >= t_end:
                                node_vis_state = "done"
                                visible_d2_count = len(children)
                                show_slash = st == "pruned"
                            else:
                                loc = (flow_t - t_start) / max(1e-4, slice_w)
                                if st == "pruned":
                                    if loc < 0.30:
                                        # Chặng 1: Đang dò từ ROOT -> Tầng 1 (màu xanh dò, CHƯA đổi đỏ!)
                                        node_vis_state = "scanning"
                                        visible_d2_count = 0
                                        pt = self._bezier_point(p0, p1, p2, loc / 0.30)
                                        pending_packets.append((pt, (86, 166, 255), 3))
                                    elif loc < 0.64 and child_rects:
                                        # Chặng 2: Đang đi xuống đòn bác bỏ Tầng 2 (hiện ô đòn bác bỏ, phát hiện fail-low)
                                        node_vis_state = "scanning"
                                        visible_d2_count = 1
                                        seg = (loc - 0.30) / 0.34
                                        py_dot = float(n_rect.bottom) + (float(child_rects[0].centery) - float(n_rect.bottom)) * seg
                                        active_d2_idx = 0
                                        active_d2_col = (245, 158, 11)
                                        pending_packets.append(((float(cx), py_dot), (245, 158, 11), 3))
                                    else:
                                        # Chặng 3: ĐÚNG LÚC kích hoạt Beta Cutoff -> nhánh mới đổi ĐỎ, vạch ✕ & lóe +N nh SKIP!
                                        node_vis_state = "done"
                                        visible_d2_count = len(children)
                                        show_slash = True
                                        slash_flash = True
                                        if len(child_rects) >= 2:
                                            active_d2_idx = 1
                                            active_d2_col = (252, 165, 165)
                                        seg = (loc - 0.64) / 0.36
                                        pt = self._bezier_point(p0, p1, p2, max(0.54, 1.0 - seg * 0.46))
                                        pending_packets.append((pt, (239, 68, 68), 3))
                                else:
                                    # Nhánh eval (không bị cắt tỉa): dò xanh dương xuống Tầng 2 rồi quay lên
                                    if loc < 0.32:
                                        node_vis_state = "scanning"
                                        visible_d2_count = 0
                                        pt = self._bezier_point(p0, p1, p2, loc / 0.32)
                                        pending_packets.append((pt, (86, 166, 255), 3))
                                    elif loc < 0.72 and child_rects:
                                        node_vis_state = "done"
                                        sub_u = (loc - 0.32) / 0.40
                                        active_d2_idx = min(len(child_rects) - 1, int(sub_u * len(child_rects)))
                                        visible_d2_count = active_d2_idx + 1
                                        active_d2_col = (86, 166, 255)
                                        py_dot = float(child_rects[active_d2_idx].centery)
                                        pending_packets.append(((float(cx), py_dot), (86, 166, 255), 3))
                                    else:
                                        node_vis_state = "done"
                                        visible_d2_count = len(children)
                                        seg = (loc - 0.72) / 0.28
                                        pt = self._bezier_point(p0, p1, p2, max(0.0, 1.0 - seg))
                                        pending_packets.append((pt, (86, 166, 255), 3))

                # Chọn màu sắc thẻ & đường nối đúng theo node_vis_state
                if node_vis_state == "pending":
                    n_col = self.BORDER_STRONG
                    edge_w = 1
                    card_bg = self.PANEL_2
                    txt_col = self.MUTED
                elif node_vis_state == "scanning":
                    n_col = (74, 222, 128) if st == "pv" else (86, 166, 255)
                    edge_w = 2
                    card_bg = self.SELECTED_BG
                    txt_col = n_col
                else:
                    n_col = final_col
                    edge_w = 3 if st == "pv" else 1
                    card_bg = self.SELECTED_BG if st == "pv" else self.SURFACE
                    txt_col = n_col

                # Đường cong Bézier mượt từ Root -> Node tầng 1
                self._draw_bezier_curve(screen, pygame, p0, p1, p2, n_col, width=edge_w)

                if show_slash:
                    mid_pt = self._bezier_point(p0, p1, p2, 0.54)
                    mx_c, my_c = int(mid_pt[0]), int(mid_pt[1])
                    s_len = 8 if slash_flash else 6
                    pygame.draw.line(screen, (252, 165, 165), (mx_c - s_len, my_c - s_len), (mx_c + s_len, my_c + s_len), 2)
                    pygame.draw.line(screen, (239, 68, 68), (mx_c + s_len, my_c - s_len), (mx_c - s_len, my_c + s_len), 2)

                pygame.draw.rect(screen, card_bg, n_rect, border_radius=7)
                pygame.draw.rect(screen, n_col, n_rect, 2 if (st == "pv" and node_vis_state != "pending") or node_vis_state == "scanning" else 1, border_radius=7)
                screen.blit(mono.render(str(node.get("san", ""))[:8], True, txt_col), (n_rect.x + 8, n_rect.y + 5))

                if node_vis_state == "pending":
                    screen.blit(c_mono10.render("Chờ duyệt...", True, self.MUTED), (n_rect.x + 8, n_rect.y + 26))
                elif node_vis_state == "scanning":
                    screen.blit(c_mono10.render("Đang dò...", True, txt_col), (n_rect.x + 8, n_rect.y + 26))
                else:
                    sc_str = str(node.get("score_str", ""))
                    sc_col = self.MUTED if (sc_str.startswith("<=") or sc_str.startswith(">=")) else self.TEXT
                    screen.blit(c_mono11.render(sc_str[:12], True, sc_col), (n_rect.x + 8, n_rect.y + 25))
                    if st == "pv":
                        pv_t = c_mono10b.render("PV", True, (74, 222, 128))
                        screen.blit(pv_t, (n_rect.right - 22, n_rect.y + 6))
                    elif st == "pruned":
                        pr_t = c_mono9b.render("CUT", True, (239, 68, 68))
                        screen.blit(pr_t, (n_rect.right - 24, n_rect.y + 6))

                # Vẽ các nút phản đòn tầng 2 (MIN) — chỉ hiện các ô đã được hạt sáng mở rộng tới!
                for c_i, (ch, c_rect) in enumerate(zip(children[:visible_d2_count], child_rects[:visible_d2_count])):
                    c_st = ch.get("status", "eval")
                    is_d2_lit = (c_i == active_d2_idx and active_d2_col is not None)
                    # Khi đang dò đòn bác bỏ (node_vis_state == "scanning"), tô vàng/cam dò thay vì đỏ sớm
                    is_pruned_style = (c_st == "pruned") and (node_vis_state == "done")
                    c_col = active_d2_col if is_d2_lit else ((239, 68, 68) if is_pruned_style else self.MUTED)
                    if c_i == 0:
                        pygame.draw.line(screen, c_col, n_rect.midbottom, c_rect.midtop, 2 if is_d2_lit else 1)
                    else:
                        pygame.draw.line(screen, c_col if is_d2_lit else self.BORDER, child_rects[c_i - 1].midbottom, c_rect.midtop, 1)
                    if is_d2_lit and is_pruned_style:
                        bg_d2 = (78, 26, 34)
                    elif is_d2_lit:
                        bg_d2 = self.SELECTED_BG
                    elif is_pruned_style:
                        bg_d2 = (55, 22, 28)
                    else:
                        bg_d2 = self.PANEL_2
                    pygame.draw.rect(screen, bg_d2, c_rect, border_radius=5)
                    pygame.draw.rect(screen, c_col, c_rect, 2 if is_d2_lit else 1, border_radius=5)
                    c_txt = f"{ch.get('san', '')[:6]} {ch.get('score_str', '')}"
                    c_txt_col = (252, 165, 165) if is_pruned_style else (active_d2_col if is_d2_lit else self.TEXT)
                    screen.blit(c_mono10.render(c_txt, True, c_txt_col), (c_rect.x + 5, c_rect.y + 6))

            # Vẽ hạt sáng lên lớp trên cùng để luôn nhìn thấy rõ khi đi xuyên qua nút Tầng 1 & Tầng 2
            for pt_pos, pt_col, pt_r in pending_packets:
                self._draw_glow_dot(screen, pygame, pt_pos, pt_col, radius=pt_r)

        # 3. Lịch sử Iterative Deepening (d = 1 -> 2 -> 3) và chuỗi PV hiện tại
        id_box = pygame.Rect(x0, y0 + 458, panel.width - 36, 122)
        pygame.draw.rect(screen, self.CARD_DARK, id_box, border_radius=8)
        pygame.draw.rect(screen, self.BORDER, id_box, 1, border_radius=8)
        pv_line_txt = " -> ".join(pv_sans) if pv_sans else "Đang tính..."
        screen.blit(sec_font.render(f"ITERATIVE DEEPENING & CHUỖI PV HIỆN TẠI:  {pv_line_txt}", True, self.GREEN), (id_box.x + 12, id_box.y + 8))

        iy = id_box.y + 34
        for h_item in id_hist[-3:]:
            h_str = (
                f"d={h_item['depth']} | Best: {h_item['best_san']:<5} | Eval: {h_item['score_str']:<6} | "
                f"N={h_item['nodes']:<5} | Cut={h_item['cutoffs']:<4} | PV: {' '.join(h_item.get('pv_sans', []))}"
            )
            screen.blit(c_mono11.render(h_str[:112], True, self.TEXT), (id_box.x + 12, iy))
            iy += 26

    def _draw_thinking_neural(
        self,
        screen: Any,
        pygame: Any,
        panel: Any,
        step: Any,
        font: Any,
        sec_font: Any,
        small: Any,
        mono: Any,
        anim_ctx: dict[str, Any],
    ) -> None:
        x0, y0 = panel.x + 18, panel.y + 16
        payload = step.payload
        stage = int(payload.get("stage", 3))
        top_moves = payload.get("top_moves", [])
        val_v = float(payload.get("value_v", 0.0))
        win_p = float(payload.get("win_prob", 50.0))
        entropy = float(payload.get("entropy", 0.0))
        legal_cnt = int(payload.get("legal_count", 0))
        ckpt_ok = bool(payload.get("checkpoint_loaded", False))
        elapsed = float(anim_ctx["elapsed"])
        lerp_alpha = float(anim_ctx["lerp_alpha"])
        is_cinematic = bool(anim_ctx["is_cinematic"])

        c_mono10 = self._get_font(pygame, "consolas", 10)
        big_f = self._get_font(pygame, "consolas", 22, bold=True)
        meta_mono = self._get_font(pygame, "consolas", 11, bold=True)

        screen.blit(font.render("LEVEL 5 · DUAL-HEAD RESNET (SUY LUẬN TRỰC GIÁC 1 LƯỢT FORWARD)", True, self.ACCENT), (x0, y0))

        # 1. Pipeline 3 bước của mạng nơ-ron (luồng Forward Pass chạy 1 lần đúng pha hiện tại rồi dừng hẳn)
        flow_t = float(anim_ctx.get("flow_t", 1.0))
        flow_active = bool(anim_ctx.get("flow_active", False))
        stages = [
            (1, "1. Input Tensor", "18 × 8 × 8 planes"),
            (2, "2. Policy Head", f"Masked Softmax ({legal_cnt} nước)"),
            (3, "3. Value Head", f"V(s) = {val_v:+.2f} (Tanh)"),
        ]
        sw = 242
        for idx, (s_num, s_title, s_sub) in enumerate(stages):
            sr = pygame.Rect(x0 + idx * (sw + 18), y0 + 28, sw, 58)
            done = stage >= s_num
            is_cur = stage == s_num
            pygame.draw.rect(screen, self.SELECTED_BG if is_cur else self.CARD_DARK, sr, border_radius=8)
            pygame.draw.rect(screen, self.GREEN if is_cur else (self.ACCENT if done else self.BORDER), sr, 2 if is_cur else 1, border_radius=8)
            screen.blit(sec_font.render(s_title, True, self.GREEN if is_cur else self.TEXT), (sr.x + 12, sr.y + 8))
            screen.blit(small.render(s_sub, True, self.MUTED), (sr.x + 12, sr.y + 30))
            if idx < 2:
                ax = sr.right + 2
                ay = sr.centery
                conn_col = self.ACCENT if stage > s_num else self.BORDER
                pygame.draw.line(screen, conn_col, (ax, ay), (ax + 14, ay), 2)
                # Chế độ Nâng cao: sóng Forward Pass chạy 1 LẦN đúng vào cầu nối dẫn tới pha hiện tại (stage == s_num + 1)
                if is_cinematic and flow_active and stage == s_num + 1 and flow_t < 0.36:
                    wave_t = flow_t / 0.36
                    self._draw_glow_dot(screen, pygame, (ax + 14 * wave_t, ay), self.GREEN, radius=3)

        # 2. Trái dưới: Biểu đồ phân phối xác suất Policy Head (Top 8 nước đi)
        pol_box = pygame.Rect(x0, y0 + 100, 476, 480)
        pygame.draw.rect(screen, self.CARD_DARK, pol_box, border_radius=9)
        pygame.draw.rect(screen, self.BORDER, pol_box, 1, border_radius=9)
        screen.blit(sec_font.render("PHÂN PHỐI XÁC SUẤT POLICY HEAD P(s, a) — TOP 8", True, self.ACCENT), (pol_box.x + 14, pol_box.y + 12))

        max_p = max((float(m.get("prob", 0.0)) for m in top_moves), default=1.0)
        py = pol_box.y + 44
        for idx, mv_item in enumerate(top_moves[:8]):
            p_val = float(mv_item.get("prob", 0.0))
            is_top = idx == 0
            row_r = pygame.Rect(pol_box.x + 12, py, pol_box.width - 24, 46)
            pygame.draw.rect(screen, self.SELECTED_BG if (is_top and stage >= 2) else self.SURFACE, row_r, border_radius=6)
            pygame.draw.rect(screen, self.GREEN if (is_top and stage >= 2) else self.BORDER, row_r, 1, border_radius=6)
            screen.blit(mono.render(f"#{idx + 1} {mv_item['san']:<7}", True, self.GREEN if is_top else self.TEXT), (row_r.x + 10, row_r.y + 6))
            screen.blit(c_mono10.render(mv_item["uci"], True, self.MUTED), (row_r.x + 10, row_r.y + 25))

            bar_x = row_r.x + 110
            bar_w = 264
            pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(bar_x, row_r.y + 15, bar_w, 16), border_radius=5)
            target_r = (p_val / max(1e-6, max_p)) if stage >= 2 else 0.0
            if is_cinematic and stage == 2 and flow_active:
                # Thác nước lệch nhịp 1 lần ngay ở pha Policy Head
                stagger = self._ease_out_cubic((flow_t - 0.18 - idx * 0.05) / 0.30)
                target_r *= stagger
            sm_r = self._lerp_bar(f"nn_pol_{idx}", target_r, lerp_alpha)
            if stage >= 2 and sm_r > 0.005:
                fw = max(4, int(bar_w * sm_r))
                pygame.draw.rect(screen, self.GREEN if is_top else self.ACCENT, pygame.Rect(bar_x, row_r.y + 15, fw, 16), border_radius=5)
                if is_cinematic and is_top and stage == 2 and flow_active:
                    self._draw_glow_dot(screen, pygame, (bar_x + fw, row_r.y + 23), self.GREEN, radius=4)
                pct_s = mono.render(f"{p_val * 100:5.1f}%", True, self.GREEN if is_top else self.TEXT)
                screen.blit(pct_s, (row_r.right - pct_s.get_width() - 10, row_r.y + 15))
            py += 52

        # 3. Phải dưới: Value Head Gauge & Độ tự tin (Policy Entropy)
        val_box = pygame.Rect(x0 + 490, y0 + 100, panel.width - 36 - 490, 480)
        pygame.draw.rect(screen, self.CARD_DARK, val_box, border_radius=9)
        pygame.draw.rect(screen, self.BORDER, val_box, 1, border_radius=9)
        screen.blit(sec_font.render("VALUE HEAD & ĐỘ TỰ TIN", True, self.ACCENT), (val_box.x + 14, val_box.y + 12))

        gauge_c = (val_box.centerx, val_box.y + 124)
        pygame.draw.circle(screen, self.CLOCK_BG, gauge_c, 64)
        pygame.draw.circle(screen, self.BORDER_STRONG, gauge_c, 64, 8)
        target_wp = win_p if stage >= 3 else 0.0
        self._thinking_lerp_gauge += (target_wp - self._thinking_lerp_gauge) * lerp_alpha
        if abs(target_wp - self._thinking_lerp_gauge) < 0.05:
            self._thinking_lerp_gauge = target_wp
        if stage >= 3 and self._thinking_lerp_gauge > 0.5:
            arc_deg = int(360 * max(0.0, min(1.0, self._thinking_lerp_gauge / 100.0)))
            g_rect = pygame.Rect(gauge_c[0] - 58, gauge_c[1] - 58, 116, 116)
            arc_col = self.GREEN if val_v >= 0 else (248, 113, 113)
            for ang in range(-90, -90 + arc_deg, 8):
                pygame.draw.arc(screen, arc_col, g_rect, ang * 3.14159 / 180, (ang + 8) * 3.14159 / 180, 8)
        v_s = big_f.render(f"{val_v:+.2f}" if stage >= 3 else "...", True, self.TEXT)
        screen.blit(v_s, v_s.get_rect(center=(gauge_c[0], gauge_c[1] - 6)))
        w_s = small.render(f"Win Trắng: {win_p:.1f}%", True, self.ACCENT)
        screen.blit(w_s, w_s.get_rect(center=(gauge_c[0], gauge_c[1] + 20)))

        # Các thẻ thông số mô hình ResNet
        meta_rows = [
            ("Trạng thái trọng số", "best_model.pt" if ckpt_ok else "Untrained Fallback"),
            ("Policy Entropy", f"{entropy:.2f} bits (thấp = tự tin)"),
            ("Số bước nhìn xa", "0-ply (100% trực giác mạng)"),
            ("Tổng hành động", f"{legal_cnt} hợp lệ / 4096 masked"),
        ]
        my = val_box.y + 218
        for m_k, m_v in meta_rows:
            mr = pygame.Rect(val_box.x + 14, my, val_box.width - 28, 54)
            pygame.draw.rect(screen, self.SURFACE, mr, border_radius=7)
            pygame.draw.rect(screen, self.BORDER, mr, 1, border_radius=7)
            screen.blit(small.render(m_k, True, self.MUTED), (mr.x + 10, mr.y + 6))
            screen.blit(meta_mono.render(m_v[:34], True, self.TEXT), (mr.x + 10, mr.y + 28))
            my += 62

    def _draw_thinking_mcts(
        self,
        screen: Any,
        pygame: Any,
        panel: Any,
        step: Any,
        font: Any,
        sec_font: Any,
        small: Any,
        mono: Any,
        anim_ctx: dict[str, Any],
    ) -> None:
        x0, y0 = panel.x + 18, panel.y + 16
        payload = step.payload
        is_puct = bool(payload.get("is_puct", False))
        sim_idx = int(payload.get("sim_idx", 0))
        total_sims = int(payload.get("total_sims", 1))
        active_path = payload.get("active_path", [])
        leaf_val = float(payload.get("leaf_value", 0.0))
        root_children = payload.get("root_children", [])
        tree_snap = payload.get("tree_snapshot", [])
        elapsed = float(anim_ctx["elapsed"])
        lerp_alpha = float(anim_ctx["lerp_alpha"])
        is_cinematic = bool(anim_ctx["is_cinematic"])

        c_mono9 = self._get_font(pygame, "consolas", 9)
        c_mono10 = self._get_font(pygame, "consolas", 10)
        c_mono11 = self._get_font(pygame, "consolas", 11)
        is_decision = step.phase == "DECISION"

        side_label = str(payload.get("side_label", "bên đi"))
        champ_ver = payload.get("champion_version")
        if is_puct:
            if self.analysis_agent_id == "level8":
                ver_tag = f" · Champion v{champ_ver}" if champ_ver is not None else ""
                hdr_title = f"ALPHAZERO SELF-PLAY PUCT (L8{ver_tag}) · SIM {sim_idx}/{total_sims}"
            else:
                hdr_title = f"GUIDED MCTS PUCT + RESNET (L7) · SIM {sim_idx}/{total_sims}"
        else:
            hdr_title = f"VANILLA MCTS (PURE UCT + ROLLOUT) · SIM {sim_idx}/{total_sims}"
        screen.blit(font.render(hdr_title, True, self.ACCENT), (x0, y0))

        # 1. Thanh 4 pha chu trình MCTS
        mcts_phases = [
            ("SELECTION", "1. Selection", "PUCT" if is_puct else "UCB1"),
            ("EXPANSION", "2. Expansion", "Mở rộng nút lá"),
            ("NN_EVAL", "3. Evaluation", "ResNet V(s)" if is_puct else "Rollout SEE"),
            ("BACKPROP", "4. Backprop", "Cập nhật N, Q"),
        ]
        pw = 184
        for idx, (p_key, p_lbl, p_sub) in enumerate(mcts_phases):
            pr = pygame.Rect(x0 + idx * (pw + 8), y0 + 26, pw, 44)
            is_act = step.phase == p_key or (is_decision and p_key == "BACKPROP")
            ph_col = self.GREEN if (is_decision and is_act) else self.ORANGE
            pygame.draw.rect(screen, self.SELECTED_BG if is_act else self.CARD_DARK, pr, border_radius=7)
            pygame.draw.rect(screen, ph_col if is_act else self.BORDER, pr, 2 if is_act else 1, border_radius=7)
            screen.blit(sec_font.render(p_lbl, True, ph_col if is_act else self.TEXT), (pr.x + 10, pr.y + 4))
            screen.blit(small.render(p_sub, True, self.MUTED), (pr.x + 10, pr.y + 22))

        # 2. Cây tìm kiếm MCTS trực tiếp (Root -> Top 5 con -> Top 2 cháu)
        tree_box = pygame.Rect(x0, y0 + 80, panel.width - 36, 250)
        pygame.draw.rect(screen, self.CARD_DARK, tree_box, border_radius=9)
        pygame.draw.rect(screen, self.BORDER, tree_box, 1, border_radius=9)

        path_txt = " -> ".join(active_path[:3]) if active_path else "Khởi tạo gốc"
        screen.blit(
            small.render(
                f"Đường mô phỏng: Root -> {path_txt}  |  Leaf V = {self._fmt_q(leaf_val)}  |  Q theo bên {side_label}",
                True,
                self.GREEN if is_decision else self.ORANGE,
            ),
            (tree_box.x + 12, tree_box.y + 7),
        )

        # Chú thích màu sắc ngắn gọn ngay góc phải khung cây MCTS (đồng nhất với bảng màu L3)
        leg_font = self._get_font(pygame, "segoeui", 11)
        mcts_legend = [
            ("Dẫn đầu/Chốt", self.GREEN),
            ("Đang dò", self.ORANGE),
            ("Đã thăm (N>0)", self.ACCENT),
        ]
        lx = tree_box.right - 12
        for l_txt, l_col in reversed(mcts_legend):
            l_surf = leg_font.render(l_txt, True, self.MUTED)
            lx -= l_surf.get_width()
            screen.blit(l_surf, (lx, tree_box.y + 7))
            lx -= 12
            pygame.draw.circle(screen, l_col, (lx + 4, tree_box.y + 14), 4)
            lx -= 12

        root_r = pygame.Rect(tree_box.centerx - 68, tree_box.y + 30, 136, 30)
        flow_t = float(anim_ctx.get("flow_t", 1.0))
        flow_active = bool(anim_ctx.get("flow_active", False))
        bp_col = self.GREEN if (is_decision or leaf_val >= 0) else (239, 68, 68)
        # Chế độ Nâng cao: nút ROOT phát vòng sáng 1 LẦN duy nhất khi hạt Backprop trở về gốc rồi tắt hẳn
        if is_cinematic and sim_idx > 0 and flow_active and (not is_decision) and flow_t >= 0.88:
            grow = int(((flow_t - 0.88) / 0.12) * 6)
            pygame.draw.rect(screen, bp_col, root_r.inflate(grow * 2, grow), 1, border_radius=9)

        pygame.draw.rect(screen, self.SELECTED_BG, root_r, border_radius=7)
        pygame.draw.rect(screen, self.ACCENT, root_r, 2, border_radius=7)
        rt = mono.render(f"ROOT (N={sim_idx})", True, self.TEXT)
        screen.blit(rt, rt.get_rect(center=root_r.center))

        if tree_snap:
            n_c = len(tree_snap)
            slot_w = (tree_box.width - 24) // max(1, n_c)
            has_explicit_active = any(n.get("is_active") for n in tree_snap)
            pending_packets: list[tuple[tuple[float, float], tuple[int, int, int], int]] = []

            for idx, node in enumerate(tree_snap):
                cx = tree_box.x + 12 + idx * slot_w + slot_w // 2
                cy = tree_box.y + 92
                is_lead = idx == 0 and node.get("visits", 0) > 0
                is_act = bool(node.get("is_active", False))
                has_visits = int(node.get("visits", 0)) > 0
                # Ở bước chốt DECISION, nhánh thắng cuộc tô XANH LÁ; nút chưa thăm (N=0) giữ màu xám trung tính
                if is_decision and (is_act or is_lead):
                    n_col = self.GREEN
                elif is_act:
                    n_col = self.ORANGE
                elif is_lead:
                    n_col = self.GREEN
                elif has_visits:
                    n_col = self.ACCENT
                else:
                    n_col = self.BORDER_STRONG
                nr = pygame.Rect(cx - 64, cy, 128, 58)
                g_children = node.get("children", [])[:2]
                g_rects = [pygame.Rect(cx - 62, cy + 72 + g_i * 34, 124, 28) for g_i in range(len(g_children))]

                target_vs = min(1.0, float(node.get("visit_share", 0.0)))
                sm_vs = self._lerp_bar(f"mcts_node_{node['san']}", target_vs, lerp_alpha)

                # Đường cong Bézier mượt từ ROOT -> nhánh con; chế độ Nâng cao tự phình độ dày theo Visit Share
                p0 = (float(root_r.centerx), float(root_r.bottom))
                p2 = (float(nr.centerx), float(nr.top))
                p1 = (float(nr.centerx), float((root_r.bottom + nr.top) * 0.5))
                if is_cinematic:
                    edge_w = max(1, min(4, int(1 + sm_vs * 4.5)))
                    if is_act:
                        edge_w = max(2, edge_w)
                else:
                    edge_w = 3 if (is_act or is_lead) else 1
                self._draw_bezier_curve(screen, pygame, p0, p1, p2, n_col, width=edge_w)

                # Chế độ Nâng cao: luồng 1 LẦN xuyên 2 tầng ROOT -> Tầng 1 -> Nút cháu Tầng 2 -> Backprop lên ROOT rồi dừng hẳn
                active_g_idx = -1
                active_g_col: Optional[tuple[int, int, int]] = None
                is_flow_branch = is_act or (is_lead and not has_explicit_active)
                if is_cinematic and sim_idx > 0 and flow_active and is_flow_branch:
                    # Xác định nút cháu mục tiêu khớp active_path[1] (hoặc nút cháu đầu tiên)
                    target_g = 0
                    if len(active_path) >= 2 and g_children:
                        for gi, gn in enumerate(g_children):
                            if gn.get("san") == active_path[1]:
                                target_g = gi
                                break
                    run_limit = 0.76 if is_decision else 0.94
                    if flow_t < run_limit:
                        u = flow_t / run_limit
                        down_col = self.GREEN if is_decision else self.ORANGE
                        if g_rects:
                            t_gr = g_rects[target_g]
                            if u < 0.25:
                                # 1. Selection: ROOT -> Nhánh con Tầng 1
                                pt = self._bezier_point(p0, p1, p2, u / 0.25)
                                pending_packets.append((pt, down_col, 4))
                            elif u < 0.46:
                                # 2. Selection / Expansion: Xuyên từ Tầng 1 xuống nút cháu Tầng 2
                                seg = (u - 0.25) / 0.21
                                py_dot = float(nr.bottom) + (float(t_gr.centery) - float(nr.bottom)) * seg
                                active_g_idx = target_g
                                active_g_col = down_col
                                pending_packets.append(((float(cx), py_dot), down_col, 4))
                            elif u < 0.56:
                                # 3. Evaluation tại lá Tầng 2 (đổi màu theo Leaf V)
                                active_g_idx = target_g
                                active_g_col = bp_col
                                pending_packets.append(((float(cx), float(t_gr.centery)), bp_col, 5))
                            elif u < 0.76:
                                # 4. Backprop: Tầng 2 -> Tầng 1
                                seg = (u - 0.56) / 0.20
                                py_dot = float(t_gr.centery) + (float(nr.top) - float(t_gr.centery)) * seg
                                active_g_idx = target_g
                                active_g_col = bp_col
                                pending_packets.append(((float(cx), py_dot), bp_col, 4))
                            else:
                                # 5. Backprop: Tầng 1 -> ROOT
                                seg = (u - 0.76) / 0.24
                                pt = self._bezier_point(p0, p1, p2, max(0.0, 1.0 - seg))
                                pending_packets.append((pt, bp_col, 4))
                        else:
                            # Nhánh chưa có nút cháu: chạy 1 lượt xuống Tầng 1 rồi bật về ROOT
                            if u < 0.50:
                                pt = self._bezier_point(p0, p1, p2, u / 0.50)
                                pending_packets.append((pt, down_col, 4))
                            else:
                                pt = self._bezier_point(p0, p1, p2, max(0.0, 1.0 - (u - 0.50) / 0.50))
                                pending_packets.append((pt, bp_col, 4))

                pygame.draw.rect(screen, self.SELECTED_BG if (is_act or is_lead) else self.SURFACE, nr, border_radius=7)
                pygame.draw.rect(screen, n_col, nr, 2 if (is_act or is_lead) else 1, border_radius=7)

                screen.blit(mono.render(f"{node['san']:<6} N={node['visits']}", True, n_col), (nr.x + 8, nr.y + 6))
                q_str = f"Q={self._fmt_q(node['q_value'])}"
                p_str = f"P={node['prior'] * 100:.0f}%" if is_puct else f"U={min(9.9, node['u_score']):.2f}"
                screen.blit(c_mono10.render(f"{q_str} · {p_str}", True, self.TEXT), (nr.x + 8, nr.y + 25))
                # Thanh tỷ lệ lượt thăm nội suy mượt ngay trong thẻ nút
                pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(nr.x + 8, nr.y + 44, 112, 6), border_radius=3)
                vw = int(112 * sm_vs)
                if vw > 0:
                    pygame.draw.rect(screen, n_col, pygame.Rect(nr.x + 8, nr.y + 44, vw, 6), border_radius=3)

                # Các nhánh cháu (Tầng 2) — sáng viền khi luồng Selection/Backprop đi qua
                for g_i, (g_n, gr) in enumerate(zip(g_children, g_rects)):
                    is_g_lit = (g_i == active_g_idx and active_g_col is not None)
                    g_col = active_g_col if is_g_lit else self.BORDER
                    if g_i == 0:
                        pygame.draw.line(screen, active_g_col if is_g_lit else self.BORDER_STRONG, nr.midbottom, gr.midtop, 2 if is_g_lit else 1)
                    else:
                        pygame.draw.line(screen, active_g_col if is_g_lit else self.BORDER, g_rects[g_i - 1].midbottom, gr.midtop, 2 if is_g_lit else 1)
                    pygame.draw.rect(screen, self.SELECTED_BG if is_g_lit else self.PANEL_2, gr, border_radius=5)
                    pygame.draw.rect(screen, g_col, gr, 2 if is_g_lit else 1, border_radius=5)
                    gt = f"{g_n['san']:<5} N={g_n['visits']} Q={self._fmt_q(g_n['q_value'])}"
                    if len(gt) <= 19:
                        screen.blit(c_mono10.render(gt, True, active_g_col if is_g_lit else self.MUTED), (gr.x + 6, gr.y + 7))
                    else:
                        gt_s = f"{g_n['san']} N={g_n['visits']} {self._fmt_q(g_n['q_value'])}"
                        screen.blit(c_mono9.render(gt_s[:22], True, active_g_col if is_g_lit else self.MUTED), (gr.x + 5, gr.y + 8))

            # Vẽ hạt sáng lên lớp trên cùng để nhìn rõ hành trình xuyên Tầng 1 <-> Tầng 2
            for pt_pos, pt_col, pt_r in pending_packets:
                self._draw_glow_dot(screen, pygame, pt_pos, pt_col, radius=pt_r)

        # 3. Biểu đồ đối chiếu Prior P(s,a) vs Visit Posterior N/ΣN (L7/L8) hoặc Visit Share & Q (L4)
        cmp_box = pygame.Rect(x0, y0 + 340, panel.width - 36, 240)
        pygame.draw.rect(screen, self.CARD_DARK, cmp_box, border_radius=9)
        pygame.draw.rect(screen, self.BORDER, cmp_box, 1, border_radius=9)

        cmp_title = (
            "ĐỐI CHIẾU TRỰC GIÁC MẠNG (PRIOR P) vs TÌM KIẾM CÂY (VISIT SHARE N/ΣN)"
            if is_puct
            else "PHÂN BỔ LƯỢT THĂM (VISIT SHARE N/ΣN) & GIÁ TRỊ TRUNG BÌNH Q(s,a)"
        )
        screen.blit(sec_font.render(cmp_title, True, self.ACCENT), (cmp_box.x + 14, cmp_box.y + 10))

        # Chú thích màu 2 thanh
        if is_puct:
            pygame.draw.rect(screen, self.ACCENT, pygame.Rect(cmp_box.right - 250, cmp_box.y + 12, 12, 10), border_radius=2)
            screen.blit(small.render("Prior P(s,a)", True, self.MUTED), (cmp_box.right - 232, cmp_box.y + 9))
            pygame.draw.rect(screen, self.GREEN, pygame.Rect(cmp_box.right - 135, cmp_box.y + 12, 12, 10), border_radius=2)
            screen.blit(small.render("Visit N/ΣN", True, self.MUTED), (cmp_box.right - 117, cmp_box.y + 9))

        cy = cmp_box.y + 38
        for idx, row in enumerate(root_children[:6]):
            is_top = idx == 0 and row.get("visits", 0) > 0
            screen.blit(
                mono.render(f"{idx + 1}. {row['san']:<7}", True, self.GREEN if is_top else self.TEXT),
                (cmp_box.x + 14, cy + 5),
            )
            bar_x = cmp_box.x + 115
            bar_w = 395
            sm_vs_row = self._lerp_bar(f"mcts_vs_{row['san']}", min(1.0, float(row.get("visit_share", 0.0))), lerp_alpha)
            if is_puct:
                sm_pr_row = self._lerp_bar(f"mcts_pr_{row['san']}", min(1.0, float(row.get("prior", 0.0))), lerp_alpha)
                # Thanh trên: Prior P(s, a) màu xanh dương
                pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(bar_x, cy + 2, bar_w, 10), border_radius=4)
                pw_bar = max(2, int(bar_w * sm_pr_row))
                pygame.draw.rect(screen, self.ACCENT, pygame.Rect(bar_x, cy + 2, pw_bar, 10), border_radius=4)
                # Thanh dưới: Visit Share N/ΣN màu xanh lá
                pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(bar_x, cy + 15, bar_w, 10), border_radius=4)
                vw_bar = int(bar_w * sm_vs_row)
                if vw_bar > 0:
                    pygame.draw.rect(screen, self.GREEN, pygame.Rect(bar_x, cy + 15, vw_bar, 10), border_radius=4)
                stat_txt = f"P:{row['prior'] * 100:2.0f}% | N={row['visits']:<3} ({row['visit_share'] * 100:.0f}%) | Q:{self._fmt_q(row['q_value'])}"
            else:
                pygame.draw.rect(screen, self.CLOCK_BG, pygame.Rect(bar_x, cy + 6, bar_w, 14), border_radius=5)
                vw_bar = int(bar_w * sm_vs_row)
                if vw_bar > 0:
                    pygame.draw.rect(screen, self.GREEN if is_top else self.ACCENT, pygame.Rect(bar_x, cy + 6, vw_bar, 14), border_radius=5)
                stat_txt = f"N={row['visits']:<3} ({row['visit_share'] * 100:.0f}%) | Q:{self._fmt_q(row['q_value'])} | U:{min(9.9, row['u_score']):.2f}"
            screen.blit(c_mono11.render(stat_txt, True, self.TEXT), (bar_x + bar_w + 12, cy + 6))
            cy += 32


def launch_desktop_app() -> None:
    ChessPygameApp().run()


if __name__ == "__main__":
    launch_desktop_app()
