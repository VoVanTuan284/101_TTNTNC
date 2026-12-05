"""
chess_ai/ui/reasoning_tracer.py
Kiến trúc Single Source of Truth (Phân tích 1 lần — Ghi vết ngay trong lượt chạy thật):
Chạy đúng động cơ tìm kiếm thật của từng Agent (`level1` .. `level8`) theo đúng ngân sách
`time_limit` / `max_workload` mà người dùng thiết lập, trả về ĐỒNG THỜI:
  1. `best_move` & `stats` thật cho Tab Analysis
  2. `top_candidates` theo đúng hệ quy chiếu của chính Agent đó
  3. `ReasoningTrace` cho chế độ "Mô phỏng tư duy AI"

Đảm bảo tuyệt đối 100%: nước đi kết luận trên màn hình Mô phỏng tư duy LUÔN trùng khớp
với nước đi mà Tab Analysis chính đã tìm ra, và mở mô phỏng tức thì (0ms) từ cache chung.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple
import chess

from chess_ai.core.chess_env import ChessEnv
from chess_ai.core.evaluation import MATE_VALUE, evaluate_board
from chess_ai.search.mcts_node import MCTSNode


@dataclass
class ReasoningStep:
    step_idx: int
    phase: str
    title: str
    explanation: str
    preview_fen: str
    arrows: List[Dict[str, Any]] = field(default_factory=list)
    heatmap: Dict[int, float] = field(default_factory=dict)
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningTrace:
    fen: str
    agent_id: str
    agent_name: str
    family: str  # "random" | "heuristic" | "alphabeta" | "neural" | "mcts"
    best_move_uci: str
    best_move_san: str
    eval_display: str
    summary: str
    steps: List[ReasoningStep] = field(default_factory=list)


def _fmt_pawns(cp: float, turn_is_white: bool) -> str:
    w_cp = cp if turn_is_white else -cp
    if abs(w_cp) >= MATE_VALUE - 1000.0:
        return "+M" if w_cp > 0 else "-M"
    w_p = w_cp / 100.0
    if abs(w_p) < 0.005:
        w_p = 0.0
    return f"{w_p:+.2f}"


def _make_arrow(
    move: chess.Move,
    color: Tuple[int, int, int, int],
    width: int = 10,
    label: str = "",
) -> Dict[str, Any]:
    return {
        "from_sq": move.from_square,
        "to_sq": move.to_square,
        "color": color,
        "width": width,
        "label": label,
    }


def _moves_to_sans(board: chess.Board, moves: List[chess.Move]) -> List[str]:
    b = board.copy(stack=False)
    out: List[str] = []
    for mv in moves:
        if mv in b.legal_moves:
            out.append(b.san(mv))
            b.push(mv)
        else:
            break
    return out


def _pv_to_arrows(pv_moves: List[chess.Move]) -> List[Dict[str, Any]]:
    palette = [
        (74, 222, 128, 235),  # Nước 1 (ta)
        (56, 189, 248, 195),  # Nước 2 (đối thủ phản đòn)
        (167, 139, 250, 175),  # Nước 3 (ta đáp trả)
    ]
    arrows: List[Dict[str, Any]] = []
    for i, mv in enumerate(pv_moves[:3]):
        arrows.append(_make_arrow(mv, palette[i], max(7, 12 - i * 2), f"PV{i + 1}"))
    return arrows


def _run_level1_unified(
    env: ChessEnv,
    agent: Any,
    time_limit: Optional[float],
    max_workload: Optional[int],
    collect_trace: bool,
) -> Tuple[chess.Move, Dict[str, Any], List[Tuple[str, str, str]], Optional[ReasoningTrace]]:
    board = env.board
    fen = board.fen()
    legal = list(board.legal_moves)
    t0 = time.perf_counter()
    chosen = agent.select_move(env.clone(), time_limit, max_workload)
    elapsed = time.perf_counter() - t0
    stats = dict(getattr(agent, "last_search_stats", {}) or {})
    stats.setdefault("time_sec", elapsed)
    stats.setdefault("eval", float(evaluate_board(board)))
    stats.setdefault("nodes", float(len(legal)))
    stats.setdefault("simulations", 0.0)
    stats.setdefault("depth", 0.0)

    uniform_p = 1.0 / max(1, len(legal))
    chosen_san = board.san(chosen)
    top_candidates: List[Tuple[str, str, str]] = [(chosen_san, chosen.uci(), f"{uniform_p * 100:.1f}%")]
    for m in legal:
        if m != chosen and len(top_candidates) < 3:
            top_candidates.append((board.san(m), m.uci(), f"{uniform_p * 100:.1f}%"))

    if not collect_trace:
        return chosen, stats, top_candidates, None

    pool_init = [
        {"san": board.san(m), "uci": m.uci(), "prob": uniform_p, "selected": False}
        for m in ([chosen] + [m for m in legal if m != chosen][:11])
    ]
    pool_chosen = [
        {**row, "selected": row["uci"] == chosen.uci()}
        for row in pool_init
    ]
    steps = [
        ReasoningStep(
            step_idx=0,
            phase="INIT",
            title=f"Liệt kê {len(legal)} nước đi hợp lệ",
            explanation=(
                f"Level 1 không đánh giá chiến thuật hay nhìn xa. Nó sinh toàn bộ {len(legal)} "
                f"nước đi hợp lệ và gán xác suất đồng đều {uniform_p * 100:.1f}% cho mỗi nước."
            ),
            preview_fen=fen,
            arrows=[_make_arrow(m, (148, 163, 184, 120), 6) for m in legal[:10]],
            payload={"legal_count": len(legal), "uniform_prob": uniform_p, "pool": pool_init},
        ),
        ReasoningStep(
            step_idx=1,
            phase="RANDOM_DRAW",
            title=f"Rút thăm ngẫu nhiên: {chosen_san}",
            explanation=(
                f"Rút thăm ngẫu nhiên chọn đúng nước {chosen_san} ({chosen.uci()}) với xác suất đều 1/{len(legal)}. "
                "Đây là mốc cơ sở (Random Baseline) để đo mức tăng sức mạnh của các cấp AI cao hơn."
            ),
            preview_fen=fen,
            arrows=[_make_arrow(chosen, (74, 222, 128, 225), 12, chosen_san)],
            payload={
                "legal_count": len(legal),
                "uniform_prob": uniform_p,
                "pool": pool_chosen,
                "chosen_san": chosen_san,
            },
        ),
    ]
    trace = ReasoningTrace(
        fen=fen,
        agent_id="level1",
        agent_name=getattr(agent, "name", "Level1_Random"),
        family="random",
        best_move_uci=chosen.uci(),
        best_move_san=chosen_san,
        eval_display="N/A (Random)",
        summary=f"Chọn ngẫu nhiên 1/{len(legal)} nước hợp lệ: {chosen_san}.",
        steps=steps,
    )
    return chosen, stats, top_candidates, trace


def _run_level2_unified(
    env: ChessEnv,
    agent: Any,
    time_limit: Optional[float],
    max_workload: Optional[int],
    collect_trace: bool,
) -> Tuple[chess.Move, Dict[str, Any], List[Tuple[str, str, str]], Optional[ReasoningTrace]]:
    board = env.board
    fen = board.fen()
    turn_is_white = board.turn == chess.WHITE
    best_move = agent.select_move(
        env.clone(), time_limit, max_workload, collect_trace=collect_trace
    )
    stats = dict(getattr(agent, "last_search_stats", {}) or {})
    best_san = board.san(best_move)
    best_score = float(stats.get("eval", 0.0))

    raw_cands: List[Dict[str, Any]] = list(stats.pop("trace_candidates", []) or [])
    conflicts: List[Dict[str, Any]] = list(stats.pop("trace_conflicts", []) or [])
    tier_counts: Dict[int, int] = dict(stats.pop("trace_tier_counts", {}) or {})

    # Sắp xếp ứng viên theo đúng thứ tự ưu tiên của L2, đảm bảo `best_move` luôn ở vị trí #1
    raw_cands.sort(key=lambda r: (0 if r["move"] == best_move else 1, r["tier"], -r["score"]))

    top_candidates: List[Tuple[str, str, str]] = [
        (best_san, best_move.uci(), _fmt_pawns(best_score, turn_is_white))
    ]
    for r in raw_cands:
        if r["move"] != best_move and len(top_candidates) < 3:
            top_candidates.append((r["san"], r["uci"], _fmt_pawns(r["score"], turn_is_white)))

    if not collect_trace:
        return best_move, stats, top_candidates, None

    def _clean_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "san": r["san"],
                "uci": r["uci"],
                "tier": r["tier"],
                "rule": r["rule"],
                "static_eval": r["static_eval"],
                "center_bonus": r["center_bonus"],
                "threat": r["threat"],
                "score": r["score"],
                "is_conflict": r["is_conflict"],
            }
            for r in rows[:9]
        ]

    best_row = raw_cands[0] if raw_cands else {
        "move": best_move,
        "san": best_san,
        "uci": best_move.uci(),
        "tier": int(stats.get("selected_tier", 3)),
        "rule": str(stats.get("selected_rule", "T3_POSITIONAL")).replace("RULE_", ""),
        "static_eval": best_score,
        "center_bonus": 0.0,
        "threat": 0.0,
        "score": best_score,
        "is_conflict": False,
        "pos_sigs": [],
        "neg_sigs": [],
    }
    clean_all = _clean_rows(raw_cands)
    center_heat = {chess.D4: 0.55, chess.D5: 0.55, chess.E4: 0.55, chess.E5: 0.55}
    steps: List[ReasoningStep] = [
        ReasoningStep(
            step_idx=0,
            phase="INIT",
            title=f"Quét {int(stats.get('nodes', len(raw_cands)))} nước đi qua Phễu 6 Tầng Luật",
            explanation=(
                f"Level 2 phân tích 1-ply toàn bộ {int(stats.get('nodes', len(raw_cands)))} nước hợp lệ, "
                "tính điểm vật chất + PST, kiểm soát 4 ô trung tâm (d4, d5, e4, e5) và kiểm tra bẫy SEE."
            ),
            preview_fen=fen,
            heatmap=center_heat,
            arrows=[_make_arrow(r["move"], (86, 166, 255, 130), 7) for r in raw_cands[:6]],
            payload={
                "tier_counts": tier_counts,
                "candidates": clean_all,
                "conflicts": conflicts,
                "active_san": None,
                "active_tier": None,
            },
        )
    ]

    showcase = list(raw_cands[:4])
    worst_bad = next((r for r in reversed(raw_cands) if r["tier"] >= 4 or r["is_conflict"]), None)
    if worst_bad is not None and worst_bad not in showcase:
        showcase.append(worst_bad)

    for r in showcase:
        mv = r["move"]
        is_bad = r["tier"] >= 4 or r["threat"] >= 100.0
        col = (239, 68, 68, 210) if is_bad else ((74, 222, 128, 215) if r["tier"] <= 2 else (86, 166, 255, 200))
        if r["is_conflict"]:
            phase = "CONFLICT"
            expl = (
                f"Xung đột luật ở {r['san']}: có điểm cộng ({', '.join(r['pos_sigs'])}) "
                f"nhưng bị cảnh báo ({', '.join(r['neg_sigs'])}). Xếp vào Tier {r['tier']} ({r['rule']})."
            )
        else:
            phase = "TIER_SCAN"
            expl = (
                f"Đánh giá {r['san']} -> Tier {r['tier']} ({r['rule']}): "
                f"Static {r['static_eval']:+.0f}cp, Trung tâm {r['center_bonus']:+.0f}cp, "
                f"Rủi ro quân treo -{r['threat']:.0f}cp => Tổng {r['score']:+.0f}cp."
            )
        steps.append(
            ReasoningStep(
                step_idx=len(steps),
                phase=phase,
                title=f"Xét ứng viên {r['san']} — Tier {r['tier']} ({r['rule']})",
                explanation=expl,
                preview_fen=fen,
                arrows=[_make_arrow(mv, col, 11, r["san"])],
                heatmap={mv.to_square: 0.85},
                payload={
                    "tier_counts": tier_counts,
                    "candidates": clean_all,
                    "conflicts": conflicts,
                    "active_san": r["san"],
                    "active_tier": r["tier"],
                },
            )
        )

    steps.append(
        ReasoningStep(
            step_idx=len(steps),
            phase="DECISION",
            title=f"Chốt phương án tốt nhất: {best_san} (Tier {best_row['tier']})",
            explanation=(
                f"Chọn {best_san} vì đạt mức ưu tiên cao nhất Tier {best_row['tier']} ({best_row['rule']}) "
                f"với điểm tổng {best_score:+.0f}cp. Phát hiện {len(conflicts)} xung đột luật."
            ),
            preview_fen=fen,
            arrows=[
                _make_arrow(best_move, (74, 222, 128, 235), 12, best_san),
                *[_make_arrow(r["move"], (86, 166, 255, 115), 6) for r in raw_cands[1:3]],
            ],
            payload={
                "tier_counts": tier_counts,
                "candidates": clean_all,
                "conflicts": conflicts,
                "active_san": best_san,
                "active_tier": best_row["tier"],
            },
        )
    )

    trace = ReasoningTrace(
        fen=fen,
        agent_id="level2",
        agent_name=getattr(agent, "name", "Level2_Heuristic"),
        family="heuristic",
        best_move_uci=best_move.uci(),
        best_move_san=best_san,
        eval_display=_fmt_pawns(best_score, turn_is_white),
        summary=f"Tier {best_row['tier']} ({best_row['rule']}) -> {best_san} ({len(conflicts)} xung đột luật).",
        steps=steps,
    )
    return best_move, stats, top_candidates, trace


def _build_alphabeta_tree_nodes(
    board: chess.Board,
    iter_info: Dict[str, Any],
    turn_is_white: bool,
) -> List[Dict[str, Any]]:
    best_mv = iter_info["best_move"]
    root_moves = iter_info.get("root_moves", [])
    replies_map = iter_info.get("replies", {})

    # Đảm bảo nhánh PV tốt nhất luôn có mặt trong danh sách 6 nhánh đại diện hiển thị trên cây
    picked: List[Dict[str, Any]] = []
    seen_uci = set()
    best_entry = next((r for r in root_moves if r["move"] == best_mv), None)
    if best_entry is not None:
        picked.append(best_entry)
        seen_uci.add(best_mv.uci())
    for r in root_moves:
        if r["move"].uci() not in seen_uci and len(picked) < 6:
            picked.append(r)
            seen_uci.add(r["move"].uci())

    tree_nodes: List[Dict[str, Any]] = []
    for r in picked:
        mv = r["move"]
        san_1 = board.san(mv) if mv in board.legal_moves else mv.uci()
        b_after = board.copy(stack=False)
        if mv in b_after.legal_moves:
            b_after.push(mv)
        raw_reps = replies_map.get(mv, [])
        child_nodes: List[Dict[str, Any]] = []
        any_rep_pruned = False
        for rep in raw_reps[:4]:
            r_mv = rep["move"]
            r_san = b_after.san(r_mv) if r_mv in b_after.legal_moves else r_mv.uci()
            if rep.get("pruned"):
                any_rep_pruned = True
            child_nodes.append(
                {
                    "san": r_san,
                    "score_str": _fmt_pawns(float(rep["score"]), turn_is_white),
                    "status": "pruned" if rep.get("pruned") else "eval",
                }
            )
            rem = int(rep.get("remaining", 0))
            if rep.get("pruned") and rem > 0 and len(child_nodes) < 4:
                child_nodes.append(
                    {"san": f"+{rem} nhánh", "score_str": "SKIP", "status": "pruned"}
                )
        is_pv = mv == best_mv
        is_fail_low = (not is_pv) and (any_rep_pruned or not r.get("is_new_best", False))
        raw_sc_str = _fmt_pawns(float(r["score"]), turn_is_white)
        # Quy đổi dấu bất đẳng thức fail-low theo góc nhìn bên Trắng:
        # - Trắng đi (MAX): score_W <= alpha_W -> "<="
        # - Đen đi (MIN trong hệ quy chiếu Trắng): score_B <= alpha_B <=> score_W >= alpha_W -> ">="
        bound_op = "<=" if turn_is_white else ">="
        sc_disp = f"{bound_op} {raw_sc_str}" if is_fail_low else raw_sc_str
        status = "pv" if is_pv else ("pruned" if any_rep_pruned else "eval")
        tree_nodes.append(
            {
                "san": san_1,
                "uci": mv.uci(),
                "score_str": sc_disp,
                "status": status,
                "children": child_nodes[:4],
            }
        )
    return tree_nodes


def _run_level3_unified(
    env: ChessEnv,
    agent: Any,
    time_limit: Optional[float],
    max_workload: Optional[int],
    collect_trace: bool,
) -> Tuple[chess.Move, Dict[str, Any], List[Tuple[str, str, str]], Optional[ReasoningTrace]]:
    from chess_ai.search.alphabeta import search_alphabeta
    from chess_ai.search.transposition import TranspositionTable

    board = env.board
    fen = board.fen()
    turn_is_white = board.turn == chess.WHITE
    search_depth = 20 if (max_workload is not None or time_limit is not None) else int(getattr(agent, "default_depth", 4))
    trace_data: Optional[Dict[str, Any]] = {} if collect_trace else None
    # Dùng TT sạch riêng khi ghi vết để hiển thị trung thực cây tìm kiếm tầng 1-2 và số nút/cắt tỉa từng độ sâu
    active_tt = TranspositionTable(max_size_mb=16) if collect_trace else getattr(agent, "tt", None)

    best_move, stats = search_alphabeta(
        board=board,
        max_depth=search_depth,
        time_limit=time_limit,
        max_nodes=max_workload,
        use_tt=True,
        use_move_ordering=True,
        use_quiescence=bool(getattr(agent, "use_quiescence", True)),
        use_alpha_beta=True,
        tt=active_tt,
        use_pvs=bool(getattr(agent, "use_pvs", True)),
        use_aspiration=bool(getattr(agent, "use_aspiration", True)),
        trace_data=trace_data,
    )
    agent.last_search_stats = stats
    best_san = board.san(best_move)
    best_val = float(stats.get("eval", 0.0))

    # Trích xuất Top-3 ứng viên thật từ lần lặp sâu nhất của Alpha-Beta
    iterations = (trace_data or {}).get("iterations", [])
    top_candidates: List[Tuple[str, str, str]] = [
        (best_san, best_move.uci(), _fmt_pawns(best_val, turn_is_white))
    ]
    if iterations:
        last_root_moves = sorted(
            iterations[-1].get("root_moves", []),
            key=lambda r: float(r["score"]),
            reverse=True,
        )
        for r in last_root_moves:
            mv = r["move"]
            if mv != best_move and len(top_candidates) < 3 and mv in board.legal_moves:
                top_candidates.append((board.san(mv), mv.uci(), _fmt_pawns(float(r["score"]), turn_is_white)))

    if not collect_trace:
        return best_move, stats, top_candidates, None

    steps: List[ReasoningStep] = []
    id_history: List[Dict[str, Any]] = []
    final_tree_nodes: List[Dict[str, Any]] = []
    final_pv_moves: List[chess.Move] = [best_move]

    for iter_info in iterations:
        d = int(iter_info["depth"])
        b_mv = iter_info["best_move"]
        b_san = board.san(b_mv) if b_mv in board.legal_moves else b_mv.uci()
        b_val = float(iter_info["best_value"])
        pv_moves = iter_info.get("pv_moves") or [b_mv]
        pv_sans = _moves_to_sans(board, pv_moves)
        tree_nodes = _build_alphabeta_tree_nodes(board, iter_info, turn_is_white)
        final_tree_nodes = tree_nodes
        final_pv_moves = pv_moves

        id_history.append(
            {
                "depth": d,
                "best_san": b_san,
                "score_str": _fmt_pawns(b_val, turn_is_white),
                "nodes": int(iter_info["nodes"]),
                "cutoffs": int(iter_info["cutoffs"]),
                "tt_hits": int(iter_info["tt_hits"]),
                "pv_sans": pv_sans,
            }
        )

        # Bước tiến hóa theo từng độ sâu Iterative Deepening thật
        steps.append(
            ReasoningStep(
                step_idx=len(steps),
                phase="ID_DEPTH" if d == 1 else "PV_UPDATE",
                title=f"[Iterative Deepening d={d}] PV tốt nhất: {b_san} ({_fmt_pawns(b_val, turn_is_white)})",
                explanation=(
                    f"Hoàn tất độ sâu d={d} (có Quiescence + PVS + TT): đã duyệt {iter_info['nodes']:,} nút, "
                    f"cắt tỉa {iter_info['cutoffs']:,} nhánh Beta Cutoff, {iter_info['tt_hits']:,} TT Hits. "
                    f"Chuỗi PV: {' -> '.join(pv_sans)}."
                ),
                preview_fen=fen,
                arrows=_pv_to_arrows(pv_moves),
                payload={
                    "depth": d,
                    "turn_is_white": turn_is_white,
                    "id_history": list(id_history),
                    "tree_nodes": tree_nodes,
                    "pv_sans": pv_sans,
                    "nodes": int(iter_info["nodes"]),
                    "cutoffs": int(iter_info["cutoffs"]),
                    "tt_hits": int(iter_info["tt_hits"]),
                },
            )
        )

    # Nếu ở độ sâu cuối có các nhánh bị Beta Cutoff tiêu biểu, thêm 1 bước minh họa cắt tỉa thật
    if iterations:
        last_iter = iterations[-1]
        pruned_node = next((n for n in final_tree_nodes if n["status"] == "pruned"), None)
        if pruned_node is not None:
            pruned_mv = chess.Move.from_uci(pruned_node["uci"])
            steps.append(
                ReasoningStep(
                    step_idx=len(steps),
                    phase="BETA_CUTOFF",
                    title=f"[d={last_iter['depth']}] Cắt tỉa Alpha-Beta ở nhánh {pruned_node['san']}",
                    explanation=(
                        f"Nhánh {pruned_node['san']} ({pruned_node['score_str']}) bị đối thủ bác bỏ khiến điểm <= α, "
                        f"kích hoạt Beta Cutoff bỏ qua toàn bộ các biến còn lại (Tổng cắt tỉa: {last_iter['cutoffs']:,})."
                    ),
                    preview_fen=fen,
                    arrows=[
                        _make_arrow(best_move, (74, 222, 128, 180), 9, best_san),
                        _make_arrow(pruned_mv, (239, 68, 68, 225), 10, f"CUT {pruned_node['san']}"),
                    ],
                    payload={
                        "depth": int(last_iter["depth"]),
                        "turn_is_white": turn_is_white,
                        "id_history": list(id_history),
                        "tree_nodes": final_tree_nodes,
                        "pv_sans": _moves_to_sans(board, final_pv_moves),
                        "nodes": int(last_iter["nodes"]),
                        "cutoffs": int(last_iter["cutoffs"]),
                        "tt_hits": int(last_iter["tt_hits"]),
                    },
                )
            )

    final_pv_sans = _moves_to_sans(board, final_pv_moves)
    completed_d = int(stats.get("depth", 1))
    steps.append(
        ReasoningStep(
            step_idx=len(steps),
            phase="DECISION",
            title=f"Kết luận thực tế (d={completed_d}): Chọn {best_san} ({_fmt_pawns(best_val, turn_is_white)})",
            explanation=(
                f"Sau {int(stats.get('nodes', 0)):,} nút, {int(stats.get('cutoffs', 0)):,} Beta Cutoffs và "
                f"{int(stats.get('tt_hits', 0)):,} TT Hits ({stats.get('time_sec', 0.0) * 1000:.0f}ms), "
                f"Alpha-Beta chốt nước {best_san}. PV: {' -> '.join(final_pv_sans)}."
            ),
            preview_fen=fen,
            arrows=_pv_to_arrows(final_pv_moves),
            payload={
                "depth": completed_d,
                "turn_is_white": turn_is_white,
                "id_history": list(id_history),
                "tree_nodes": final_tree_nodes,
                "pv_sans": final_pv_sans,
                "nodes": int(stats.get("nodes", 0)),
                "cutoffs": int(stats.get("cutoffs", 0)),
                "tt_hits": int(stats.get("tt_hits", 0)),
            },
        )
    )

    trace = ReasoningTrace(
        fen=fen,
        agent_id="level3",
        agent_name=getattr(agent, "name", "Level3_AlphaBeta"),
        family="alphabeta",
        best_move_uci=best_move.uci(),
        best_move_san=best_san,
        eval_display=_fmt_pawns(best_val, turn_is_white),
        summary=f"ID Depth {completed_d} | PV: {' '.join(final_pv_sans)} | Cutoffs: {int(stats.get('cutoffs', 0))}",
        steps=steps,
    )
    return best_move, stats, top_candidates, trace


def _run_level5_unified(
    env: ChessEnv,
    agent: Any,
    collect_trace: bool,
) -> Tuple[chess.Move, Dict[str, Any], List[Tuple[str, str, str]], Optional[ReasoningTrace]]:
    import numpy as np
    from chess_ai.core.board_tensor import move_to_action_index

    board = env.board
    fen = board.fen()
    legal = list(board.legal_moves)
    t0 = time.perf_counter()
    probs, value_v = agent.predict_policy_and_value(board)
    elapsed = time.perf_counter() - t0

    turn_is_white = board.turn == chess.WHITE
    v_white = value_v if turn_is_white else -value_v
    win_prob = 50.0 + 50.0 * v_white

    scored: List[Tuple[float, chess.Move]] = []
    for mv in legal:
        idx = move_to_action_index(mv, board.turn)
        scored.append((float(probs[idx]), mv))
    scored.sort(key=lambda item: item[0], reverse=True)

    best_prob, best_mv = scored[0]
    best_san = board.san(best_mv)

    stats: Dict[str, Any] = {
        "nodes": 1.0,
        "simulations": 0.0,
        "depth": 0.0,
        "eval": float(value_v),
        "top_policy_prob": float(best_prob),
        "time_sec": float(elapsed),
    }
    agent.last_search_stats = stats

    top_candidates = [
        (board.san(mv), mv.uci(), f"{p * 100:.1f}%")
        for p, mv in scored[:3]
    ]

    if not collect_trace:
        return best_mv, stats, top_candidates, None

    top_rows = [
        {
            "san": board.san(mv),
            "uci": mv.uci(),
            "prob": p,
            "from_sq": mv.from_square,
            "to_sq": mv.to_square,
        }
        for p, mv in scored[:8]
    ]
    sq_heat_raw: Dict[int, float] = {}
    for p, mv in scored:
        sq_heat_raw[mv.to_square] = sq_heat_raw.get(mv.to_square, 0.0) + p
    max_h = max(sq_heat_raw.values()) if sq_heat_raw else 1.0
    heatmap = {sq: min(1.0, val / max(1e-6, max_h)) for sq, val in sq_heat_raw.items() if val > 0.01}

    p_arr = np.array([max(1e-9, p) for p, _ in scored], dtype=np.float64)
    entropy = float(-np.sum(p_arr * np.log2(p_arr)))
    ckpt_loaded = bool(getattr(agent, "checkpoint_loaded", False))

    base_payload = {
        "top_moves": top_rows,
        "value_v": float(v_white),
        "win_prob": float(win_prob),
        "entropy": entropy,
        "legal_count": len(legal),
        "checkpoint_loaded": ckpt_loaded,
    }
    steps = [
        ReasoningStep(
            step_idx=0,
            phase="TENSOR",
            title="1. Mã hóa bàn cờ sang Tensor (18 × 8 × 8)",
            explanation=(
                "Mạng Dual-Head ResNet chuyển thế cờ hiện tại thành 18 kênh (12 kênh quân cờ "
                "lật chuẩn hóa theo góc nhìn bên đi + 4 kênh nhập thành + 1 kênh En-Passant + 1 kênh luật 50 nước), không dùng cây tìm kiếm."
            ),
            preview_fen=fen,
            payload={**base_payload, "stage": 1},
        ),
        ReasoningStep(
            step_idx=1,
            phase="POLICY_HEAD",
            title="2. Policy Head + Legal Masking -> Bản đồ nhiệt xác suất P(s, a)",
            explanation=(
                f"Mạng gán -∞ cho {4096 - len(legal)} hành động bất hợp lệ rồi Softmax trên {len(legal)} "
                f"nước hợp lệ (Entropy = {entropy:.2f} bits). Nước có xác suất cao nhất: {best_san} ({best_prob * 100:.1f}%)."
            ),
            preview_fen=fen,
            heatmap=heatmap,
            arrows=[
                _make_arrow(
                    mv,
                    (74, 222, 128, min(240, int(110 + 130 * (p / max(1e-6, best_prob)))))
                    if i == 0
                    else (86, 166, 255, min(210, int(75 + 135 * (p / max(1e-6, best_prob))))),
                    max(5, int(5 + 8 * (p / max(1e-6, best_prob)))),
                    f"{p * 100:.0f}%",
                )
                for i, (p, mv) in enumerate(scored[:5])
            ],
            payload={**base_payload, "stage": 2},
        ),
        ReasoningStep(
            step_idx=2,
            phase="VALUE_HEAD",
            title=f"3. Value Head đánh giá V(s) = {v_white:+.2f} — Chốt {best_san}",
            explanation=(
                f"Nhánh Value Head ước lượng lợi thế bên Trắng V(s) = {v_white:+.2f} "
                f"(xác suất thắng ~{win_prob:.1f}%). Level 5 chọn ngay nước argmax {best_san} chỉ sau 1 lượt forward ({elapsed * 1000:.1f}ms)."
            ),
            preview_fen=fen,
            heatmap=heatmap,
            arrows=[_make_arrow(best_mv, (74, 222, 128, 240), 12, f"{best_san} ({best_prob * 100:.0f}%)")],
            payload={**base_payload, "stage": 3},
        ),
    ]
    trace = ReasoningTrace(
        fen=fen,
        agent_id="level5",
        agent_name=getattr(agent, "name", "Level5_Supervised"),
        family="neural",
        best_move_uci=best_mv.uci(),
        best_move_san=best_san,
        eval_display=f"{v_white:+.2f}",
        summary=f"1-pass ResNet -> {best_san} (P={best_prob * 100:.1f}%, V={v_white:+.2f})",
        steps=steps,
    )
    return best_mv, stats, top_candidates, trace


def _snapshot_mcts_children(
    board: chess.Board,
    root: MCTSNode,
    c_param: float,
    is_puct: bool,
    active_move: Optional[chess.Move] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    total_visits = max(1, sum(c.visit_count for c in root.children.values()))
    sqrt_n = math.sqrt(max(1, root.visit_count))
    log_n = math.log(max(1, root.visit_count))

    rows: List[Dict[str, Any]] = []
    for mv, child in root.children.items():
        if is_puct:
            u_val = c_param * child.prior * sqrt_n / (1.0 + child.visit_count)
        else:
            u_val = (
                c_param * math.sqrt(log_n / child.visit_count)
                if child.visit_count > 0
                else 9.99
            )
        rows.append(
            {
                "move": mv,
                "san": board.san(mv) if mv in board.legal_moves else mv.uci(),
                "uci": mv.uci(),
                "visits": child.visit_count,
                "visit_share": child.visit_count / float(total_visits),
                "q_value": child.q_value,
                "prior": child.prior,
                "u_score": u_val,
                "total_score": child.q_value + u_val,
                "is_active": mv == active_move,
            }
        )
    rows.sort(key=lambda r: (r["visits"], r["q_value"], r["prior"]), reverse=True)

    tree_snap: List[Dict[str, Any]] = []
    for r in rows[:5]:
        mv = r["move"]
        ch = root.children[mv]
        grand_rows: List[Dict[str, Any]] = []
        if ch.children:
            b2 = board.copy(stack=False)
            if mv in b2.legal_moves:
                b2.push(mv)
            g_items = sorted(
                ch.children.items(),
                key=lambda kv: (kv[1].visit_count, kv[1].q_value, kv[1].prior),
                reverse=True,
            )[:2]
            for g_mv, g_node in g_items:
                # Quy đổi Q nút cháu (lưu theo góc nhìn đối thủ ở tầng 1) về cùng góc nhìn bên đi ở ROOT!
                g_q_root = -float(g_node.q_value) if g_node.visit_count > 0 else 0.0
                grand_rows.append(
                    {
                        "san": b2.san(g_mv) if g_mv in b2.legal_moves else g_mv.uci(),
                        "visits": g_node.visit_count,
                        "q_value": g_q_root,
                        "prior": g_node.prior,
                    }
                )
        tree_snap.append(
            {
                "san": r["san"],
                "visits": r["visits"],
                "visit_share": r["visit_share"],
                "q_value": r["q_value"],
                "prior": r["prior"],
                "u_score": r["u_score"],
                "is_active": r["is_active"],
                "children": grand_rows,
            }
        )

    clean_rows = [{k: v for k, v in r.items() if k != "move"} for r in rows[:8]]
    return clean_rows, tree_snap


def _extract_mcts_pv(board: chess.Board, root: MCTSNode, max_len: int = 4) -> List[str]:
    pv_moves: List[chess.Move] = []
    cur = root
    while cur.children and len(pv_moves) < max_len:
        b_mv, b_ch = max(
            cur.children.items(),
            key=lambda kv: (kv[1].visit_count, kv[1].q_value, kv[1].prior),
        )
        if b_ch.visit_count == 0 and len(pv_moves) > 0:
            break
        pv_moves.append(b_mv)
        cur = b_ch
    return _moves_to_sans(board, pv_moves)


def _run_mcts_unified(
    env: ChessEnv,
    agent: Any,
    agent_id: str,
    time_limit: Optional[float],
    max_workload: Optional[int],
    collect_trace: bool,
) -> Tuple[chess.Move, Dict[str, Any], List[Tuple[str, str, str]], Optional[ReasoningTrace]]:
    from chess_ai.search.mcts_puct import run_puct_search
    from chess_ai.search.mcts_uct import run_uct_search

    board = env.board
    fen = board.fen()
    turn_is_white = board.turn == chess.WHITE
    is_puct = agent_id in ("level7", "level8")
    c_param = float(getattr(agent, "c_puct" if is_puct else "c_uct", 1.414))

    if max_workload is not None:
        sims_budget = int(max_workload)
    elif time_limit is not None:
        sims_budget = 100_000
    else:
        sims_budget = int(getattr(agent, "simulations", 200))

    raw_events: List[Dict[str, Any]] = []

    def _on_trace(ev: Dict[str, Any]) -> None:
        root_node: MCTSNode = ev["root"]
        path_moves: List[chess.Move] = ev.get("path_moves", [])
        active_mv = ev.get("best_move") or (path_moves[0] if path_moves else None)
        rows, tree_snap = _snapshot_mcts_children(board, root_node, c_param, is_puct, active_mv)
        pv_sans = _extract_mcts_pv(board, root_node, max_len=4)
        path_sans = _moves_to_sans(board, path_moves[:4])
        lead_mv = (
            max(
                root_node.children.items(),
                key=lambda kv: (kv[1].visit_count, kv[1].q_value, kv[1].prior),
            )[0]
            if root_node.children
            else active_mv
        )
        raw_leaf_v = float(ev.get("leaf_value", 0.0))
        # Với sự kiện "step", leaf_value từ động cơ là theo lượt bên tại nút lá (độ sâu len(path_moves)).
        # Đảo dấu ở độ sâu lẻ để mọi Leaf V và Q trên cây đều đồng nhất theo góc nhìn bên đi tại ROOT!
        if ev["event"] == "step" and (len(path_moves) % 2 == 1):
            leaf_v_root = -raw_leaf_v
        else:
            leaf_v_root = raw_leaf_v
        raw_events.append(
            {
                "event": ev["event"],
                "reason": ev.get("reason"),
                "best_move": ev.get("best_move"),
                "lead_move": lead_mv,
                "active_root_move": active_mv,
                "path_moves": list(path_moves[:3]),
                "path_sans": path_sans,
                "completed_sims": int(ev.get("completed_sims", 0)),
                "leaf_value": leaf_v_root,
                "rows": rows,
                "tree_snap": tree_snap,
                "pv_sans": pv_sans,
            }
        )

    trace_cb = _on_trace if collect_trace else None

    if is_puct:
        best_move, stats, root = run_puct_search(
            board=board,
            model=agent.model,
            simulations=sims_budget,
            time_limit=time_limit,
            c_puct=c_param,
            eval_mode=True,
            root=None,
            device=getattr(agent, "device", None),
            rng=getattr(agent, "_rng", None),
            fpu_reduction=float(getattr(agent, "fpu_reduction", 0.2)),
            eval_cache=getattr(agent, "_eval_cache", None),
            max_cache_size=int(getattr(agent, "eval_cache_size", 8192)),
            batch_size=int(getattr(agent, "batch_size", 1)),
            uniform_prior=bool(getattr(agent, "uniform_prior", False)),
            on_trace_step=trace_cb,
        )
    else:
        best_move, stats, root = run_uct_search(
            board=board,
            simulations=sims_budget,
            time_limit=time_limit,
            c_uct=c_param,
            max_rollout_depth=int(getattr(agent, "max_rollout_depth", 60)),
            root=None,
            rng=getattr(agent, "_rng", None),
            rollout_mode=str(getattr(agent, "rollout_mode", "see_tactical")),
            on_trace_step=trace_cb,
        )

    agent.last_search_stats = stats
    best_san = board.san(best_move)
    best_q = float(stats.get("eval", 0.0))
    q_white = best_q if turn_is_white else -best_q
    if abs(q_white) < 0.005:
        q_white = 0.0
    actual_total_sims = max(1, int(stats.get("simulations", 0)))
    side_label = "Trắng" if turn_is_white else "Đen"
    champ_meta = getattr(agent, "checkpoint_meta", {}) or {}
    champ_ver = champ_meta.get("champion_version", 0) if agent_id == "level8" else None

    # Trích xuất Top-3 ứng viên thật từ cây MCTS root (cùng đơn vị N & Q!)
    sorted_children = sorted(
        root.children.items(),
        key=lambda kv: (kv[1].visit_count, kv[1].q_value, kv[1].prior),
        reverse=True,
    )
    top_candidates: List[Tuple[str, str, str]] = []
    # Đảm bảo best_move đứng đầu
    best_ch = root.children.get(best_move)
    best_q_w = (best_ch.q_value if best_ch else best_q) * (1.0 if turn_is_white else -1.0)
    top_candidates.append((best_san, best_move.uci(), f"{best_q_w:+.2f}"))
    for mv, ch in sorted_children:
        if mv != best_move and len(top_candidates) < 3 and mv in board.legal_moves:
            qw = ch.q_value * (1.0 if turn_is_white else -1.0)
            top_candidates.append((board.san(mv), mv.uci(), f"{qw:+.2f}"))

    if not collect_trace:
        return best_move, stats, top_candidates, None

    steps: List[ReasoningStep] = []
    for ev in raw_events:
        ev_type = ev["event"]
        sim_i = ev["completed_sims"]
        rows = ev["rows"]
        tree_snap = ev["tree_snap"]
        path_sans = ev["path_sans"]
        leaf_v = ev["leaf_value"]
        pv_sans = ev["pv_sans"]

        if ev_type == "shortcut":
            reason_txt = "Chiếu hết ngay trong 1 nước (Mate-in-1)" if ev["reason"] == "mate_in_1" else "Nước đi bắt buộc duy nhất"
            steps.append(
                ReasoningStep(
                    step_idx=len(steps),
                    phase="DECISION",
                    title=f"Lối tắt chiến thuật: {best_san} ({reason_txt})",
                    explanation=f"Động cơ phát hiện {reason_txt} ngay tại nút gốc nên chọn tức thì {best_san} mà không cần mở cây mô phỏng.",
                    preview_fen=fen,
                    arrows=[_make_arrow(best_move, (74, 222, 128, 240), 12, best_san)],
                    payload={
                        "sim_idx": 0,
                        "total_sims": 0,
                        "is_puct": is_puct,
                        "side_label": side_label,
                        "champion_version": champ_ver,
                        "active_path": [best_san],
                        "leaf_value": leaf_v,
                        "root_children": rows,
                        "tree_snapshot": tree_snap,
                        "pv_sans": [best_san],
                    },
                )
            )
            continue

        if ev_type == "init":
            if is_puct and rows:
                top_p = max(rows, key=lambda r: r["prior"])
                top_p_mv = chess.Move.from_uci(top_p["uci"])
                steps.append(
                    ReasoningStep(
                        step_idx=len(steps),
                        phase="NN_EVAL",
                        title=f"Khởi tạo cây PUCT bằng ResNet (V_root = {leaf_v:+.2f})",
                        explanation=(
                            f"Mạng nơ-ron cung cấp trực giác ban đầu P(s, a) cho {len(root.children)} nhánh "
                            f"(ưu tiên cao nhất: {top_p['san']} = {top_p['prior'] * 100:.1f}%). "
                            f"Bắt đầu {actual_total_sims} lượt mô phỏng PUCT thật theo ngân sách đã chọn."
                        ),
                        preview_fen=fen,
                        arrows=[_make_arrow(top_p_mv, (86, 166, 255, 200), 10, f"P={top_p['prior'] * 100:.0f}%")],
                        payload={
                            "sim_idx": 0,
                            "total_sims": actual_total_sims,
                            "is_puct": True,
                            "side_label": side_label,
                            "champion_version": champ_ver,
                            "active_path": [],
                            "leaf_value": leaf_v,
                            "root_children": rows,
                            "tree_snapshot": tree_snap,
                            "pv_sans": [top_p["san"]],
                        },
                    )
                )
            else:
                steps.append(
                    ReasoningStep(
                        step_idx=len(steps),
                        phase="INIT",
                        title=f"Khởi tạo gốc UCT với {len(root.children)} nhánh ngang nhau",
                        explanation=(
                            f"Level 4 (Pure UCT) không dùng mạng nơ-ron nên mọi nhánh bắt đầu với N=0. "
                            f"Bắt đầu {actual_total_sims} lượt mô phỏng thật (Selection -> Expansion -> Rollout -> Backprop)."
                        ),
                        preview_fen=fen,
                        payload={
                            "sim_idx": 0,
                            "total_sims": actual_total_sims,
                            "is_puct": False,
                            "side_label": side_label,
                            "champion_version": champ_ver,
                            "active_path": [],
                            "leaf_value": 0.0,
                            "root_children": rows,
                            "tree_snapshot": tree_snap,
                            "pv_sans": [],
                        },
                    )
                )
            continue

        if ev_type == "step":
            lead = rows[0] if rows else {"san": best_san, "visits": 0, "visit_share": 0.0, "q_value": 0.0}
            lead_mv = ev["lead_move"]
            act_mv = ev["active_root_move"]
            phase_name = "SELECTION" if sim_i == 1 else ("EXPANSION" if sim_i == 2 else "BACKPROP")
            arrs: List[Dict[str, Any]] = []
            if sim_i <= 2 and ev["path_moves"]:
                arrs = [
                    _make_arrow(mv, (56, 189, 248, 225) if i == 0 else (167, 139, 250, 185), max(7, 11 - i * 2), s)
                    for i, (mv, s) in enumerate(zip(ev["path_moves"], path_sans))
                ]
            else:
                if lead_mv is not None:
                    arrs.append(
                        _make_arrow(
                            lead_mv,
                            (74, 222, 128, 230),
                            12,
                            f"{lead['san']} ({lead['visit_share'] * 100:.0f}%)",
                        )
                    )
                if act_mv is not None and act_mv != lead_mv:
                    arrs.append(_make_arrow(act_mv, (245, 158, 11, 185), 8, f"Sim#{sim_i}"))

            steps.append(
                ReasoningStep(
                    step_idx=len(steps),
                    phase=phase_name,
                    title=f"Sim #{sim_i}/{actual_total_sims} — Dẫn đầu: {lead['san']} (N={lead['visits']})",
                    explanation=(
                        f"Duyệt nhánh {' -> '.join(path_sans) if path_sans else lead['san']} đạt V={leaf_v:+.2f} "
                        f"và lan truyền ngược về gốc. Hiện {lead['san']} dẫn đầu với {lead['visits']} lượt thăm "
                        f"({lead['visit_share'] * 100:.0f}%), Q = {lead['q_value']:+.2f}."
                    ),
                    preview_fen=fen,
                    arrows=arrs,
                    payload={
                        "sim_idx": sim_i,
                        "total_sims": actual_total_sims,
                        "is_puct": is_puct,
                        "side_label": side_label,
                        "champion_version": champ_ver,
                        "active_path": path_sans,
                        "leaf_value": leaf_v,
                        "root_children": rows,
                        "tree_snapshot": tree_snap,
                        "pv_sans": pv_sans,
                    },
                )
            )
            continue

        if ev_type == "done":
            best_visits = root.children[best_move].visit_count if best_move in root.children else 0
            prior_note = ""
            if is_puct and rows:
                top_p = max(rows, key=lambda r: r["prior"])
                if top_p["san"] != best_san:
                    prior_note = (
                        f" Cây tìm kiếm đã sửa trực giác ban đầu (Prior thích {top_p['san']}, "
                        f"nhưng sau {actual_total_sims} sims chọn {best_san})!"
                    )
            steps.append(
                ReasoningStep(
                    step_idx=len(steps),
                    phase="DECISION",
                    title=f"Kết luận thực tế: {best_san} ({best_visits}/{actual_total_sims} lượt thăm)",
                    explanation=(
                        f"Sau {actual_total_sims} mô phỏng thật ({stats.get('time_sec', 0.0) * 1000:.0f}ms), "
                        f"nhánh {best_san} có số lượt thăm cao nhất (N={best_visits}, Q={best_q:+.2f}).{prior_note}"
                    ),
                    preview_fen=fen,
                    arrows=[_make_arrow(best_move, (74, 222, 128, 240), 12, best_san)],
                    payload={
                        "sim_idx": actual_total_sims,
                        "total_sims": actual_total_sims,
                        "is_puct": is_puct,
                        "side_label": side_label,
                        "champion_version": champ_ver,
                        "active_path": [best_san],
                        "leaf_value": best_q,
                        "root_children": rows,
                        "tree_snapshot": tree_snap,
                        "pv_sans": pv_sans or [best_san],
                    },
                )
            )

    trace = ReasoningTrace(
        fen=fen,
        agent_id=agent_id,
        agent_name=getattr(agent, "name", agent_id),
        family="mcts",
        best_move_uci=best_move.uci(),
        best_move_san=best_san,
        eval_display=f"{q_white:+.2f}",
        summary=f"{'PUCT' if is_puct else 'UCT'} {actual_total_sims} sims -> {best_san} (N={root.children[best_move].visit_count if best_move in root.children else 0}, Q={best_q:+.2f})",
        steps=steps,
    )
    return best_move, stats, top_candidates, trace


def run_agent_analysis_with_trace(
    fen: str,
    agent_id: str,
    agent: Any,
    time_limit: Optional[float] = None,
    max_workload: Optional[int] = None,
    collect_trace: bool = True,
) -> Tuple[Optional[chess.Move], Dict[str, Any], List[Tuple[str, str, str]], Optional[ReasoningTrace]]:
    """
    Điểm vào Single-Source-of-Truth duy nhất cho cả Tab Analysis và Chế độ Mô phỏng tư duy AI.
    Chạy đúng 1 lần động cơ thật của `agent` theo ngân sách `time_limit` / `max_workload`,
    trả về (best_move, stats, top_candidates, trace).
    """
    env = ChessEnv(fen)
    if env.is_terminal():
        res = env.result() or 0.0
        term_trace = ReasoningTrace(
            fen=fen,
            agent_id=agent_id,
            agent_name=getattr(agent, "name", agent_id),
            family="random",
            best_move_uci="-",
            best_move_san="Kết thúc",
            eval_display="1-0" if res > 0 else ("0-1" if res < 0 else "½-½"),
            summary="Thế cờ đã kết thúc, không còn nước đi hợp lệ.",
            steps=[],
        ) if collect_trace else None
        return None, {"eval": res, "nodes": 0.0, "simulations": 0.0, "depth": 0.0, "time_sec": 0.0}, [], term_trace

    aid = agent_id.strip().lower()
    if aid == "level1":
        return _run_level1_unified(env, agent, time_limit, max_workload, collect_trace)
    if aid == "level2":
        return _run_level2_unified(env, agent, time_limit, max_workload, collect_trace)
    if aid == "level3":
        return _run_level3_unified(env, agent, time_limit, max_workload, collect_trace)
    if aid == "level5":
        return _run_level5_unified(env, agent, collect_trace)
    if aid in ("level4", "level7", "level8"):
        return _run_mcts_unified(env, agent, aid, time_limit, max_workload, collect_trace)

    # Fallback cho tác tử mở rộng khác
    t0 = time.perf_counter()
    mv = agent.select_move(env.clone(), time_limit, max_workload)
    st = dict(getattr(agent, "last_search_stats", {}) or {})
    st.setdefault("time_sec", time.perf_counter() - t0)
    san = env.san(mv)
    return mv, st, [(san, mv.uci(), "0.00")], None


def generate_reasoning_trace(
    fen: str,
    agent_id: str,
    agent: Any,
    time_limit: Optional[float] = None,
    max_workload: Optional[int] = None,
) -> ReasoningTrace:
    """Wrapper tiện ích trả về ReasoningTrace từ cùng 1 động cơ Single-Source-of-Truth."""
    if time_limit is None and max_workload is None:
        max_workload = 40 if agent_id.strip().lower() in ("level4", "level7", "level8") else 2000
    _, _, _, trace = run_agent_analysis_with_trace(
        fen=fen,
        agent_id=agent_id,
        agent=agent,
        time_limit=time_limit,
        max_workload=max_workload,
        collect_trace=True,
    )
    assert trace is not None
    return trace
