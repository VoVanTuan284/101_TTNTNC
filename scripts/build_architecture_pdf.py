"""
scripts/build_architecture_pdf.py
Sinh tài liệu PDF kỹ thuật 8 trang cho dự án 101_TTNTNC (Hệ thống Game AI Cờ vua Đa cấp độ 8x8 FIDE).
- Nội dung: 100% dựa trên thiết kế thực tế của dự án (Clean Architecture, ETL Lichess Elite,
  8 cấp độ tác tử L1-L8, Desktop UI V2.0 & Bộ Mô phỏng tư duy AI, kết quả thực nghiệm RQ1-RQ4).
- Hình thức: Bố cục cheat-sheet kỹ thuật đơn sắc kết hợp điểm nhấn mực xanh, trình bày theo mạch
  tiến hóa từng bước rõ ràng, sơ đồ vector SVG sắc nét chuẩn in ấn A4.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = PROJECT_ROOT / "docs" / "101_TTNTNC_Architecture_Guide.pdf"
TMP_HTML = PROJECT_ROOT / "docs" / "_architecture_guide_build.html"


CSS = r"""
@page {
  size: A4 portrait;
  margin: 0;
}
* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}
body {
  font-family: "Segoe UI", "Roboto", "Arial", sans-serif;
  background: #e5e7eb;
  color: #111827;
  -webkit-print-color-adjust: exact !important;
  print-color-adjust: exact !important;
}
.page {
  width: 210mm;
  height: 297mm;
  background: #ffffff;
  margin: 0 auto 8mm auto;
  padding: 11mm 11mm 10mm 11mm;
  position: relative;
  overflow: hidden;
  page-break-after: always;
  display: flex;
  flex-direction: column;
}
.page:last-child {
  page-break-after: auto;
}
@media print {
  body { background: #ffffff; }
  .page { margin: 0; box-shadow: none; }
}

/* Soft Nordic Slate-Blue editorial cheat-sheet styling */
.sheet-frame {
  flex: 1;
  border: 1.2pt solid #94a3b8;
  border-radius: 10px;
  padding: 9px 11px 8px 11px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  position: relative;
}
.header-row {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  border-bottom: 1pt solid #dbe4f0;
  padding-bottom: 5px;
}
.title-main {
  font-size: 16pt;
  font-weight: 900;
  letter-spacing: -0.3px;
  color: #1e3a5f;
  line-height: 1.12;
  text-transform: uppercase;
}
.title-sub {
  font-size: 9pt;
  color: #475569;
  margin-top: 2px;
  font-weight: 500;
}
.badge-pill {
  background: #3b5b84;
  color: #ffffff;
  font-size: 7.7pt;
  font-weight: 800;
  letter-spacing: 0.5px;
  padding: 4px 10px;
  border-radius: 999px;
  white-space: nowrap;
  text-transform: uppercase;
}
.badge-pill.accent {
  background: #2b6cb0;
}
.ribbon {
  background: #f1f6fc;
  border: 0.7pt solid #cbd9ea;
  border-radius: 6px;
  padding: 3.5px 9px;
  font-size: 7.7pt;
  color: #334e68;
  font-weight: 600;
}
.two-col {
  display: flex;
  gap: 9px;
  flex: 1;
  min-height: 0;
}
.col-left {
  flex: 1.28;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.col-right {
  flex: 0.92;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.panel-gray {
  background: #f6f8fb;
  border: 0.9pt solid #d8e1ec;
  border-radius: 9px;
  padding: 8px 10px;
}
.panel-white {
  background: #ffffff;
  border: 0.9pt solid #cbd5e1;
  border-radius: 9px;
  padding: 7px 9px;
}
.panel-dark {
  background: #edf3fa;
  color: #1e293b;
  border: 0.9pt solid #bfdbfe;
  border-left: 3.5pt solid #3b5b84;
  border-radius: 8px;
  padding: 7px 10px;
}
.sec-h {
  font-size: 9.6pt;
  font-weight: 800;
  color: #1e3a5f;
  margin-bottom: 4px;
}
.sub-h {
  font-size: 8.3pt;
  font-weight: 800;
  color: #1e293b;
  margin-top: 5px;
  margin-bottom: 2px;
}
p, li {
  font-size: 7.65pt;
  line-height: 1.37;
  color: #334155;
}
ul {
  padding-left: 13px;
}
li {
  margin-bottom: 2px;
}
.formula-box {
  background: #ffffff;
  border: 0.9pt solid #b6c6d9;
  border-radius: 6px;
  padding: 5px 8px;
  text-align: center;
  font-family: "Cambria Math", "Times New Roman", serif;
  font-size: 9.4pt;
  font-weight: 700;
  color: #1e3a5f;
  margin: 4px 0;
}
.mono {
  font-family: "Consolas", "Courier New", monospace;
  font-size: 7.2pt;
  background: #e6eef7;
  padding: 0.5px 3px;
  border-radius: 3px;
  color: #1e3a5f;
}
.panel-dark .mono {
  background: #dbeafe;
  color: #1e3a5f;
}
.bottom-strip {
  background: #f8fafc;
  border: 0.9pt solid #cbd5e1;
  border-radius: 9px;
  padding: 7px 10px;
  display: flex;
  gap: 10px;
  align-items: stretch;
}
.bottom-col {
  flex: 1;
}
.bottom-col.mid {
  flex: 1.1;
  border-left: 0.7pt dashed #cbd5e1;
  border-right: 0.7pt dashed #cbd5e1;
  padding: 0 9px;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 7.25pt;
}
th {
  background: #e2ecf7;
  color: #1e3a5f;
  border-bottom: 1.2pt solid #93b4d8;
  text-align: left;
  padding: 4px 5px;
  font-weight: 800;
  font-size: 7.15pt;
}
td {
  border-bottom: 0.6pt solid #cbd5e1;
  padding: 3.4px 5px;
  color: #1e293b;
  vertical-align: top;
}
tr:nth-child(even) td {
  background: #f8fafc;
}
.num {
  text-align: right;
  font-family: "Consolas", monospace;
  font-weight: 700;
}
.page-footer {
  display: flex;
  justify-content: space-between;
  font-size: 7pt;
  color: #64748b;
  margin-top: 4px;
  padding: 0 2px;
}
.kpi-row {
  display: flex;
  gap: 6px;
}
.kpi-card {
  flex: 1;
  background: #f8fafc;
  border: 0.8pt solid #cbd5e1;
  border-radius: 7px;
  padding: 5px 7px;
  text-align: center;
}
.kpi-val {
  font-size: 11.2pt;
  font-weight: 900;
  color: #0f172a;
  font-family: "Consolas", monospace;
}
.kpi-lbl {
  font-size: 6.8pt;
  color: #64748b;
  margin-top: 1px;
}
svg {
  display: block;
  width: 100%;
  height: auto;
}
.svg-wrap {
  background: #ffffff;
  border: 0.8pt solid #e2e8f0;
  border-radius: 8px;
  padding: 4px;
}
"""


def page_1_system_overview() -> str:
    return r"""
<div class="page">
  <div class="sheet-frame">
    <div class="header-row">
      <div>
        <div class="title-main">KIẾN TRÚC HỆ THỐNG GAME AI CỜ VUA ĐA CẤP ĐỘ</div>
        <div class="title-sub">Tài liệu thiết kế kiến trúc &amp; đặc tả kỹ thuật toàn diện 8 cấp độ tác tử — Dự án <b>101_TTNTNC</b> (Cờ vua FIDE 8×8)</div>
      </div>
      <div class="badge-pill">101_TTNTNC · V2.0</div>
    </div>

    <div class="ribbon">
      Mạch thiết kế hệ thống: Clean Architecture tách lớp nghiêm ngặt &rarr; Lộ trình 8 tác tử tăng dần độ phức tạp thuật toán (Cấp 1 &rarr; Cấp 8) &rarr; Giao diện Desktop V2.0 &amp; Kiểm định Arena
    </div>

    <!-- Intro Philosophy (100% project design) -->
    <div class="panel-gray" style="padding:7px 10px;">
      <div class="sec-h">1. Triết lý thiết kế: Kiến trúc sạch (Clean Architecture) &amp; Phân tầng 8 Cấp độ Tác tử</div>
      <p>
        Hệ thống <b>101_TTNTNC</b> được xây dựng theo kiến trúc phân lớp độc lập: toàn bộ cấu hình đóng băng tại thư mục <span class="mono">configs/</span> (<i>Single Source of Truth</i>); môi trường bàn cờ bọc qua hợp đồng thống nhất <span class="mono">GameEnv / ChessEnv</span> (chỉ kế thừa bộ sinh nước đi hợp lệ &amp; kiểm tra luật FIDE từ <span class="mono">python-chess</span>, còn <b>100% lượng giá, bảng băm Zobrist, tìm kiếm, học sâu, học tăng cường, ETL, Arena và UI đều tự cài đặt</b>). Mọi tác tử từ <b>Cấp 1 đến Cấp 8</b> đều tuân thủ duy nhất một giao diện <span class="mono">BaseAgent.select_move(env, time_limit, max_workload)</span>, cho phép thay nóng tác tử giữa thi đấu giải, phân tích và mô phỏng tư duy trực quan.
      </p>
    </div>

    <!-- SVG Clean Architecture & 8-Level Progression -->
    <div class="svg-wrap" style="padding:6px;">
      <svg viewBox="0 0 700 228" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <marker id="arrDark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
          </marker>
          <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#2b6cb0"/>
          </marker>
        </defs>

        <!-- Top strip: Layered System Architecture -->
        <rect x="8" y="4" width="684" height="22" rx="5" fill="#e2ecf7" stroke="#93b4d8" stroke-width="0.9"/>
        <text x="20" y="18" fill="#1e3a5f" font-size="9.2" font-weight="800">KIẾN TRÚC PHÂN LỚP CLEAN ARCHITECTURE (chess_ai/)</text>
        <text x="680" y="18" fill="#2b6cb0" font-size="8.6" font-weight="700" text-anchor="end">configs/ (YAML) &rarr; core/ &rarr; search/ &amp; models/ &rarr; agents/ &rarr; arena/ &amp; ui/</text>

        <!-- Row 1: 5 Core Subsystems -->
        <rect x="8" y="34" width="124" height="72" rx="7" fill="#f8fafc" stroke="#64748b" stroke-width="1.2"/>
        <text x="70" y="48" text-anchor="middle" font-size="8.6" font-weight="800" fill="#1e3a5f">1. Cấu hình &amp; Lõi</text>
        <text x="70" y="59" text-anchor="middle" font-size="7.1" fill="#2b6cb0">configs/ · core/</text>
        <text x="16" y="72" font-size="7.0" fill="#334155">• GameEnv / ChessEnv</text>
        <text x="16" y="83" font-size="7.0" fill="#334155">• evaluate_board &amp; SEE</text>
        <text x="16" y="94" font-size="7.0" fill="#334155">• Zobrist 64b &amp; Tensor 18</text>

        <line x1="132" y1="70" x2="146" y2="70" stroke="#475569" stroke-width="1.3" marker-end="url(#arrDark)"/>

        <rect x="148" y="34" width="124" height="72" rx="7" fill="#f8fafc" stroke="#64748b" stroke-width="1.2"/>
        <text x="210" y="48" text-anchor="middle" font-size="8.6" font-weight="800" fill="#1e3a5f">2. Động cơ Tìm kiếm</text>
        <text x="210" y="59" text-anchor="middle" font-size="7.1" fill="#2b6cb0">chess_ai/search/</text>
        <text x="156" y="72" font-size="7.0" fill="#334155">• Alpha-Beta + PVS + TT</text>
        <text x="156" y="83" font-size="7.0" fill="#334155">• Quiescence + Ordering</text>
        <text x="156" y="94" font-size="7.0" fill="#334155">• MCTS UCT &amp; PUCT</text>

        <line x1="272" y1="70" x2="286" y2="70" stroke="#475569" stroke-width="1.3" marker-end="url(#arrDark)"/>

        <rect x="288" y="34" width="124" height="72" rx="7" fill="#f8fafc" stroke="#64748b" stroke-width="1.2"/>
        <text x="350" y="48" text-anchor="middle" font-size="8.6" font-weight="800" fill="#1e3a5f">3. Học máy &amp; ETL</text>
        <text x="350" y="59" text-anchor="middle" font-size="7.1" fill="#2b6cb0">etl/ · models/ · training/</text>
        <text x="296" y="72" font-size="7.0" fill="#334155">• Lichess Elite memmap</text>
        <text x="296" y="83" font-size="7.0" fill="#334155">• DualHeadResNet 4.66M</text>
        <text x="296" y="94" font-size="7.0" fill="#334155">• TD(λ) D4 &amp; Self-Play</text>

        <line x1="412" y1="70" x2="426" y2="70" stroke="#475569" stroke-width="1.3" marker-end="url(#arrDark)"/>

        <rect x="428" y="34" width="124" height="72" rx="7" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.4"/>
        <text x="490" y="48" text-anchor="middle" font-size="8.6" font-weight="800" fill="#1e3a8a">4. Tầng 8 Tác tử</text>
        <text x="490" y="59" text-anchor="middle" font-size="7.1" fill="#2563eb">chess_ai/agents/</text>
        <text x="436" y="72" font-size="7.0" fill="#1e293b">• Hợp đồng BaseAgent</text>
        <text x="436" y="83" font-size="7.0" fill="#1e293b">• Registry nạp động L1–L8</text>
        <text x="436" y="94" font-size="7.0" fill="#1e293b">• Ghi last_search_stats</text>

        <line x1="552" y1="70" x2="566" y2="70" stroke="#2b6cb0" stroke-width="1.3" marker-end="url(#arrBlue)"/>

        <rect x="568" y="34" width="124" height="72" rx="7" fill="#edf3fa" stroke="#3b5b84" stroke-width="1.4"/>
        <text x="630" y="48" text-anchor="middle" font-size="8.6" font-weight="800" fill="#1e3a5f">5. Kiểm định &amp; UI</text>
        <text x="630" y="59" text-anchor="middle" font-size="7.1" fill="#2b6cb0">arena/ · experiments/ · ui/</text>
        <text x="576" y="72" font-size="7.0" fill="#334155">• Round-Robin 4,200 ván</text>
        <text x="576" y="83" font-size="7.0" fill="#334155">• Ablation 1 &amp; 2 (WAC/L2)</text>
        <text x="576" y="94" font-size="7.0" font-weight="700" fill="#0f766e">• Desktop Pygame V2.0</text>

        <!-- Progression Strip Heading -->
        <line x1="70" y1="106" x2="70" y2="128" stroke="#64748b" stroke-width="1.1" stroke-dasharray="3,2" marker-end="url(#arrDark)"/>
        <line x1="210" y1="106" x2="210" y2="128" stroke="#64748b" stroke-width="1.1" stroke-dasharray="3,2" marker-end="url(#arrDark)"/>
        <line x1="350" y1="106" x2="350" y2="128" stroke="#64748b" stroke-width="1.1" stroke-dasharray="3,2" marker-end="url(#arrDark)"/>
        <line x1="490" y1="106" x2="490" y2="128" stroke="#2b6cb0" stroke-width="1.2" stroke-dasharray="3,2" marker-end="url(#arrBlue)"/>
        <line x1="630" y1="106" x2="630" y2="128" stroke="#475569" stroke-width="1.1" stroke-dasharray="3,2" marker-end="url(#arrDark)"/>

        <!-- Row 2: 5 Groups of our 8 Agents & Evolution -->
        <rect x="8" y="131" width="124" height="90" rx="7" fill="#f1f5f9" stroke="#475569" stroke-width="1.2"/>
        <text x="70" y="146" text-anchor="middle" font-size="8.2" font-weight="800" fill="#0f172a">NHÓM 1: L1 &amp; L2</text>
        <text x="16" y="160" font-size="7.2" fill="#1e293b">• <tspan font-weight="800">L1</tspan>: Random (1/N)</text>
        <text x="16" y="172" font-size="7.2" fill="#1e293b">• <tspan font-weight="800">L2</tspan>: Phễu 6 Tiers</text>
        <text x="16" y="184" font-size="7.0" fill="#475569">  Static + Center − SEE</text>
        <text x="16" y="196" font-size="7.0" fill="#475569">  + Phát hiện xung đột</text>
        <text x="16" y="212" font-size="7.0" font-weight="700" fill="#1d4ed8">L2: 57.33% · Elo 1301</text>

        <rect x="148" y="131" width="124" height="90" rx="7" fill="#f1f5f9" stroke="#475569" stroke-width="1.2"/>
        <text x="210" y="146" text-anchor="middle" font-size="8.2" font-weight="800" fill="#0f172a">NHÓM 2: L3 &amp; L4</text>
        <text x="156" y="160" font-size="7.2" fill="#1e293b">• <tspan font-weight="800">L3</tspan>: ID α-β + PVS</text>
        <text x="156" y="172" font-size="7.0" fill="#475569">  TT 16MB + Quiescence</text>
        <text x="156" y="185" font-size="7.2" fill="#1e293b">• <tspan font-weight="800">L4</tspan>: Vanilla MCTS</text>
        <text x="156" y="197" font-size="7.0" fill="#475569">  UCB1 + Rollout 60p</text>
        <text x="156" y="212" font-size="7.0" font-weight="700" fill="#15803d">L3 #1: 92.04% · Elo 1699</text>

        <rect x="288" y="131" width="124" height="90" rx="7" fill="#f1f5f9" stroke="#475569" stroke-width="1.2"/>
        <text x="350" y="146" text-anchor="middle" font-size="8.2" font-weight="800" fill="#0f172a">NHÓM 3: L5 &amp; L6</text>
        <text x="296" y="160" font-size="7.2" fill="#1e293b">• <tspan font-weight="800">L5</tspan>: DualHeadResNet</text>
        <text x="296" y="172" font-size="7.0" fill="#475569">  1M mẫu Lichess, 0-ply</text>
        <text x="296" y="185" font-size="7.2" fill="#1e293b">• <tspan font-weight="800">L6</tspan>: RL Cờ tàn D4</text>
        <text x="296" y="197" font-size="7.0" fill="#475569">  TD(λ) vs REINFORCE</text>
        <text x="296" y="212" font-size="7.0" font-weight="700" fill="#1d4ed8">L6 KQK 100% · KRK 98%</text>

        <rect x="428" y="131" width="124" height="90" rx="7" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.5"/>
        <text x="490" y="146" text-anchor="middle" font-size="8.2" font-weight="800" fill="#1e3a8a">NHÓM 4: CẤP 7 &amp; 8</text>
        <text x="436" y="160" font-size="7.2" fill="#1e293b">• <tspan font-weight="800">L7</tspan>: Guided PUCT</text>
        <text x="436" y="172" font-size="7.0" fill="#334155">  ResNet + FPU + Cache</text>
        <text x="436" y="185" font-size="7.2" fill="#1e293b">• <tspan font-weight="800">L8</tspan>: Self-Play Loop</text>
        <text x="436" y="197" font-size="7.0" fill="#334155">  Dirichlet + Gating ≥55%</text>
        <text x="436" y="212" font-size="7.0" font-weight="700" fill="#1d4ed8">L7/L8 #2: 72.3% · Elo 1459</text>

        <rect x="568" y="131" width="124" height="90" rx="7" fill="#f8fafc" stroke="#64748b" stroke-width="1.2"/>
        <text x="630" y="146" text-anchor="middle" font-size="8.2" font-weight="800" fill="#0f172a">GIẢI THÍCH &amp; UI V2</text>
        <text x="576" y="160" font-size="7.1" fill="#334155">• Tab Play &amp; Replay</text>
        <text x="576" y="172" font-size="7.1" fill="#334155">• Tab Analysis + Hội đồng</text>
        <text x="576" y="184" font-size="7.1" fill="#334155">• Mô phỏng tư duy L1–L8</text>
        <text x="576" y="196" font-size="7.1" fill="#334155">• 8/8 biểu đồ Dark Theme</text>
        <text x="576" y="212" font-size="7.0" font-weight="700" fill="#15803d">Single Source of Truth</text>
      </svg>
    </div>

    <!-- Master Comparison Table of all 8 agents -->
    <div class="panel-white" style="flex:1;">
      <div class="sec-h">2. Bảng tổng hợp 8 Cấp độ Tác tử trong Hệ thống 101_TTNTNC</div>
      <table>
        <thead>
          <tr>
            <th style="width:9%;">Cấp độ</th>
            <th style="width:20%;">Tên Tác tử &amp; File lõi</th>
            <th style="width:23%;">Nguồn tri thức &amp; Biểu diễn</th>
            <th style="width:23%;">Bộ tìm kiếm / Ra quyết định</th>
            <th style="width:12%;" class="num">Điểm RR 7×7</th>
            <th style="width:13%;" class="num">Elo · Trễ TB</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><b>Cấp 1</b></td>
            <td><b>Level1_Random</b><br/><span class="mono">level1_random.py</span></td>
            <td>Chỉ dùng danh sách nước hợp lệ (0 tri thức cờ)</td>
            <td>Lấy mẫu đồng đều <i>P</i> = 1/<i>N</i>, 0-ply</td>
            <td class="num">5.33%</td>
            <td class="num">635.4 · 0.1ms</td>
          </tr>
          <tr>
            <td><b>Cấp 2</b></td>
            <td><b>Level2_Heuristic</b><br/><span class="mono">level2_heuristic.py</span></td>
            <td>Phễu 6 Tiers, PST Michniewski, SEE, Center</td>
            <td>Quét 1-ply + lọc quân treo &amp; xung đột luật</td>
            <td class="num">57.33%</td>
            <td class="num">1300.7 · 28.9ms</td>
          </tr>
          <tr>
            <td><b>Cấp 3</b></td>
            <td><b>Level3_AlphaBeta</b><br/><span class="mono">alphabeta.py</span></td>
            <td>Hàm lượng giá tĩnh + Zobrist 64-bit TT (16MB)</td>
            <td>ID Negamax α-β + PVS + Aspiration + QS</td>
            <td class="num"><b>92.04%</b></td>
            <td class="num"><b>1698.9</b> · 528ms</td>
          </tr>
          <tr>
            <td><b>Cấp 4</b></td>
            <td><b>Level4_MCTS_UCT</b><br/><span class="mono">mcts_uct.py</span></td>
            <td>Rollout cắt ngưỡng 60 plies (70% SEE) + tanh</td>
            <td>Vanilla MCTS UCB1 + Subtree Reuse Zobrist</td>
            <td class="num">18.92%</td>
            <td class="num">840.8 · 898ms</td>
          </tr>
          <tr>
            <td><b>Cấp 5</b></td>
            <td><b>Level5_Supervised</b><br/><span class="mono">dual_resnet.py</span></td>
            <td>1M mẫu Lichess Elite (Elo &ge; 2100), Tensor 18×8×8</td>
            <td>DualHeadResNet (<b>4.66M</b> params), 0-ply argmax</td>
            <td class="num">31.87%</td>
            <td class="num">1007.1 · <b>8.4ms</b></td>
          </tr>
          <tr>
            <td><b>Cấp 6</b></td>
            <td><b>Level6_RL_KRK</b><br/><span class="mono">train_rl_krk.py</span></td>
            <td>Đối xứng D4 nén ~35K trạng thái cờ tàn 3 quân</td>
            <td>Afterstate TD(λ) + Batch REINFORCE (18 feat)</td>
            <td class="num"><i>Tàn cuộc</i></td>
            <td class="num">KQK 100%·KRK 98%</td>
          </tr>
          <tr>
            <td><b>Cấp 7</b></td>
            <td><b>Level7_GuidedMCTS</b><br/><span class="mono">mcts_puct.py</span></td>
            <td>Tái dùng mạng DualHeadResNet L5 cho Prior P &amp; V</td>
            <td>PUCT + FPU 0.2 + Zobrist Cache + Batched VL</td>
            <td class="num"><b>72.29%</b></td>
            <td class="num"><b>1459.0</b> · 766ms</td>
          </tr>
          <tr>
            <td><b>Cấp 8</b></td>
            <td><b>Level8_AlphaZero</b><br/><span class="mono">selfplay.py</span></td>
            <td>Warm-start L5 + tự chơi Dirichlet + Buffer 12.5K</td>
            <td>Self-Play PUCT + Checkpoint Arena Gating &ge;55%</td>
            <td class="num"><b>72.21%</b></td>
            <td class="num"><b>1458.1</b> · 699ms</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="kpi-row">
      <div class="kpi-card"><div class="kpi-val">8 Cấp</div><div class="kpi-lbl">Tác tử chuẩn BaseAgent (L1–L8)</div></div>
      <div class="kpi-card"><div class="kpi-val">4.66M</div><div class="kpi-lbl">Tham số DualHeadResNet (6 Blocks)</div></div>
      <div class="kpi-card"><div class="kpi-val">4,200</div><div class="kpi-lbl">Ván Round-Robin 7×7 (50 khai cuộc)</div></div>
      <div class="kpi-card"><div class="kpi-val">54/54</div><div class="kpi-lbl">Kiểm thử Pytest tự động đạt 100%</div></div>
    </div>
  </div>
  <div class="page-footer">
    <span>Dự án 101_TTNTNC — Kiến trúc Tổng thể Hệ thống Game AI Cờ vua Đa cấp độ (8×8 FIDE)</span>
    <span>Trang 1 / 8</span>
  </div>
</div>
"""


def page_2_classical_l1_l2() -> str:
    return r"""
<div class="page">
  <div class="sheet-frame">
    <div class="header-row">
      <div>
        <div class="title-main">TẦNG CỔ ĐIỂN: RANDOM &amp; HEURISTIC 6 TẦNG LUẬT</div>
        <div class="title-sub">Mốc đối chứng sàn (Cấp 1) và Hệ thống luật ưu tiên phân tầng kèm SEE &amp; phát hiện xung đột (Cấp 2)</div>
      </div>
      <div class="badge-pill">CỔ ĐIỂN · CẤP 1 &amp; CẤP 2</div>
    </div>

    <div class="ribbon">
      Đọc từ trên xuống: Tập nước hợp lệ &rarr; [Cấp 1: Rút thăm đều 1/N] | [Cấp 2: Quét Phễu 6 Tầng T1&rarr;T6 &rarr; Tính Static + Center &minus; SEE &rarr; Phát hiện Xung đột &rarr; Chốt nước]
    </div>

    <div class="two-col">
      <!-- LEFT: Architecture Flow SVG -->
      <div class="col-left">
        <div class="svg-wrap" style="flex:1; display:flex; align-items:center;">
          <svg viewBox="0 0 410 560" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <marker id="a2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
              </marker>
            </defs>

            <!-- LEVEL 1 BLOCK -->
            <rect x="8" y="6" width="394" height="90" rx="9" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.2"/>
            <rect x="16" y="13" width="128" height="18" rx="4" fill="#3b5b84"/>
            <text x="80" y="25" text-anchor="middle" fill="#fff" font-size="8.2" font-weight="800">CẤP 1 · RANDOM BASELINE</text>
            <text x="152" y="25" font-size="7.8" fill="#475569" font-weight="600">chess_ai/agents/level1_random.py</text>

            <rect x="18" y="39" width="102" height="44" rx="6" fill="#fff" stroke="#94a3b8"/>
            <text x="69" y="57" text-anchor="middle" font-size="8.2" font-weight="700" fill="#1e3a5f">Bàn cờ FIDE s</text>
            <text x="69" y="71" text-anchor="middle" font-size="7.2" fill="#475569">N = |legal_moves|</text>

            <line x1="120" y1="61" x2="148" y2="61" stroke="#475569" stroke-width="1.3" marker-end="url(#a2)"/>

            <rect x="150" y="39" width="126" height="44" rx="6" fill="#e8f0fa" stroke="#3b5b84" stroke-width="1.3"/>
            <text x="213" y="56" text-anchor="middle" font-size="8.2" font-weight="800" fill="#1e3a5f">Uniform Sampling</text>
            <text x="213" y="71" text-anchor="middle" font-size="7.4" fill="#2b6cb0" font-weight="600">P(a) = 1 / N (không Eval)</text>

            <line x1="276" y1="61" x2="302" y2="61" stroke="#475569" stroke-width="1.3" marker-end="url(#a2)"/>

            <rect x="304" y="39" width="88" height="44" rx="6" fill="#ecfdf5" stroke="#16a34a" stroke-width="1.2"/>
            <text x="348" y="56" text-anchor="middle" font-size="8.2" font-weight="800" fill="#14532d">Nước a*</text>
            <text x="348" y="71" text-anchor="middle" font-size="7.1" fill="#166534">Elo 635 · 0.1ms</text>

            <!-- LEVEL 2 FUNNEL BLOCK -->
            <rect x="8" y="108" width="394" height="446" rx="9" fill="#ffffff" stroke="#94a3b8" stroke-width="1.3"/>
            <rect x="16" y="116" width="186" height="19" rx="4" fill="#3b5b84"/>
            <text x="109" y="129" text-anchor="middle" fill="#fff" font-size="8.3" font-weight="800">CẤP 2 · PHỄU 6 TẦNG LUẬT HEURISTIC</text>
            <text x="210" y="129" font-size="7.6" fill="#475569" font-weight="600">level2_heuristic.py (1-ply)</text>

            <!-- Input box -->
            <rect x="115" y="143" width="180" height="28" rx="6" fill="#f1f6fc" stroke="#64748b" stroke-width="1.1"/>
            <text x="205" y="160" text-anchor="middle" font-size="8.2" font-weight="700" fill="#1e3a5f">Duyệt toàn bộ N nước đi hợp lệ (1-ply)</text>
            <line x1="205" y1="171" x2="205" y2="186" stroke="#475569" stroke-width="1.3" marker-end="url(#a2)"/>

            <!-- 6 Tiers Funnel -->
            <rect x="22" y="189" width="234" height="36" rx="6" fill="#e6f6ee" stroke="#15803d" stroke-width="1.4"/>
            <text x="32" y="204" font-size="8.3" font-weight="800" fill="#14532d">TIER 1 · RULE_T1_MATE_IN_1</text>
            <text x="32" y="217" font-size="7.2" fill="#166534">Chiếu hết ngay trong 1 nước &rarr; Trả về tức thì!</text>

            <rect x="30" y="232" width="226" height="38" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.3"/>
            <text x="40" y="247" font-size="8.2" font-weight="800" fill="#1e3a8a">TIER 2 · SAFE PROMO &amp; WINNING SEE</text>
            <text x="40" y="261" font-size="7.1" fill="#334155">Phong Hậu an toàn hoặc ăn quân lời ròng (SEE &gt; 0)</text>

            <rect x="38" y="277" width="218" height="44" rx="6" fill="#f8fafc" stroke="#64748b" stroke-width="1.2"/>
            <text x="48" y="292" font-size="8.2" font-weight="800" fill="#1e3a5f">TIER 3 · POSITIONAL &amp; SAFE CHECK</text>
            <text x="48" y="304" font-size="7.0" fill="#334155">evaluate_board + Center(d4,d5,e4,e5)</text>
            <text x="48" y="315" font-size="7.0" fill="#334155">&minus; 0.90 × SEE_Threat + SafeCheck(+30cp)</text>

            <rect x="46" y="328" width="210" height="34" rx="6" fill="#fefce8" stroke="#ca8a04" stroke-width="1.1"/>
            <text x="56" y="343" font-size="8.0" font-weight="800" fill="#854d0e">TIER 4 · AVOID REPETITION (2/3×)</text>
            <text x="56" y="355" font-size="7.0" fill="#713f12">Phạt &minus;180cp nếu lặp thế cờ khi đang ưu thế</text>

            <rect x="54" y="369" width="202" height="34" rx="6" fill="#fff7ed" stroke="#ea580c" stroke-width="1.1"/>
            <text x="64" y="384" font-size="8.0" font-weight="800" fill="#9a3412">TIER 5 · AVOID STALEMATE</text>
            <text x="64" y="396" font-size="7.0" fill="#7c2d12">Phạt &minus;5000cp nếu hòa Pat khi ưu thế &ge; +100cp</text>

            <rect x="62" y="410" width="194" height="34" rx="6" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
            <text x="72" y="425" font-size="8.0" font-weight="800" fill="#991b1b">TIER 6 · AVOID MATE-IN-1</text>
            <text x="72" y="437" font-size="7.0" fill="#7f1d1d">Phạt &minus;19900cp nếu để đối thủ chiếu hết</text>

            <!-- Right Soft Slate-Blue Callout Circle -->
            <circle cx="332" cy="264" r="60" fill="#eaf1f8" stroke="#3b5b84" stroke-width="1.5"/>
            <text x="332" y="226" text-anchor="middle" font-size="7.8" font-weight="800" fill="#1e3a5f">HÀM LƯỢNG GIÁ</text>
            <text x="332" y="236" text-anchor="middle" font-size="7.4" font-weight="700" fill="#2b6cb0">evaluate_board()</text>
            <text x="332" y="250" text-anchor="middle" font-size="6.8" fill="#334155">• Material (P100..Q900)</text>
            <text x="332" y="261" text-anchor="middle" font-size="6.8" fill="#334155">• PST Michniewski</text>
            <text x="332" y="272" text-anchor="middle" font-size="6.8" fill="#334155">• King Safety &amp; Mobility</text>
            <text x="332" y="283" text-anchor="middle" font-size="6.8" fill="#334155">• Cấu trúc Tốt &amp; Cặp Tượng</text>
            <text x="332" y="294" text-anchor="middle" font-size="6.8" fill="#334155">• Xe cột mở / nửa mở</text>
            <text x="332" y="307" text-anchor="middle" font-size="6.8" font-weight="700" fill="#0f766e">• SEE Capture (quân treo)</text>
            <line x1="256" y1="298" x2="276" y2="282" stroke="#475569" stroke-width="1.2" stroke-dasharray="3,2"/>

            <!-- Conflict Detector Box -->
            <rect x="270" y="346" width="122" height="98" rx="8" fill="#fffaf5" stroke="#ea580c" stroke-width="1.2" stroke-dasharray="4,2"/>
            <text x="331" y="362" text-anchor="middle" font-size="7.8" font-weight="800" fill="#9a3412">XUNG ĐỘT LUẬT</text>
            <text x="331" y="373" text-anchor="middle" font-size="6.9" fill="#475569">(Rule Conflicts)</text>
            <text x="278" y="388" font-size="6.9" fill="#1e293b">Tín hiệu TỐT:</text>
            <text x="278" y="398" font-size="6.7" fill="#15803d">• IMPROVES_POS / CHECK</text>
            <text x="278" y="411" font-size="6.9" fill="#1e293b">vs Cảnh báo XẤU:</text>
            <text x="278" y="421" font-size="6.7" fill="#dc2626">• LEAVES_PIECE_HANGING</text>
            <text x="278" y="432" font-size="6.7" fill="#dc2626">• ALLOWS_MATE / REP</text>

            <!-- Final decision arrow -->
            <line x1="160" y1="444" x2="160" y2="465" stroke="#475569" stroke-width="1.3" marker-end="url(#a2)"/>
            <rect x="22" y="468" width="368" height="72" rx="8" fill="#edf3fa" stroke="#3b5b84" stroke-width="1.4"/>
            <text x="206" y="485" text-anchor="middle" font-size="8.6" font-weight="800" fill="#1e3a5f">QUYẾT ĐỊNH NƯỚC ĐI CẤP 2 (LEXICOGRAPHIC PRIORITY)</text>
            <text x="206" y="502" text-anchor="middle" font-size="8.0" fill="#0f766e" font-weight="800">a* = argmin Tier(a) &nbsp;&rarr;&nbsp; nếu cùng Tier: argmax Score(a)</text>
            <text x="206" y="518" text-anchor="middle" font-size="7.2" fill="#334155">VD thực tế: Be3 (Tier 3) Static +36cp + Center +8cp &minus; SEE 0cp = +44cp (Thắng L1 &gt; 98%)</text>
            <text x="206" y="531" text-anchor="middle" font-size="7.1" font-weight="700" fill="#2b6cb0">Round-Robin 7×7: 57.33% · Elo 1300.7 · Nhanh gấp 18× Alpha-Beta (28.9ms/nước)</text>
          </svg>
        </div>
      </div>

      <!-- RIGHT: Formulas & Analysis -->
      <div class="col-right">
        <div class="panel-gray" style="flex:1; display:flex; flex-direction:column; gap:6px;">
          <div class="sec-h">Thiết kế Toán học &amp; Phân tích Hành vi</div>

          <div class="sub-h">1. Mốc đối chứng sàn (Cấp 1 — Random)</div>
          <p>Không sử dụng hàm lượng giá, không xây cây, chỉ lấy mẫu đều trên tập nước hợp lệ từ <span class="mono">ChessEnv.legal_actions()</span>:</p>
          <div class="formula-box">P(a | s) = 1 / |A(s)| &nbsp;&nbsp; (TB ~ 1 / 35 ≈ 2.86%)</div>
          <p>Đóng vai trò kiểm chuẩn sàn (<i>Lower Bound</i>): mọi tác tử từ Cấp 2 trở lên phải thắng áp đảo (&gt;90%) trước Cấp 1 và tái lập chính xác nhờ seed cố định.</p>

          <div class="sub-h">2. Công thức lượng giá 1-ply của Cấp 2</div>
          <p>Với mỗi nước đi hợp lệ <i>a</i> dẫn tới trạng thái <i>s'</i>, Cấp 2 tổng hợp điểm thế trận tĩnh, kiểm soát 4 ô trung tâm và phạt quân treo theo <b>Static Exchange Evaluation (SEE)</b>:</p>
          <div class="formula-box">Score(s, a) = Eval(s') + w<sub>c</sub>·Center(s') &minus; w<sub>see</sub>·Threat<sub>SEE</sub>(s') + B<sub>chk</sub></div>
          <ul>
            <li><b>Trọng số vật chất:</b> Tốt = 100, Mã = 320, Tượng = 330, Xe = 500, Hậu = 900, Vua = 20000 cp.</li>
            <li><b>Siêu tham số (<span class="mono">search_params.yaml</span>):</b> <span class="mono">w_c = 8.0</span>, <span class="mono">w_see = 0.90</span>, <span class="mono">B_chk = +30cp</span> (nếu chiếu an toàn).</li>
            <li><b>Lọc quân treo bằng <span class="mono">see_capture()</span>:</b> Mô phỏng chuỗi ăn-ăn lại trên ô đích để loại bỏ bẫy ăn quân lỗ (VD: dùng Hậu ăn Tốt đang có quân bảo vệ).</li>
          </ul>

          <div class="sub-h">3. Vì sao Cấp 2 đạt hạng #4/7 &amp; hạn chế dẫn sang Cấp 3?</div>
          <p>Trong giải Round-Robin 4,200 ván, <b>Cấp 2 đạt 57.33% (Elo 1300.7)</b> — xếp trên cả <b>Cấp 5 ResNet (31.87%)</b> và <b>Cấp 4 UCT (18.92%)</b>:</p>
          <ul>
            <li><b>Điểm mạnh:</b> Có "lá chắn chiến thuật 1-ply" chặt chẽ (không bỏ lỡ Mate-in-1 ở T1 và tránh treo quân trực tiếp qua SEE) với tốc độ cực nhanh (<b>28.9 ms/nước</b>).</li>
            <li><b>Điểm nghẽn cần nâng cấp:</b> Do chỉ nhìn đúng 1 nửa nước đi (<i>Horizon 1-ply</i>), Cấp 2 mù hoàn toàn trước đòn phối hợp 2–3 nước &rarr; đặt bài toán trực tiếp cho <b>Cấp 3 Alpha-Beta</b>.</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="bottom-strip">
      <div class="bottom-col">
        <div class="sub-h" style="margin-top:0;">...và cuối cùng quyết định nước cờ</div>
        <p>Tác tử lưu toàn bộ nhật ký <span class="mono">selected_tier</span>, <span class="mono">selected_rule</span> và <span class="mono">conflict_examples</span> vào <span class="mono">last_search_stats</span> để truy vết minh bạch.</p>
      </div>
      <div class="bottom-col mid">
        <div class="sub-h" style="margin-top:0;">Trực quan hóa trong Desktop UI V2</div>
        <p>Chế độ <b>Mô phỏng tư duy AI</b> hiển thị trực tiếp phễu 6 thẻ <span class="mono">T1&rarr;T6</span>, bảng phân rã <span class="mono">Static / Center / SEE</span> và khung liệt kê từng cặp xung đột luật đã phát hiện.</p>
      </div>
      <div class="bottom-col">
        <div class="sub-h" style="margin-top:0;">Điểm lưu ý cấu hình</div>
        <p>Toàn bộ hằng số vật chất, PST và ngưỡng phạt nằm tách rời trong <span class="mono">configs/search_params.yaml</span> (mục <span class="mono">evaluation</span> &amp; <span class="mono">heuristic_level2</span>).</p>
      </div>
    </div>
  </div>
  <div class="page-footer">
    <span>Dự án 101_TTNTNC — Kiến trúc Tầng Cổ điển: Cấp 1 (Random) &amp; Cấp 2 (Heuristic 6-Tier)</span>
    <span>Trang 2 / 8</span>
  </div>
</div>
"""


def page_3_level3_alphabeta() -> str:
    return r"""
<div class="page">
  <div class="sheet-frame">
    <div class="header-row">
      <div>
        <div class="title-main">TÌM KIẾM ĐỐI KHÁNG ALPHA-BETA &amp; QUIESCENCE</div>
        <div class="title-sub">Bước tiến Cấp 3 (Quán quân toàn giải · Elo 1698.9): mở rộng cây đối kháng, cắt tỉa 96.2% nhánh thừa và xóa mù chân trời</div>
      </div>
      <div class="badge-pill">TÌM KIẾM CỔ ĐIỂN · CẤP 3</div>
    </div>

    <div class="ribbon">
      Nâng cấp từ Cấp 2: Iterative Deepening (d=1..20) &rarr; Aspiration Window &rarr; Zobrist TT 16MB &rarr; Move Ordering 4 tầng &rarr; PVS α-β Cutoff &rarr; Quiescence Search (d=0)
    </div>

    <div class="two-col">
      <!-- LEFT: Full Alpha-Beta Tree & Pipeline SVG -->
      <div class="col-left">
        <div class="svg-wrap" style="flex:1;">
          <svg viewBox="0 0 415 555" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <marker id="a3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
              </marker>
            </defs>

            <!-- Step 1: Iterative Deepening + Aspiration -->
            <rect x="10" y="8" width="395" height="58" rx="8" fill="#edf3fa" stroke="#3b5b84" stroke-width="1.3"/>
            <text x="22" y="25" fill="#1e3a5f" font-size="8.4" font-weight="800">1. ITERATIVE DEEPENING (d = 1 &rarr; 2 &rarr; ... &rarr; d_max) + ASPIRATION WINDOWS</text>
            <text x="22" y="40" fill="#334155" font-size="7.4">• Kiểm tra ngân sách time_limit / max_nodes định kỳ mỗi 256 nút (Cooperative Timeout).</text>
            <text x="22" y="53" fill="#2b6cb0" font-size="7.4" font-weight="600">• Từ d &ge; 3 thu hẹp cửa sổ [v_prev &minus; 50, v_prev + 50]; tự nới rộng gấp đôi (×2) nếu fail-high/low.</text>

            <line x1="207" y1="66" x2="207" y2="82" stroke="#475569" stroke-width="1.3" marker-end="url(#a3)"/>

            <!-- Step 2: TT + Move Ordering -->
            <rect x="10" y="84" width="188" height="72" rx="7" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.1"/>
            <text x="104" y="100" text-anchor="middle" font-size="8.1" font-weight="800" fill="#1e3a5f">2A. ZOBRIST TT (64-bit, 16MB)</text>
            <text x="18" y="114" font-size="7.1" fill="#334155">• Khóa băm Zobrist tránh duyệt lại thế cờ trùng.</text>
            <text x="18" y="126" font-size="7.1" fill="#334155">• Lưu (depth, score, flag, best_move).</text>
            <text x="18" y="138" font-size="7.1" fill="#2b6cb0">• Flag: EXACT / LOWERBOUND / UPPERBOUND</text>
            <text x="18" y="149" font-size="6.9" fill="#64748b">• Tái sử dụng cả ván, xóa sạch khi reset().</text>

            <rect x="210" y="84" width="195" height="72" rx="7" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.1"/>
            <text x="307" y="100" text-anchor="middle" font-size="8.1" font-weight="800" fill="#1e3a5f">2B. MOVE ORDERING (4 TẦNG)</text>
            <text x="218" y="114" font-size="7.1" fill="#15803d" font-weight="700">1. PV-Move (từ TT / độ sâu trước)</text>
            <text x="218" y="126" font-size="7.1" fill="#334155">2. Captures xếp theo MVV-LVA</text>
            <text x="218" y="138" font-size="7.1" fill="#334155">3. Killer Moves (2 slots / ply)</text>
            <text x="218" y="149" font-size="7.1" fill="#334155">4. History Heuristic (tích lũy d²)</text>

            <line x1="207" y1="156" x2="207" y2="173" stroke="#475569" stroke-width="1.3" marker-end="url(#a3)"/>

            <!-- Step 3: Alpha-Beta Search Tree -->
            <rect x="10" y="175" width="395" height="238" rx="9" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
            <text x="22" y="191" font-size="8.3" font-weight="800" fill="#1e3a5f">3. CÂY TÌM KIẾM NEGAMAX ALPHA-BETA + PVS (MINH HỌA CẮT TỈA)</text>

            <!-- ROOT -->
            <rect x="147" y="200" width="120" height="26" rx="6" fill="#3b5b84"/>
            <text x="207" y="216" text-anchor="middle" font-size="8.2" font-weight="800" fill="#ffffff">ROOT (MAX · Trắng)</text>

            <!-- Bezier branches -->
            <path d="M 207 226 Q 76 244 76 266" fill="none" stroke="#16a34a" stroke-width="2.6"/>
            <path d="M 207 226 Q 207 246 207 266" fill="none" stroke="#dc2626" stroke-width="1.5"/>
            <path d="M 207 226 Q 338 244 338 266" fill="none" stroke="#dc2626" stroke-width="1.5"/>

            <!-- Red X cutoff slashes -->
            <line x1="201" y1="242" x2="213" y2="254" stroke="#dc2626" stroke-width="2.2"/>
            <line x1="213" y1="242" x2="201" y2="254" stroke="#dc2626" stroke-width="2.2"/>
            <line x1="286" y1="238" x2="298" y2="250" stroke="#dc2626" stroke-width="2.2"/>
            <line x1="298" y1="238" x2="286" y2="250" stroke="#dc2626" stroke-width="2.2"/>

            <!-- Node 1: PV -->
            <rect x="22" y="266" width="108" height="40" rx="6" fill="#ecfdf5" stroke="#16a34a" stroke-width="1.8"/>
            <text x="30" y="281" font-size="8.5" font-weight="800" fill="#15803d">Bg5</text>
            <text x="104" y="281" font-size="7.2" font-weight="800" fill="#15803d">PV</text>
            <text x="30" y="295" font-size="7.8" font-weight="700" fill="#0f172a">Eval = +0.34</text>
            <text x="30" y="303" font-size="6.4" fill="#166534">Full window (-β, -α)</text>

            <!-- Node 2: CUT -->
            <rect x="153" y="266" width="108" height="40" rx="6" fill="#fef2f2" stroke="#dc2626" stroke-width="1.3"/>
            <text x="161" y="281" font-size="8.5" font-weight="800" fill="#b91c1c">Nxe5</text>
            <text x="233" y="281" font-size="7.2" font-weight="800" fill="#dc2626">CUT</text>
            <text x="161" y="295" font-size="7.8" font-weight="700" fill="#7f1d1d">&le; +0.34</text>
            <text x="161" y="303" font-size="6.4" fill="#991b1b">PVS probe (-α-1, -α)</text>

            <!-- Node 3: CUT -->
            <rect x="284" y="266" width="108" height="40" rx="6" fill="#fef2f2" stroke="#dc2626" stroke-width="1.3"/>
            <text x="292" y="281" font-size="8.5" font-weight="800" fill="#b91c1c">Bxf7+</text>
            <text x="364" y="281" font-size="7.2" font-weight="800" fill="#dc2626">CUT</text>
            <text x="292" y="295" font-size="7.8" font-weight="700" fill="#7f1d1d">&le; +0.34</text>
            <text x="292" y="303" font-size="6.4" fill="#991b1b">Fail-low bị cắt tỉa</text>

            <!-- Children under PV -->
            <line x1="76" y1="306" x2="76" y2="322" stroke="#16a34a" stroke-width="1.3"/>
            <rect x="28" y="322" width="96" height="20" rx="4" fill="#f8fafc" stroke="#475569"/>
            <text x="76" y="335" text-anchor="middle" font-size="7.3" font-weight="700" fill="#0f172a">h6 &nbsp; +0.34 (PV2)</text>
            <rect x="28" y="346" width="96" height="20" rx="4" fill="#f8fafc" stroke="#94a3b8"/>
            <text x="76" y="359" text-anchor="middle" font-size="7.2" fill="#475569">Be6 &nbsp; +0.52</text>
            <rect x="28" y="370" width="96" height="20" rx="4" fill="#f8fafc" stroke="#94a3b8"/>
            <text x="76" y="383" text-anchor="middle" font-size="7.2" fill="#475569">Re8 &nbsp; +0.41</text>

            <!-- Children under CUT nodes -->
            <line x1="207" y1="306" x2="207" y2="322" stroke="#dc2626" stroke-width="1.2"/>
            <rect x="159" y="322" width="96" height="22" rx="4" fill="#fee2e2" stroke="#dc2626"/>
            <text x="207" y="336" text-anchor="middle" font-size="7.3" font-weight="700" fill="#991b1b">dxe5 (Bác bỏ!)</text>
            <rect x="159" y="349" width="96" height="22" rx="4" fill="#fef2f2" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="3,2"/>
            <text x="207" y="363" text-anchor="middle" font-size="7.3" font-weight="800" fill="#b91c1c">+34 nhánh SKIP</text>

            <line x1="338" y1="306" x2="338" y2="322" stroke="#dc2626" stroke-width="1.2"/>
            <rect x="290" y="322" width="96" height="22" rx="4" fill="#fee2e2" stroke="#dc2626"/>
            <text x="338" y="336" text-anchor="middle" font-size="7.3" font-weight="700" fill="#991b1b">Rxf7 (Bác bỏ!)</text>
            <rect x="290" y="349" width="96" height="22" rx="4" fill="#fef2f2" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="3,2"/>
            <text x="338" y="363" text-anchor="middle" font-size="7.3" font-weight="800" fill="#b91c1c">+2 nhánh SKIP</text>

            <text x="207" y="404" text-anchor="middle" font-size="7.1" fill="#475569">Khi đối thủ tìm được 1 đòn bác bỏ khiến điểm &le; α, Beta Cutoff dừng ngay vòng lặp các biến còn lại!</text>

            <line x1="207" y1="413" x2="207" y2="429" stroke="#475569" stroke-width="1.3" marker-end="url(#a3)"/>

            <!-- Step 4: Quiescence Search -->
            <rect x="10" y="431" width="395" height="116" rx="8" fill="#f1f6fc" stroke="#94a3b8" stroke-width="1.2"/>
            <text x="22" y="448" font-size="8.4" font-weight="800" fill="#1e3a5f">4. QUIESCENCE SEARCH (TẠI NÚT LÁ d = 0) — PHÁ VỠ HORIZON EFFECT</text>
            <rect x="22" y="456" width="114" height="42" rx="6" fill="#fff" stroke="#94a3b8"/>
            <text x="79" y="472" text-anchor="middle" font-size="7.6" font-weight="800" fill="#1e3a5f">Stand-Pat Score</text>
            <text x="79" y="485" text-anchor="middle" font-size="6.9" fill="#475569">eval = evaluate_board()</text>
            <text x="79" y="494" text-anchor="middle" font-size="6.7" fill="#2b6cb0">if eval &ge; β: return β</text>

            <line x1="136" y1="477" x2="152" y2="477" stroke="#475569" stroke-width="1.2" marker-end="url(#a3)"/>

            <rect x="154" y="456" width="116" height="42" rx="6" fill="#fff" stroke="#94a3b8"/>
            <text x="212" y="472" text-anchor="middle" font-size="7.6" font-weight="800" fill="#1e3a5f">Chỉ mở rộng ổn định</text>
            <text x="212" y="485" text-anchor="middle" font-size="6.9" fill="#475569">Captures &amp; Thoát chiếu</text>
            <text x="212" y="494" text-anchor="middle" font-size="6.7" fill="#dc2626">Tối đa max_plies = 8</text>

            <line x1="270" y1="477" x2="286" y2="477" stroke="#475569" stroke-width="1.2" marker-end="url(#a3)"/>

            <rect x="288" y="456" width="106" height="42" rx="6" fill="#e6f6ee" stroke="#15803d" stroke-width="1.2"/>
            <text x="341" y="472" text-anchor="middle" font-size="7.6" font-weight="800" fill="#14532d">Delta &amp; SEE Prune</text>
            <text x="341" y="485" text-anchor="middle" font-size="6.8" fill="#334155">Bỏ bắt quân lỗ SEE &lt; 0</text>
            <text x="341" y="494" text-anchor="middle" font-size="6.8" fill="#0f766e">hoặc +Delta &lt; α</text>

            <text x="22" y="516" font-size="6.85" fill="#1e293b" font-weight="700">Ablation 1 (WAC-50): Quiescence kéo độ chính xác chiến thuật 50% &rarr; 72% (d=3) &amp; 86% (d=4)!</text>
            <text x="22" y="531" font-size="7.0" fill="#475569">Kèm phát hiện hòa lặp 3 lần xuyên suốt lịch sử move_stack (_build_history_zobrist_counts).</text>
          </svg>
        </div>
      </div>

      <!-- RIGHT: Equations & Ablation 1 -->
      <div class="col-right">
        <div class="panel-gray" style="flex:1; display:flex; flex-direction:column; gap:5px;">
          <div class="sec-h">Công thức cốt lõi &amp; Bằng chứng Ablation 1</div>

          <div class="sub-h">1. Công thức đệ quy Negamax α-β</div>
          <div class="formula-box">Negamax(s, d, α, β) = max<sub>a</sub> [&minus;Negamax(s', d&minus;1, &minus;β, &minus;α)]</div>
          <p>Nếu tại bất kỳ nhánh nào xảy ra <b>α &ge; β</b>, thực hiện <b>Beta Cutoff</b> ngay lập tức. Với Move Ordering 4 tầng, độ phức tạp giảm từ <i>O(b<sup>d</sup>)</i> xuống tiệm cận tối ưu lý thuyết <i>O(b<sup>d/2</sup>)</i>.</p>

          <div class="sub-h">2. Principal Variation Search (PVS)</div>
          <p>Nước đầu tiên (<i>PV-move</i>) duyệt cửa sổ đầy đủ <span class="mono">(&minus;β, &minus;α)</span>; mọi nước sau thăm dò bằng cửa sổ rỗng <b>null-window</b>:</p>
          <div class="formula-box">score = &minus;Negamax(s', d&minus;1, &minus;α &minus; 1, &minus;α)</div>
          <p>Chỉ khi <span class="mono">α &lt; score &lt; β</span> (hiếm khi xảy ra nếu Move Ordering chuẩn) mới duyệt lại với cửa sổ đầy đủ.</p>

          <div class="sub-h">3. Kết quả Ablation 1 trên 50 thế cờ WAC-50</div>
          <table>
            <thead>
              <tr><th>Cấu hình (d = 3)</th><th class="num">Nút TB</th><th class="num">Giảm</th><th class="num">WAC-50</th></tr>
            </thead>
            <tbody>
              <tr><td><b>A:</b> Minimax thuần</td><td class="num">51,495</td><td class="num">0%</td><td class="num">50.0%</td></tr>
              <tr><td><b>B:</b> + Alpha-Beta</td><td class="num">7,129</td><td class="num">&minus;86.2%</td><td class="num">50.0%</td></tr>
              <tr><td><b>C1:</b> + Move Ordering</td><td class="num">2,009</td><td class="num">&minus;96.1%</td><td class="num">50.0%</td></tr>
              <tr><td><b>C2:</b> + Zobrist TT</td><td class="num">1,968</td><td class="num"><b>&minus;96.2%</b></td><td class="num">50.0%</td></tr>
              <tr><td><b>D:</b> + Quiescence</td><td class="num">3,611</td><td class="num">&minus;93.0%</td><td class="num"><b>72.0%</b></td></tr>
              <tr><td><b>E:</b> + PVS &amp; Aspiration</td><td class="num">3,592</td><td class="num">&minus;93.0%</td><td class="num"><b>72.0%</b></td></tr>
            </tbody>
          </table>
          <p style="margin-top:2px;"><b>Độ nhạy độ sâu (Cấu hình E):</b> <span class="mono">d=2: 58%</span> &rarr; <span class="mono">d=3: 72%</span> &rarr; <span class="mono">d=4: <b>86%</b></span>.</p>

          <div class="sub-h">4. Ý nghĩa thiết kế (RQ2)</div>
          <ul>
            <li><b>A &rarr; C2</b> chứng minh α-β, Move Ordering và TT bảo toàn nguyên vẹn nghiệm minimax (cùng 50%) nhưng cắt bỏ <b>96.2% nút dư thừa</b>.</li>
            <li><b>C2 &rarr; D</b> khẳng định <b>Quiescence Search</b> tạo bước nhảy chiến thuật (+22 điểm %) nhờ xóa hiện tượng mù chân trời.</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="bottom-strip">
      <div class="bottom-col">
        <div class="sub-h" style="margin-top:0;">...và cuối cùng quyết định nước cờ</div>
        <p>Khi hết ngân sách <span class="mono">time_limit</span> hoặc <span class="mono">max_nodes</span>, Iterative Deepening trả về ngay <b>PV-move</b> từ độ sâu hoàn tất gần nhất — không bao giờ trả nước dở dang.</p>
      </div>
      <div class="bottom-col mid">
        <div class="sub-h" style="margin-top:0;">Chuẩn hóa dấu trong Mô phỏng UI</div>
        <p>Khi Trắng đi (<span class="mono">MAX</span>), nhánh fail-low ghi <span class="mono">&le; điểm</span>; khi Đen đi (<span class="mono">MIN</span> theo Trắng), ghi <span class="mono">&ge; điểm</span>. Hạt quét mở tuần tự từ trái sang phải.</p>
      </div>
      <div class="bottom-col">
        <div class="sub-h" style="margin-top:0;">Tệp mã nguồn cốt lõi</div>
        <p><span class="mono">alphabeta.py</span>, <span class="mono">move_ordering.py</span>, <span class="mono">quiescence.py</span>, <span class="mono">transposition.py</span>, <span class="mono">level3_alphabeta.py</span>.</p>
      </div>
    </div>
  </div>
  <div class="page-footer">
    <span>Dự án 101_TTNTNC — Kiến trúc Cấp 3 (Alpha-Beta + PVS + TT + Quiescence)</span>
    <span>Trang 3 / 8</span>
  </div>
</div>
"""


def page_4_level4_and_level6() -> str:
    return r"""
<div class="page">
  <div class="sheet-frame">
    <div class="header-row">
      <div>
        <div class="title-main">VANILLA MCTS (CẤP 4) &amp; RL CỜ TÀN TD(<span style="text-transform:none;">λ</span>) + D4 (CẤP 6)</div>
        <div class="title-sub">Hai cầu nối thuật toán then chốt: tìm kiếm Monte Carlo không mạng nơ-ron (Cấp 4) và Học tăng cường thuần trên cờ tàn (Cấp 6)</div>
      </div>
      <div class="badge-pill">UCT · CẤP 4 &amp; RL · CẤP 6</div>
    </div>

    <!-- TOP HALF: LEVEL 4 VANILLA MCTS UCT -->
    <div class="panel-white" style="padding:8px 10px;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
        <div class="sec-h" style="margin:0;">A. CẤP 4 — VANILLA MCTS (PURE UCT + CUT-OFF ROLLOUT 60 PLIES)</div>
        <span class="mono">chess_ai/search/mcts_uct.py · level4_mcts.py</span>
      </div>
      <div class="two-col" style="gap:8px;">
        <div style="flex:1.35;">
          <svg viewBox="0 0 430 198" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <marker id="a4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
              </marker>
            </defs>
            <!-- 4 phases boxes -->
            <rect x="4" y="6" width="98" height="106" rx="7" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.2"/>
            <rect x="10" y="12" width="86" height="16" rx="4" fill="#3b5b84"/>
            <text x="53" y="23" text-anchor="middle" fill="#fff" font-size="7.4" font-weight="800">1. SELECTION</text>
            <circle cx="53" cy="44" r="7" fill="#3b5b84"/>
            <line x1="53" y1="51" x2="34" y2="70" stroke="#3b5b84" stroke-width="1.5"/>
            <line x1="53" y1="51" x2="72" y2="70" stroke="#94a3b8" stroke-width="1.1"/>
            <circle cx="34" cy="74" r="6" fill="#2b6cb0"/>
            <circle cx="72" cy="74" r="6" fill="#fff" stroke="#64748b"/>
            <text x="53" y="94" text-anchor="middle" font-size="7.0" font-weight="700" fill="#1e3a5f">Chọn max UCB1</text>
            <text x="53" y="105" text-anchor="middle" font-size="6.5" fill="#475569">Ưu tiên nút N = 0</text>

            <line x1="102" y1="59" x2="112" y2="59" stroke="#475569" stroke-width="1.2" marker-end="url(#a4)"/>

            <rect x="114" y="6" width="98" height="106" rx="7" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.2"/>
            <rect x="120" y="12" width="86" height="16" rx="4" fill="#3b5b84"/>
            <text x="163" y="23" text-anchor="middle" fill="#fff" font-size="7.4" font-weight="800">2. EXPANSION</text>
            <circle cx="163" cy="44" r="7" fill="#2b6cb0"/>
            <line x1="163" y1="51" x2="142" y2="72" stroke="#64748b" stroke-width="1.2" stroke-dasharray="2,2"/>
            <line x1="163" y1="51" x2="163" y2="72" stroke="#64748b" stroke-width="1.2" stroke-dasharray="2,2"/>
            <line x1="163" y1="51" x2="184" y2="72" stroke="#64748b" stroke-width="1.2" stroke-dasharray="2,2"/>
            <circle cx="142" cy="76" r="5" fill="#fff" stroke="#475569"/>
            <circle cx="163" cy="76" r="5" fill="#fff" stroke="#475569"/>
            <circle cx="184" cy="76" r="5" fill="#fff" stroke="#475569"/>
            <text x="163" y="94" text-anchor="middle" font-size="7.0" font-weight="700" fill="#1e3a5f">Mở rộng nút lá</text>
            <text x="163" y="105" text-anchor="middle" font-size="6.5" fill="#475569">Không có Prior P(s,a)</text>

            <line x1="212" y1="59" x2="222" y2="59" stroke="#475569" stroke-width="1.2" marker-end="url(#a4)"/>

            <rect x="224" y="6" width="98" height="106" rx="7" fill="#fff7ed" stroke="#ea580c" stroke-width="1.2"/>
            <rect x="230" y="12" width="86" height="16" rx="4" fill="#d97706"/>
            <text x="273" y="23" text-anchor="middle" fill="#fff" font-size="7.4" font-weight="800">3. ROLLOUT</text>
            <path d="M 273 36 L 263 48 L 281 58 L 266 69 L 277 80" fill="none" stroke="#d97706" stroke-width="1.6"/>
            <text x="273" y="94" text-anchor="middle" font-size="6.9" font-weight="700" fill="#9a3412">Cắt ngưỡng 60 plies</text>
            <text x="273" y="105" text-anchor="middle" font-size="6.4" fill="#7c2d12">70% SEE&ge;0 + tanh(ev/600)</text>

            <line x1="322" y1="59" x2="332" y2="59" stroke="#475569" stroke-width="1.2" marker-end="url(#a4)"/>

            <rect x="334" y="6" width="92" height="106" rx="7" fill="#ecfdf5" stroke="#16a34a" stroke-width="1.3"/>
            <rect x="340" y="12" width="80" height="16" rx="4" fill="#16a34a"/>
            <text x="380" y="23" text-anchor="middle" fill="#fff" font-size="7.4" font-weight="800">4. BACKPROP</text>
            <circle cx="380" cy="44" r="6" fill="#16a34a"/>
            <circle cx="380" cy="76" r="6" fill="#16a34a"/>
            <line x1="380" y1="70" x2="380" y2="53" stroke="#16a34a" stroke-width="1.8" marker-end="url(#a4)"/>
            <text x="380" y="94" text-anchor="middle" font-size="6.9" font-weight="700" fill="#14532d">Negamax đảo dấu</text>
            <text x="380" y="105" text-anchor="middle" font-size="6.4" fill="#166534">N+=1, W+=v, v=&minus;v</text>

            <!-- Bottom summary bar -->
            <rect x="4" y="120" width="422" height="72" rx="7" fill="#f1f5f9" stroke="#cbd5e1"/>
            <text x="14" y="136" font-size="7.6" font-weight="800" fill="#0f172a">Điểm nghẽn thực nghiệm của Vanilla MCTS trên Cờ vua 8×8 (Ablation 2A):</text>
            <text x="14" y="150" font-size="7.1" fill="#334155">• Hệ số nhánh trung bình b ≈ 35 khiến với 400 sims, mỗi nhánh con chỉ nhận ~10 lượt thăm, khó đi sâu.</text>
            <text x="14" y="163" font-size="7.1" fill="#334155">• Rollout bán ngẫu nhiên rất nhiễu ở thế cờ chiến thuật &rarr; tăng 50 &rarr; 1,000 sims vẫn chỉ đạt 0% &rarr; 2% trước L2!</text>
            <text x="14" y="177" font-size="7.1" font-weight="700" fill="#1d4ed8">&rArr; Động lực trực tiếp để xây dựng Cấp 5 (Dual-Head ResNet) và dẫn hướng cây MCTS ở Cấp 7 (PUCT)!</text>
          </svg>
        </div>
        <div style="flex:0.65; display:flex; flex-direction:column; gap:5px;">
          <div class="panel-gray" style="flex:1;">
            <div class="sub-h" style="margin-top:0;">Công thức UCB1 (UCT)</div>
            <div class="formula-box" style="font-size:8.6pt;">UCT = Q(s,a) + c·&radic;(ln N(s) / N(s,a))</div>
            <p>Với <span class="mono">c = 1.414</span>. Mọi nước hợp lệ khởi đầu ngang nhau (không có xác suất ưu tiên ban đầu).</p>
            <div class="sub-h">Tối ưu đã cài đặt</div>
            <ul>
              <li><b>Subtree Reuse:</b> Đối chiếu khóa Zobrist để giữ lại cây con qua từng lượt.</li>
              <li><b>Shortcut:</b> Chốt tức thì Forced Move &amp; Mate-in-1.</li>
              <li><b>Hòa lặp 3 lần:</b> Đếm Zobrist xuyên suốt <span class="mono">move_stack</span>.</li>
            </ul>
            <p style="margin-top:4px;"><b>Kết quả RR 7×7:</b> <span class="mono">18.92%</span> · Elo <span class="mono">840.8</span> · <span class="mono">898ms</span>.</p>
          </div>
        </div>
      </div>
    </div>

    <!-- BOTTOM HALF: LEVEL 6 REINFORCEMENT LEARNING ENDGAMES -->
    <div class="panel-white" style="flex:1; padding:8px 10px; display:flex; flex-direction:column;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
        <div class="sec-h" style="margin:0;">B. CẤP 6 — HỌC TĂNG CƯỜNG CỜ TÀN (AFTERSTATE TD(λ) + ĐỐI XỨNG D4 vs BATCH REINFORCE)</div>
        <span class="mono">level6_reinforcement.py · train_rl_krk.py</span>
      </div>
      <div class="two-col" style="gap:8px; flex:1;">
        <div style="flex:1.25;">
          <svg viewBox="0 0 410 278" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <marker id="a6" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
              </marker>
            </defs>

            <!-- D4 Symmetry Reduction -->
            <rect x="6" y="6" width="398" height="72" rx="8" fill="#edf3fa" stroke="#3b5b84" stroke-width="1.3"/>
            <text x="18" y="23" font-size="8.2" font-weight="800" fill="#1e3a5f">1. NÉN KHÔNG GIAN TRẠNG THÁI BẰNG ĐỐI XỨNG NHÓM NHỊ DIỆN D4 (8 PHÉP)</text>
            <text x="18" y="38" font-size="7.2" fill="#334155">• Với KQK / KRK: Quy chiếu Vua ta vào tam giác 10 ô chuẩn (a1–d4) bằng 8 phép xoay/lật D4 &rarr; giảm 8× trạng thái!</text>
            <text x="18" y="51" font-size="7.2" fill="#334155">• Với KPK: Do Tốt tiến 1 chiều nên dùng đối xứng trái-phải (2 phép) + chuẩn hóa màu quân bên tấn công.</text>
            <text x="18" y="65" font-size="7.1" font-weight="600" fill="#2b6cb0">• Kết quả nén: KQK = 29,031 · KRK = 31,834 · KPK = 41,877 trạng thái (Lưu gói 2.2 MB vào l6_krk_qtable.pkl).</text>

            <line x1="205" y1="78" x2="205" y2="94" stroke="#475569" stroke-width="1.2" marker-end="url(#a6)"/>

            <!-- Afterstate TD(lambda) Loop -->
            <rect x="6" y="96" width="236" height="110" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.2"/>
            <text x="124" y="112" text-anchor="middle" font-size="8.0" font-weight="800" fill="#1e3a5f">2A. AFTERSTATE VALUE LEARNING TD(λ)</text>
            <rect x="16" y="120" width="96" height="34" rx="5" fill="#fff" stroke="#94a3b8"/>
            <text x="64" y="135" text-anchor="middle" font-size="7.3" font-weight="700" fill="#1e3a5f">Thế cờ s</text>
            <text x="64" y="147" text-anchor="middle" font-size="6.7" fill="#475569">ε-greedy chọn a</text>
            <line x1="112" y1="137" x2="132" y2="137" stroke="#475569" stroke-width="1.2" marker-end="url(#a6)"/>
            <rect x="134" y="120" width="98" height="34" rx="5" fill="#ecfdf5" stroke="#16a34a" stroke-width="1.2"/>
            <text x="183" y="135" text-anchor="middle" font-size="7.3" font-weight="800" fill="#14532d">Afterstate s'</text>
            <text x="183" y="147" text-anchor="middle" font-size="6.7" fill="#166534">Tra V(canon(s'))</text>
            <text x="16" y="170" font-size="7.0" fill="#334155">• Học giá trị <tspan font-weight="800">trạng thái sau khi đi</tspan> (giảm 20× so với Q(s,a)).</text>
            <text x="16" y="182" font-size="7.0" fill="#334155">• Cập nhật Backward TD(λ) + Staged Curriculum (20K ep/tàn).</text>
            <text x="16" y="195" font-size="7.0" font-weight="700" fill="#15803d">• Hội tụ cực mạnh: KQK 100%, KRK 98%, KPK 75%!</text>

            <!-- Batch REINFORCE comparison -->
            <rect x="252" y="96" width="152" height="110" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
            <text x="328" y="112" text-anchor="middle" font-size="7.9" font-weight="800" fill="#991b1b">2B. BATCH REINFORCE</text>
            <text x="260" y="127" font-size="7.0" fill="#334155">• Policy Gradient tuyến tính</text>
            <text x="260" y="139" font-size="7.0" fill="#334155">  trên 18 đặc trưng hình học</text>
            <text x="260" y="151" font-size="7.0" fill="#334155">  (khoảng cách Vua, cắt hàng).</text>
            <text x="260" y="165" font-size="7.0" fill="#991b1b">• 2,000 episodes KRK:</text>
            <text x="260" y="178" font-size="7.4" font-weight="800" fill="#dc2626">  Tỷ lệ thắng chỉ 1%!</text>
            <text x="260" y="192" font-size="6.7" fill="#7f1d1d">Lý do: phần thưởng thưa &amp;</text>
            <text x="260" y="201" font-size="6.7" fill="#7f1d1d">phương sai gradient quá lớn.</text>

            <!-- Reward Structure Bar -->
            <rect x="6" y="216" width="398" height="56" rx="7" fill="#f1f5f9" stroke="#94a3b8"/>
            <text x="18" y="232" font-size="7.8" font-weight="800" fill="#0f172a">3. CẤU TRÚC HÀM PHẦN THƯỞNG (TỰ HỌC TRỰC TIẾP TRÊN CHESSENV)</text>
            <text x="18" y="247" font-size="7.3" fill="#15803d" font-weight="700">Chiếu hết: +1.0</text>
            <text x="112" y="247" font-size="7.3" fill="#dc2626" font-weight="700">Mất quân / Hòa Pat: &minus;0.2</text>
            <text x="248" y="247" font-size="7.3" fill="#1d4ed8" font-weight="700">Mỗi bước đi: &minus;0.005 (γ = 0.99)</text>
            <text x="18" y="262" font-size="7.1" fill="#475569">Phạt &minus;0.005/bước buộc tác tử tự khám phá đường chiếu hết ngắn nhất (KQK TB 17.7 plies, KRK TB 28.7 plies).</text>
          </svg>
        </div>

        <div style="flex:0.75; display:flex; flex-direction:column; gap:5px;">
          <div class="panel-gray" style="flex:1;">
            <div class="sub-h" style="margin-top:0;">Cập nhật Afterstate TD(λ)</div>
            <div class="formula-box" style="font-size:8.2pt;">V(s<sub>t</sub>) &larr; V(s<sub>t</sub>) + α·(G<sub>t</sub><sup>λ</sup> &minus; V(s<sub>t</sub>))</div>
            <p>Tại mỗi lượt, tác tử quét mọi nước hợp lệ và chọn nước dẫn tới trạng thái sau có giá trị <span class="mono">V(canon(s'))</span> cao nhất.</p>
            <div class="sub-h">Kết quả nghiệm thu (100 ván/tàn)</div>
            <table>
              <thead><tr><th>Tàn cuộc</th><th class="num">Thắng</th><th class="num">Plies TB</th></tr></thead>
              <tbody>
                <tr><td><b>KQK</b> (Hậu)</td><td class="num"><b>100%</b></td><td class="num">17.7</td></tr>
                <tr><td><b>KRK</b> (Xe)</td><td class="num"><b>98%</b></td><td class="num">28.7</td></tr>
                <tr><td><b>KPK</b> (Tốt)</td><td class="num"><b>75%</b></td><td class="num">31.6</td></tr>
                <tr><td>REINFORCE</td><td class="num">1%</td><td class="num">25.9</td></tr>
              </tbody>
            </table>
            <p style="margin-top:4px;"><b>Kết luận thiết kế:</b> Học bảng RL cực kỳ hiệu quả ở không gian hẹp (~35K trạng thái), nhưng với toàn bàn cờ 8×8 cần xấp xỉ hàm bằng <b>Mạng Nơ-ron Học sâu (Cấp 5, 7, 8)</b>.</p>
          </div>
        </div>
      </div>
    </div>
  </div>
  <div class="page-footer">
    <span>Dự án 101_TTNTNC — Kiến trúc Cấp 4 (Vanilla MCTS UCT) &amp; Cấp 6 (RL Cờ tàn TD(λ) + D4)</span>
    <span>Trang 4 / 8</span>
  </div>
</div>
"""


def page_5_level5_resnet() -> str:
    return r"""
<div class="page">
  <div class="sheet-frame">
    <div class="header-row">
      <div>
        <div class="title-main">MẠNG NƠ-RON DUAL-HEAD RESNET &amp; ĐƯỜNG ỐNG ETL</div>
        <div class="title-sub">Cách Học sâu có giám sát (Cấp 5 · 4,658,147 tham số) học trực giác nước đi &amp; lượng giá thế cờ từ Lichess Elite</div>
      </div>
      <div class="badge-pill">HỌC SÂU · CẤP 5</div>
    </div>

    <div class="ribbon">
      Đọc từ trên xuống: Bàn cờ FIDE 8×8 &rarr; Lật chuẩn hóa Tensor (18, 8, 8) &rarr; Stem + 6×ResBlock &rarr; Policy Head (4096) &amp; Value Head (1) &rarr; Dual-Head Loss &rarr; AdamW
    </div>

    <div class="two-col">
      <!-- LEFT: Vector SVG styled after Cheat-Sheet Reference Images 2 & 3 -->
      <div class="col-left">
        <div class="svg-wrap" style="flex:1;">
          <svg viewBox="0 0 420 535" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <marker id="a5" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
              </marker>
            </defs>

            <!-- 1. Mini Chessboard + Arrow -> Tensor Stack -->
            <text x="16" y="16" font-size="8.2" font-weight="800" fill="#1e3a5f">1. Bàn cờ FIDE 8×8 (s)</text>
            <g transform="translate(16, 22)">
              <rect x="0" y="0" width="64" height="64" fill="#fff" stroke="#64748b" stroke-width="1.1"/>
              <g fill="#cbd5e1">
                <rect x="8" y="0" width="8" height="8"/><rect x="24" y="0" width="8" height="8"/><rect x="40" y="0" width="8" height="8"/><rect x="56" y="0" width="8" height="8"/>
                <rect x="0" y="8" width="8" height="8"/><rect x="16" y="8" width="8" height="8"/><rect x="32" y="8" width="8" height="8"/><rect x="48" y="8" width="8" height="8"/>
                <rect x="8" y="16" width="8" height="8"/><rect x="24" y="16" width="8" height="8"/><rect x="40" y="16" width="8" height="8"/><rect x="56" y="16" width="8" height="8"/>
                <rect x="0" y="24" width="8" height="8"/><rect x="16" y="24" width="8" height="8"/><rect x="32" y="24" width="8" height="8"/><rect x="48" y="24" width="8" height="8"/>
                <rect x="8" y="32" width="8" height="8"/><rect x="24" y="32" width="8" height="8"/><rect x="40" y="32" width="8" height="8"/><rect x="56" y="32" width="8" height="8"/>
                <rect x="0" y="40" width="8" height="8"/><rect x="16" y="40" width="8" height="8"/><rect x="32" y="40" width="8" height="8"/><rect x="48" y="40" width="8" height="8"/>
                <rect x="8" y="48" width="8" height="8"/><rect x="24" y="48" width="8" height="8"/><rect x="40" y="48" width="8" height="8"/><rect x="56" y="48" width="8" height="8"/>
                <rect x="0" y="56" width="8" height="8"/><rect x="16" y="56" width="8" height="8"/><rect x="32" y="56" width="8" height="8"/><rect x="48" y="56" width="8" height="8"/>
              </g>
              <line x1="36" y1="52" x2="36" y2="36" stroke="#2b6cb0" stroke-width="2" marker-end="url(#a5)"/>
            </g>
            <text x="12" y="96" font-size="6.6" fill="#475569">VD: e2(12)&rarr;e4(28)</text>
            <text x="12" y="105" font-size="6.4" fill="#64748b">a = 12×64+28 = 796</text>

            <!-- Flip arrow -->
            <line x1="84" y1="54" x2="122" y2="54" stroke="#475569" stroke-width="1.2" marker-end="url(#a5)"/>
            <text x="103" y="48" text-anchor="middle" font-size="6.8" font-weight="700" fill="#2b6cb0">sq ^ 56</text>
            <text x="103" y="64" text-anchor="middle" font-size="6.0" fill="#64748b">(nếu Đen đi)</text>

            <!-- 3D Tensor Stack (18x8x8) -->
            <g transform="translate(126, 22)">
              <polygon points="0,42 36,30 72,42 36,54" fill="#e2ecf7" stroke="#64748b" stroke-width="0.9"/>
              <polygon points="0,34 36,22 72,34 36,46" fill="#f1f6fc" stroke="#64748b" stroke-width="0.9"/>
              <polygon points="0,26 36,14 72,26 36,38" fill="#cbd9ea" stroke="#475569" stroke-width="0.9"/>
              <polygon points="0,18 36,6 72,18 36,30" fill="#3b5b84" stroke="#2b4c7e" stroke-width="1"/>
              <text x="36" y="21" text-anchor="middle" font-size="7.4" font-weight="800" fill="#fff">18 × 8 × 8</text>
            </g>
            <text x="162" y="88" text-anchor="middle" font-size="7.6" font-weight="800" fill="#1e3a5f">Tensor chuẩn hóa x(s)</text>
            <text x="162" y="98" text-anchor="middle" font-size="6.6" fill="#475569">Bên đi luôn ở phía dưới</text>
            <rect x="130" y="102" width="64" height="14" rx="7" fill="#3b5b84"/>
            <text x="162" y="112" text-anchor="middle" font-size="6.8" font-weight="700" fill="#fff">x: (B, 18, 8, 8)</text>

            <!-- Soft Slate-Blue Circle Callout: 18 Channels -->
            <circle cx="335" cy="64" r="57" fill="#eaf1f8" stroke="#3b5b84" stroke-width="1.5"/>
            <text x="335" y="29" text-anchor="middle" font-size="7.7" font-weight="800" fill="#1e3a5f">CẤU TRÚC 18 KÊNH</text>
            <text x="335" y="42" text-anchor="middle" font-size="6.8" fill="#334155">0–5 : Quân bên đi (P..K)</text>
            <text x="335" y="53" text-anchor="middle" font-size="6.8" fill="#334155">6–11: Quân đối thủ (P..K)</text>
            <text x="335" y="64" text-anchor="middle" font-size="6.8" fill="#334155">12–15: 4 quyền nhập thành</text>
            <text x="335" y="75" text-anchor="middle" font-size="6.8" font-weight="700" fill="#0f766e">16 : Ô En-Passant hợp lệ</text>
            <text x="335" y="86" text-anchor="middle" font-size="6.8" font-weight="700" fill="#2b6cb0">17 : Halfmove / 100 (50-mv)</text>
            <text x="335" y="100" text-anchor="middle" font-size="6.2" fill="#64748b">(uint8 memmap &rarr; float32)</text>
            <line x1="199" y1="54" x2="277" y2="54" stroke="#475569" stroke-width="1.1" stroke-dasharray="3,2"/>

            <!-- 2. Stem Conv -->
            <line x1="162" y1="116" x2="162" y2="128" stroke="#475569" stroke-width="1.2" marker-end="url(#a5)"/>
            <rect x="40" y="130" width="244" height="36" rx="7" fill="#f8fafc" stroke="#64748b" stroke-width="1.2"/>
            <text x="162" y="145" text-anchor="middle" font-size="8.2" font-weight="800" fill="#1e3a5f">2. Stem: Conv 3×3 (18 &rarr; 64) + BN + ReLU</text>
            <text x="162" y="158" text-anchor="middle" font-size="7.0" fill="#475569">Quét cửa sổ 3×3 trích xuất mẫu hình quân cờ · 10,496 tham số</text>

            <line x1="162" y1="166" x2="162" y2="177" stroke="#475569" stroke-width="1.2" marker-end="url(#a5)"/>
            <rect x="131" y="177" width="62" height="13" rx="6" fill="#e2ecf7"/>
            <text x="162" y="186" text-anchor="middle" font-size="6.8" font-weight="700" fill="#1e3a5f">(B, 64, 8, 8)</text>

            <!-- 3. Residual Tower -->
            <rect x="40" y="194" width="244" height="104" rx="9" fill="#ffffff" stroke="#64748b" stroke-width="1.2" stroke-dasharray="4,2"/>
            <text x="162" y="209" text-anchor="middle" font-size="8.1" font-weight="800" fill="#1e3a5f">Thân mạng: 6 × Residual Block (443,904 tham số)</text>
            <rect x="54" y="216" width="216" height="20" rx="5" fill="#f1f6fc" stroke="#94a3b8"/>
            <text x="162" y="229" text-anchor="middle" font-size="7.2" font-weight="700" fill="#1e3a5f">ResBlock #1: 2×Conv3×3(64) + BN + Skip (x + y)</text>
            <rect x="54" y="241" width="216" height="19" rx="5" fill="#f8fafc" stroke="#94a3b8"/>
            <text x="162" y="254" text-anchor="middle" font-size="7.1" fill="#475569">ResBlock #2..#5: Mở rộng vùng tiếp nhận toàn bàn</text>
            <rect x="54" y="265" width="216" height="22" rx="5" fill="#3b5b84"/>
            <text x="162" y="279" text-anchor="middle" font-size="7.3" font-weight="800" fill="#ffffff">ResBlock #6 &rarr; Đặc trưng h: (B, 64, 8, 8)</text>

            <!-- Soft Slate-Blue Circle Callout: ResBlock detail -->
            <circle cx="348" cy="246" r="52" fill="#eaf1f8" stroke="#3b5b84" stroke-width="1.5"/>
            <text x="348" y="220" text-anchor="middle" font-size="7.5" font-weight="800" fill="#1e3a5f">CHI TIẾT _ResBlock</text>
            <text x="348" y="234" text-anchor="middle" font-size="6.7" fill="#334155">y = ReLU(BN(Conv3×3(x)))</text>
            <text x="348" y="246" text-anchor="middle" font-size="6.7" fill="#334155">y = BN(Conv3×3(y))</text>
            <text x="348" y="259" text-anchor="middle" font-size="7.3" font-weight="800" fill="#0f766e">out = ReLU(x + y)</text>
            <text x="348" y="274" text-anchor="middle" font-size="6.4" fill="#2b6cb0">Skip connection chống</text>
            <text x="348" y="284" text-anchor="middle" font-size="6.4" fill="#2b6cb0">tiêu biến gradient!</text>
            <line x1="284" y1="246" x2="296" y2="246" stroke="#475569" stroke-width="1.2" stroke-dasharray="3,2"/>

            <!-- Branch arrows to Policy & Value Head -->
            <path d="M 162 298 L 162 310 L 106 310 L 106 322" fill="none" stroke="#475569" stroke-width="1.2" marker-end="url(#a5)"/>
            <path d="M 162 298 L 162 310 L 308 310 L 308 322" fill="none" stroke="#475569" stroke-width="1.2" marker-end="url(#a5)"/>

            <!-- 3A Policy Head -->
            <rect x="10" y="324" width="194" height="92" rx="8" fill="#ffffff" stroke="#64748b" stroke-width="1.2"/>
            <text x="107" y="339" text-anchor="middle" font-size="8.0" font-weight="800" fill="#1e3a5f">3A. POLICY HEAD (Chính sách)</text>
            <text x="107" y="350" text-anchor="middle" font-size="6.7" fill="#475569">Chấm điểm mọi cặp ô · 4,199,456 tham số (90.1%)</text>
            <rect x="20" y="356" width="174" height="17" rx="4" fill="#f1f6fc" stroke="#b6c6d9"/>
            <text x="107" y="368" text-anchor="middle" font-size="7.0" fill="#1e3a5f">Conv 1×1 (64&rarr;16) &rarr; BN &rarr; ReLU (16×8×8)</text>
            <rect x="20" y="377" width="174" height="17" rx="4" fill="#f1f6fc" stroke="#b6c6d9"/>
            <text x="107" y="389" text-anchor="middle" font-size="7.0" fill="#1e3a5f">Flatten(1024) &rarr; Linear(1024 &rarr; 4096)</text>
            <text x="107" y="408" text-anchor="middle" font-size="7.3" font-weight="800" fill="#2b6cb0">Ra: logits &isin; R⁴⁰⁹⁶ (VD: p(e2e4)=0.41)</text>

            <!-- 3B Value Head -->
            <rect x="214" y="324" width="194" height="92" rx="8" fill="#ffffff" stroke="#64748b" stroke-width="1.2"/>
            <text x="311" y="339" text-anchor="middle" font-size="8.0" font-weight="800" fill="#1e3a5f">3B. VALUE HEAD (Lượng giá)</text>
            <text x="311" y="350" text-anchor="middle" font-size="6.7" fill="#475569">Ước lượng kết cục ván · 4,291 tham số (0.09%)</text>
            <rect x="224" y="356" width="174" height="17" rx="4" fill="#f1f6fc" stroke="#b6c6d9"/>
            <text x="311" y="368" text-anchor="middle" font-size="7.0" fill="#1e3a5f">Conv 1×1 (64&rarr;1) &rarr; BN &rarr; ReLU (1×8×8)</text>
            <rect x="224" y="377" width="174" height="17" rx="4" fill="#f1f6fc" stroke="#b6c6d9"/>
            <text x="311" y="389" text-anchor="middle" font-size="7.0" fill="#1e3a5f">FC(64&rarr;64)&rarr;ReLU&rarr;Drop(0.2)&rarr;FC(1)&rarr;Tanh</text>
            <text x="311" y="408" text-anchor="middle" font-size="7.3" font-weight="800" fill="#0f766e">Ra: v̂ &isin; [&minus;1, +1] (góc nhìn bên đi)</text>

            <!-- 4. Loss Soft Box -->
            <line x1="107" y1="416" x2="107" y2="429" stroke="#475569" stroke-width="1.2" marker-end="url(#a5)"/>
            <line x1="311" y1="416" x2="311" y2="429" stroke="#475569" stroke-width="1.2" marker-end="url(#a5)"/>

            <rect x="10" y="431" width="398" height="98" rx="9" fill="#edf3fa" stroke="#3b5b84" stroke-width="1.4"/>
            <text x="209" y="447" text-anchor="middle" font-size="8.0" font-weight="800" fill="#1e3a5f">4. VÍ DỤ TÍNH MẤT MÁT ĐA NHIỆM (DUAL-HEAD LOSS) &amp; CẬP NHẬT ADAMW</text>
            <text x="209" y="458" text-anchor="middle" font-size="6.7" fill="#475569">Mẫu thật Lichess Elite: Kỳ thủ đi a* = e2e4 (idx 796), kết cục Trắng thắng z* = +1.0</text>
            <rect x="20" y="464" width="178" height="34" rx="5" fill="#ffffff" stroke="#93b4d8"/>
            <text x="109" y="476" text-anchor="middle" font-size="7.2" font-weight="700" fill="#2b6cb0">Policy Loss (Cross-Entropy + LS 0.05)</text>
            <text x="109" y="489" text-anchor="middle" font-size="7.4" font-weight="800" fill="#1e3a5f">L_p = &minus;ln(0.60) = 0.511</text>
            <text x="209" y="485" text-anchor="middle" font-size="11" font-weight="900" fill="#3b5b84">+</text>
            <rect x="220" y="464" width="178" height="34" rx="5" fill="#ffffff" stroke="#86efac"/>
            <text x="309" y="476" text-anchor="middle" font-size="7.2" font-weight="700" fill="#0f766e">Value Loss (MSE)</text>
            <text x="309" y="489" text-anchor="middle" font-size="7.4" font-weight="800" fill="#1e3a5f">L_v = (0.70 &minus; 1.0)² = 0.090</text>
            <rect x="20" y="503" width="378" height="20" rx="5" fill="#ffffff" stroke="#93b4d8"/>
            <text x="209" y="516" text-anchor="middle" font-size="7.6" font-weight="800" fill="#1e3a5f">Tổng Loss = 1.0×0.511 + 1.0×0.090 = 0.601 &nbsp;|&nbsp; AdamW (lr=1e-3, wd=1e-4) + CosineAnnealing</text>
          </svg>
        </div>
      </div>

      <!-- RIGHT: ETL Pipeline, Formulas & Training Stats -->
      <div class="col-right">
        <div class="panel-gray" style="flex:1; display:flex; flex-direction:column; gap:5px;">
          <div class="sec-h">Đường ống ETL &amp; Huấn luyện (1.000.000 mẫu)</div>
          <p>Dữ liệu trích xuất từ <b>Lichess Elite Database</b> qua <span class="mono">pgn_etl.py</span> với bộ lọc 5 tiêu chí <i>Header-first</i> (<b>ELO &ge; 2100</b>, <span class="mono">T_est &ge; 180s</span>, bỏ hòa sớm &lt; 60p), bỏ 12 plies đầu, lấy mẫu cách quãng 3–4 plies, khử trùng <b>Zobrist 64-bit</b> và tách <b>Game-level MD5 80/10/10</b>.</p>

          <div class="sub-h">1. Chuẩn hóa tọa độ &amp; Mã hóa 4096 chiều</div>
          <p>Khi Đen đi, lật đối xứng dọc bàn cờ bằng <span class="mono">XOR 56</span> để mạng chỉ học một chiều tiến quân từ dưới lên:</p>
          <div class="formula-box" style="font-size:8.6pt;">u<sub>c</sub> = u &oplus; 56 (nếu Đen đi)<br/>a = 64 · u<sub>c</sub> + v<sub>c</sub> &isin; [0, 4095]</div>

          <div class="sub-h">2. Hàm mất mát đa nhiệm &amp; Tối ưu AdamW</div>
          <div class="formula-box" style="font-size:8.6pt;">L(θ) = &minus;log p<sub>θ</sub>(a*|s) + (v̂ &minus; z*)²</div>
          <p>Tách điều chuẩn L2 trong <span class="mono">AdamW (wd=1e-4)</span>, kết hợp <span class="mono">AMP FP16</span>, lật gương cột ngang (augmentation) và Early Stopping (dừng tại Epoch 17 sau 17.5 phút trên GPU).</p>

          <div class="sub-h">3. Kết quả kiểm định tập Test độc lập (100,355 mẫu)</div>
          <table>
            <thead><tr><th>Chỉ số đánh giá (<span class="mono">best_model.pt</span>)</th><th class="num">Giá trị đạt được</th></tr></thead>
            <tbody>
              <tr><td><b>Top-1 Policy Accuracy</b> (vs random ~2.8%)</td><td class="num"><b>34.41%</b> (×12)</td></tr>
              <tr><td><b>Top-3 Policy Accuracy</b></td><td class="num"><b>60.74%</b></td></tr>
              <tr><td><b>Value MSE</b> (vs Zero-Baseline 0.813)</td><td class="num"><b>0.698</b> (&minus;14.2%)</td></tr>
              <tr><td><b>Tổng tham số mạng</b> (<span class="mono">dual_resnet.py</span>)</td><td class="num"><b>4,658,147</b></td></tr>
              <tr><td><b>Round-Robin 7×7</b> (0-ply, 1 forward)</td><td class="num">31.87% · <b>8.4ms</b></td></tr>
            </tbody>
          </table>
          <p style="margin-top:2px;"><b>Đánh giá hành vi:</b> Cấp 5 cực nhanh (<b>8.4 ms</b>) và phát triển quân chuẩn mực (<b>86.2% Castling</b>), nhưng vì chỉ suy luận <b>0-ply</b> nên dễ sập bẫy chiến thuật 1–2 nước &rarr; dẫn thẳng sang thiết kế <b>Cấp 7 (PUCT)</b>.</p>
        </div>
      </div>
    </div>

    <div class="bottom-strip">
      <div class="bottom-col">
        <div class="sub-h" style="margin-top:0;">...và cuối cùng quyết định nước cờ</div>
        <p>Áp <b>Legal Action Masking</b> (gán &minus;&infin; cho ~4060 nước phạm luật) rồi chọn nước hợp lệ điểm cao nhất: <b>a* = argmax<sub>a&isin;A(s)</sub> z̃<sub>a</sub></b>.</p>
      </div>
      <div class="bottom-col mid">
        <svg viewBox="0 0 210 68" xmlns="http://www.w3.org/2000/svg">
          <text x="105" y="10" text-anchor="middle" font-size="7.2" font-weight="800" fill="#0f172a">Minh họa Legal Action Masking (4096 chiều)</text>
          <rect x="14" y="30" width="26" height="24" fill="#e2e8f0" stroke="#94a3b8" stroke-dasharray="2,2"/>
          <text x="27" y="27" text-anchor="middle" font-size="6.4" fill="#64748b">&minus;&infin;</text>
          <text x="27" y="63" text-anchor="middle" font-size="6.0" fill="#64748b">Phạm luật</text>

          <rect x="52" y="40" width="26" height="14" fill="#94a3b8"/>
          <text x="65" y="37" text-anchor="middle" font-size="6.4" fill="#334155">1.4</text>
          <text x="65" y="63" text-anchor="middle" font-size="6.2" fill="#334155">d2d4</text>

          <rect x="90" y="24" width="30" height="30" fill="#3b5b84" rx="2"/>
          <text x="105" y="21" text-anchor="middle" font-size="7.0" font-weight="800" fill="#1e3a5f">3.8 ★</text>
          <text x="105" y="63" text-anchor="middle" font-size="6.4" font-weight="800" fill="#1e3a5f">e2e4 (Chọn)</text>

          <rect x="132" y="35" width="26" height="19" fill="#94a3b8"/>
          <text x="145" y="32" text-anchor="middle" font-size="6.4" fill="#334155">2.1</text>
          <text x="145" y="63" text-anchor="middle" font-size="6.2" fill="#334155">g1f3</text>

          <rect x="170" y="30" width="26" height="24" fill="#e2e8f0" stroke="#94a3b8" stroke-dasharray="2,2"/>
          <text x="183" y="27" text-anchor="middle" font-size="6.4" fill="#64748b">&minus;&infin;</text>
          <text x="183" y="63" text-anchor="middle" font-size="6.0" fill="#64748b">Phạm luật</text>
        </svg>
      </div>
      <div class="bottom-col">
        <div class="sub-h" style="margin-top:0;">Điểm lưu ý kỹ thuật</div>
        <ul>
          <li>Không cần kênh "lượt đi" nhờ lật chuẩn hóa bàn cờ.</li>
          <li>Lưu đĩa <span class="mono">np.memmap uint8</span> giữ RAM &lt; 1.5 GB.</li>
          <li>Kênh 17 lưu <span class="mono">min(clock, 100)</span>, chia 100 khi lên Tensor.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="page-footer">
    <span>Dự án 101_TTNTNC — Kiến trúc Cấp 5 (Dual-Head ResNet · 4.66M Tham số &amp; ETL Lichess Elite)</span>
    <span>Trang 5 / 8</span>
  </div>
</div>
"""


def page_6_level7_puct() -> str:
    return r"""
<div class="page">
  <div class="sheet-frame">
    <div class="header-row">
      <div>
        <div class="title-main">CÂY TÌM KIẾM MONTE CARLO DẪN HƯỚNG PUCT</div>
        <div class="title-sub">Cách Cấp 7 (Á quân toàn giải · Elo 1459.0) hợp nhất trực giác Dual-Head ResNet (Cấp 5) với cây tìm kiếm MCTS</div>
      </div>
      <div class="badge-pill accent">GUIDED MCTS · CẤP 7</div>
    </div>

    <div class="ribbon">
      Chu trình thực thi trong chess_ai/search/mcts_puct.py: Selection (PUCT + FPU) &rarr; Expansion + ResNet (P, V) + Zobrist Cache &rarr; Negamax Backprop &rarr; Chọn nước
    </div>

    <div class="two-col">
      <!-- LEFT: Vector SVG styled after Cheat-Sheet Reference Image 1 -->
      <div class="col-left">
        <div class="svg-wrap" style="flex:1;">
          <svg viewBox="0 0 420 530" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <marker id="a7" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
              </marker>
            </defs>

            <!-- Top Tree Selection -->
            <text x="115" y="15" text-anchor="middle" font-size="8.0" font-weight="800" fill="#1e3a5f">Trạng thái bàn cờ hiện tại (s)</text>
            <circle cx="115" cy="30" r="8" fill="#ffffff" stroke="#3b5b84" stroke-width="1.6"/>

            <!-- Edges from Root -->
            <line x1="115" y1="38" x2="66" y2="74" stroke="#3b5b84" stroke-width="2.4"/>
            <line x1="115" y1="38" x2="115" y2="74" stroke="#94a3b8" stroke-width="1.2"/>
            <line x1="115" y1="38" x2="164" y2="74" stroke="#94a3b8" stroke-width="1.2"/>
            <text x="58" y="54" font-size="6.8" font-weight="700" fill="#1e3a5f">max (Q+U)</text>

            <!-- Layer 1 nodes -->
            <circle cx="66" cy="80" r="7" fill="#3b5b84"/>
            <circle cx="115" cy="80" r="7" fill="#fff" stroke="#64748b" stroke-width="1.2"/>
            <circle cx="164" cy="80" r="7" fill="#fff" stroke="#64748b" stroke-width="1.2"/>

            <!-- Soft Slate-Blue Zoom Circle: N, W, Q, P -->
            <circle cx="255" cy="56" r="36" fill="#eaf1f8" stroke="#3b5b84" stroke-width="1.6"/>
            <text x="240" y="50" text-anchor="middle" font-size="13" font-weight="900" fill="#1e3a5f">N</text>
            <text x="270" y="50" text-anchor="middle" font-size="13" font-weight="900" fill="#334e68">W</text>
            <text x="240" y="71" text-anchor="middle" font-size="13" font-weight="900" fill="#0f766e">Q</text>
            <text x="270" y="71" text-anchor="middle" font-size="13" font-weight="900" fill="#2b6cb0">P</text>
            <line x1="164" y1="74" x2="220" y2="62" stroke="#475569" stroke-width="1" stroke-dasharray="3,2"/>

            <!-- Legend for N, W, Q, P -->
            <text x="300" y="34" font-size="6.9" font-weight="800" fill="#1e3a5f">Mỗi cạnh lưu 4 giá trị:</text>
            <text x="300" y="47" font-size="6.7" fill="#334155"><tspan font-weight="800">N</tspan>: Số lượt thăm cạnh</text>
            <text x="300" y="59" font-size="6.7" fill="#334155"><tspan font-weight="800">W</tspan>: Tổng giá trị tích lũy</text>
            <text x="300" y="71" font-size="6.7" fill="#334155"><tspan font-weight="800">Q</tspan>: Trung bình = W / N</text>
            <text x="300" y="83" font-size="6.7" fill="#334155"><tspan font-weight="800">P</tspan>: Prior từ ResNet L5</text>

            <!-- Layer 2 Selection to Leaf -->
            <line x1="66" y1="87" x2="38" y2="128" stroke="#94a3b8" stroke-width="1.1"/>
            <line x1="66" y1="87" x2="94" y2="128" stroke="#3b5b84" stroke-width="2.4"/>
            <circle cx="38" cy="134" r="6" fill="#fff" stroke="#64748b"/>
            <circle cx="94" cy="134" r="7" fill="#2b6cb0" stroke="#1e3a5f" stroke-width="1.2"/>
            <text x="20" y="150" font-size="7.0" font-weight="700" fill="#475569">Nút lá mới</text>

            <!-- Tensor + Neural Network Vertical Stack -->
            <line x1="104" y1="134" x2="152" y2="134" stroke="#475569" stroke-width="1.2" stroke-dasharray="3,2" marker-end="url(#a7)"/>
            <g transform="translate(156, 118)">
              <polygon points="0,20 22,12 44,20 22,28" fill="#cbd9ea" stroke="#475569" stroke-width="0.8"/>
              <polygon points="0,14 22,6 44,14 22,22" fill="#3b5b84"/>
              <text x="22" y="38" text-anchor="middle" font-size="6.6" font-weight="700" fill="#1e3a5f">Tensor 18×8×8</text>
            </g>
            <line x1="204" y1="134" x2="310" y2="134" stroke="#475569" stroke-width="1.2" stroke-dasharray="3,2" marker-end="url(#a7)"/>
            <text x="257" y="128" text-anchor="middle" font-size="6.6" fill="#2b6cb0" font-weight="700">Zobrist Cache (8192) &rarr; ResNet</text>

            <!-- Vertical ResNet Tower -->
            <rect x="314" y="114" width="94" height="222" rx="8" fill="#f8fafc" stroke="#64748b" stroke-width="1.2"/>
            <text x="361" y="129" text-anchor="middle" font-size="7.6" font-weight="800" fill="#1e3a5f">DualHeadResNet</text>
            <rect x="324" y="136" width="74" height="18" rx="4" fill="#3b5b84"/>
            <text x="361" y="148" text-anchor="middle" font-size="6.8" font-weight="700" fill="#fff">Stem Conv 3×3</text>
            <rect x="324" y="159" width="74" height="16" rx="4" fill="#eaf1f8" stroke="#93b4d8"/>
            <text x="361" y="170" text-anchor="middle" font-size="6.6" fill="#1e3a5f">ResBlock #1</text>
            <rect x="324" y="179" width="74" height="16" rx="4" fill="#eaf1f8" stroke="#93b4d8"/>
            <text x="361" y="190" text-anchor="middle" font-size="6.6" fill="#1e3a5f">ResBlock #2</text>
            <rect x="324" y="199" width="74" height="16" rx="4" fill="#eaf1f8" stroke="#93b4d8"/>
            <text x="361" y="210" text-anchor="middle" font-size="6.6" fill="#1e3a5f">ResBlock #3–#5</text>
            <rect x="324" y="219" width="74" height="16" rx="4" fill="#eaf1f8" stroke="#93b4d8"/>
            <text x="361" y="230" text-anchor="middle" font-size="6.6" fill="#1e3a5f">ResBlock #6</text>
            <rect x="322" y="244" width="78" height="22" rx="5" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2"/>
            <text x="361" y="258" text-anchor="middle" font-size="7.2" font-weight="800" fill="#1e3a8a">Policy Head &rarr; P</text>
            <rect x="322" y="272" width="78" height="22" rx="5" fill="#ecfdf5" stroke="#16a34a" stroke-width="1.2"/>
            <text x="361" y="286" text-anchor="middle" font-size="7.2" font-weight="800" fill="#14532d">Value Head &rarr; V</text>
            <text x="361" y="311" text-anchor="middle" font-size="6.5" fill="#475569">Batched Virtual Loss</text>
            <text x="361" y="322" text-anchor="middle" font-size="6.5" fill="#475569">(batch=8 trên GPU)</text>

            <!-- Expansion circles receiving P -->
            <line x1="94" y1="141" x2="54" y2="195" stroke="#64748b" stroke-width="1.1" stroke-dasharray="3,2"/>
            <line x1="94" y1="141" x2="146" y2="195" stroke="#64748b" stroke-width="1.1" stroke-dasharray="3,2"/>
            <circle cx="54" cy="232" r="36" fill="#ffffff" stroke="#64748b" stroke-width="1.2"/>
            <text x="54" y="216" text-anchor="middle" font-size="7.2" fill="#334155">N = 0 · W = 0</text>
            <text x="54" y="230" text-anchor="middle" font-size="7.2" fill="#334155">Q = Q_fpu</text>
            <text x="54" y="246" text-anchor="middle" font-size="8.0" font-weight="800" fill="#2b6cb0">P = 0.22</text>

            <circle cx="146" cy="232" r="36" fill="#ffffff" stroke="#64748b" stroke-width="1.2"/>
            <text x="146" y="216" text-anchor="middle" font-size="7.2" fill="#334155">N = 0 · W = 0</text>
            <text x="146" y="230" text-anchor="middle" font-size="7.2" fill="#334155">Q = Q_fpu</text>
            <text x="146" y="246" text-anchor="middle" font-size="8.0" font-weight="800" fill="#2b6cb0">P = 0.67</text>

            <!-- Dashed line from Policy Head P -> Expanded nodes -->
            <path d="M 322 255 L 234 255 L 184 242" fill="none" stroke="#2563eb" stroke-width="1.3" stroke-dasharray="3,2" marker-end="url(#a7)"/>
            <text x="252" y="246" text-anchor="middle" font-size="7.1" font-weight="800" fill="#2563eb">P (xác suất nước đi)</text>

            <!-- Backpropagation Section -->
            <text x="16" y="308" font-size="7.8" font-weight="800" fill="#1e3a5f">Lan truyền ngược (Negamax Backprop)</text>
            <circle cx="38" cy="332" r="7" fill="#fff" stroke="#3b5b84" stroke-width="1.4"/>
            <line x1="38" y1="339" x2="38" y2="380" stroke="#16a34a" stroke-width="2.4"/>
            <circle cx="38" cy="386" r="7" fill="#3b5b84"/>
            <line x1="38" y1="393" x2="38" y2="434" stroke="#16a34a" stroke-width="2.4"/>
            <circle cx="38" cy="440" r="7" fill="#16a34a"/>

            <!-- Soft Slate-Blue zoom bubbles showing N+1, W+v, Q=W/N -->
            <circle cx="122" cy="360" r="38" fill="#eaf1f8" stroke="#3b5b84" stroke-width="1.5"/>
            <text x="122" y="344" text-anchor="middle" font-size="7.3" font-weight="800" fill="#1e3a5f">N = 10 + 1</text>
            <text x="122" y="357" text-anchor="middle" font-size="7.3" font-weight="800" fill="#0f766e">W = 5.4 + 0.2</text>
            <text x="122" y="370" text-anchor="middle" font-size="7.3" font-weight="800" fill="#2b6cb0">Q = 5.6 / 11</text>
            <text x="122" y="383" text-anchor="middle" font-size="7.0" fill="#475569">P = 0.67</text>

            <circle cx="122" cy="444" r="38" fill="#eaf1f8" stroke="#3b5b84" stroke-width="1.5"/>
            <text x="122" y="428" text-anchor="middle" font-size="7.3" font-weight="800" fill="#1e3a5f">N = 4 + 1</text>
            <text x="122" y="441" text-anchor="middle" font-size="7.3" font-weight="800" fill="#b91c1c">W = 2.5 &minus; 0.2</text>
            <text x="122" y="454" text-anchor="middle" font-size="7.3" font-weight="800" fill="#2b6cb0">Q = 2.3 / 5</text>
            <text x="122" y="467" text-anchor="middle" font-size="7.0" fill="#475569">(đảo dấu tầng!)</text>

            <!-- Dashed line from Value Head V -> Backprop (routed cleanly outside ResNet text) -->
            <path d="M 322 283 L 296 283 L 296 404 L 166 404" fill="none" stroke="#16a34a" stroke-width="1.5" stroke-dasharray="4,2" marker-end="url(#a7)"/>
            <text x="231" y="397" text-anchor="middle" font-size="7.4" font-weight="800" fill="#0f766e">V (giá trị lá từ Value Head)</text>

            <!-- Optimization pill box -->
            <rect x="172" y="422" width="236" height="96" rx="8" fill="#f1f6fc" stroke="#93b4d8" stroke-width="1.1"/>
            <text x="182" y="438" font-size="7.6" font-weight="800" fill="#1e3a5f">4 TỐI ƯU HÓA KỸ THUẬT CỦA CẤP 7:</text>
            <text x="182" y="452" font-size="7.0" fill="#1e293b">1. <tspan font-weight="800">FPU Reduction (0.2):</tspan> Nút chưa thăm dùng</text>
            <text x="190" y="462" font-size="6.8" fill="#475569">Q_fpu = V_parent &minus; 0.2, chống lãng phí sim.</text>
            <text x="182" y="475" font-size="7.0" fill="#1e293b">2. <tspan font-weight="800">Zobrist Eval Cache (8,192):</tspan> Tái dùng (P,V).</text>
            <text x="182" y="488" font-size="7.0" fill="#1e293b">3. <tspan font-weight="800">Batched Virtual Loss:</tspan> Gom 8 lá / 1 lượt GPU.</text>
            <text x="182" y="501" font-size="7.0" fill="#1e293b">4. <tspan font-weight="800">Threefold Repetition:</tspan> Phát hiện hòa lặp sớm.</text>
            <text x="182" y="513" font-size="6.8" font-weight="700" fill="#1d4ed8">+ Subtree Reuse giữ lại nhánh cây đã chọn!</text>
          </svg>
        </div>
      </div>

      <!-- RIGHT: Steps & Internal Evolution Table (L4 vs L5 vs L7) -->
      <div class="col-right">
        <div class="panel-gray" style="flex:1; display:flex; flex-direction:column; gap:5px;">
          <div class="sec-h">Chu trình mô phỏng PUCT (400–1,000 sims)</div>

          <div class="sub-h">1. Chọn hành động tối ưu giá trị Q + U</div>
          <div class="formula-box" style="font-size:8.5pt;">a* = argmax [ Q(s,a) + c<sub>puct</sub>·P(s,a)·&radic;N(s) / (1 + N(s,a)) ]</div>
          <p>Giai đoạn đầu, <b>U</b> chi phối để ưu tiên mở các nước có xác suất <b>P(s,a)</b> cao từ ResNet. Khi <i>N</i> tăng, <b>Q</b> chi phối để dồn ngân sách vào nhánh lợi thế nhất.</p>

          <div class="sub-h">2. Đánh giá lá trực tiếp bằng Value Head</div>
          <p>Thay vì chạy rollout 60 nước đầy nhiễu như Cấp 4, Cấp 7 gọi <b>DualHeadResNet</b> một lượt duy nhất tại nút lá để lấy đồng thời <b>P</b> và <b>V &isin; [&minus;1, 1]</b>.</p>

          <div class="sub-h">3. Lan truyền ngược Negamax</div>
          <div class="formula-box" style="font-size:8.5pt;">N &larr; N + 1 &nbsp;|&nbsp; W &larr; W + v &nbsp;|&nbsp; Q = W / N &nbsp;|&nbsp; v &larr; &minus;v</div>

          <div class="sub-h">4. Bước nhảy kiến trúc nội bộ: L4 &amp; L5 &rarr; L7</div>
          <table>
            <thead><tr><th>Thành phần</th><th>L4 (UCT)</th><th>L5 (0-ply)</th><th>L7 (PUCT)</th></tr></thead>
            <tbody>
              <tr><td><b>Định hướng P</b></td><td>Đồng đều</td><td>ResNet P</td><td><b>ResNet P + FPU</b></td></tr>
              <tr><td><b>Định giá lá</b></td><td>Rollout 60p</td><td>Không tìm</td><td><b>Value Head V</b></td></tr>
              <tr><td><b>Elo RR 7×7</b></td><td class="num">840.8</td><td class="num">1007.1</td><td class="num"><b>1459.0</b></td></tr>
              <tr><td><b>Điểm RR</b></td><td class="num">18.92%</td><td class="num">31.87%</td><td class="num"><b>72.29%</b></td></tr>
            </tbody>
          </table>

          <div class="sub-h">5. Bằng chứng bóc tách (Ablation 2B · 100 ván)</div>
          <ul>
            <li><b>L7 (Full PUCT) vs L5 (Policy-only):</b> Thắng <b>94.5%</b> (+452 Elo)!</li>
            <li><b>L7 (Full PUCT) vs Value-Only MCTS:</b> Thắng <b>96.5%</b>!</li>
            <li><b>L7 vs L2 Heuristic:</b> Tăng từ <b>62%</b> (50 sims) lên <b>86%</b> (1,000 sims), vượt tuyệt đối L4 UCT (0% &rarr; 2%).</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="bottom-strip">
      <div class="bottom-col">
        <div class="sub-h" style="margin-top:0;">...và cuối cùng quyết định nước cờ</div>
        <p><b>Thi đấu (<span class="mono">eval_mode</span>):</b> Tắt nhiễu Dirichlet, chọn nhánh có lượt thăm cao nhất <b>a* = argmax N(s,a)</b>.<br/><b>Tự chơi (<span class="mono">selfplay</span>):</b> Lấy mẫu <b>&pi;(a|s) &prop; N(s,a)<sup>1/&tau;</sup></b>.</p>
      </div>
      <div class="bottom-col mid">
        <div class="sub-h" style="margin-top:0;">Cộng hưởng Policy + Value (RQ1)</div>
        <p>Ablation 2B chứng minh <i>chỉ dùng Value Head là chưa đủ</i> (thua cả L5 ở mức 31.5%): chính sự kết hợp <b>Policy Prior P(s,a) + Value V(s)</b> mới tạo bước nhảy +452 Elo.</p>
      </div>
      <div class="bottom-col">
        <div class="sub-h" style="margin-top:0;">Tái sử dụng cây con (Subtree Reuse)</div>
        <p>Sau khi thực thi nước chọn, nhánh con tương ứng (khớp khóa Zobrist) được giữ lại làm gốc cho nước kế tiếp; phần còn lại của cây được giải phóng khỏi RAM.</p>
      </div>
    </div>
  </div>
  <div class="page-footer">
    <span>Dự án 101_TTNTNC — Kiến trúc Cấp 7 (Guided MCTS PUCT + Dual-Head ResNet)</span>
    <span>Trang 6 / 8</span>
  </div>
</div>
"""


def page_7_level8_and_ui_v2() -> str:
    return r"""
<div class="page">
  <div class="sheet-frame">
    <div class="header-row">
      <div>
        <div class="title-main">SELF-PLAY (CẤP 8) &amp; KIẾN TRÚC DESKTOP UI V2.0</div>
        <div class="title-sub">Vòng lặp tự chơi có kiểm định Arena Gating của Cấp 8 và hệ thống trực quan hóa tư duy AI (Single Source of Truth)</div>
      </div>
      <div class="badge-pill">CẤP 8 &amp; UI V2.0</div>
    </div>

    <!-- TOP HALF: LEVEL 8 SELF-PLAY & ARENA GATING -->
    <div class="panel-white" style="padding:8px 10px;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
        <div class="sec-h" style="margin:0;">A. CẤP 8 — VÒNG LẶP SELF-PLAY PUCT &amp; CHECKPOINT ARENA GATING</div>
        <span class="mono">chess_ai/training/selfplay.py · level8_alphazero.py</span>
      </div>
      <div class="two-col" style="gap:8px;">
        <div style="flex:1.35;">
          <svg viewBox="0 0 430 232" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <marker id="a8" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
              </marker>
              <marker id="a8g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#16a34a"/>
              </marker>
            </defs>

            <!-- Warm start -->
            <rect x="6" y="8" width="116" height="44" rx="7" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.2"/>
            <text x="64" y="24" text-anchor="middle" font-size="7.8" font-weight="800" fill="#1e3a8a">Warm-Start (v0)</text>
            <text x="64" y="36" text-anchor="middle" font-size="6.9" fill="#334155">Khởi tạo từ Cấp 5</text>
            <text x="64" y="46" text-anchor="middle" font-size="6.6" fill="#2563eb">best_model.pt</text>

            <line x1="122" y1="30" x2="148" y2="30" stroke="#475569" stroke-width="1.2" marker-end="url(#a8)"/>

            <!-- Step 1: Self-Play -->
            <rect x="150" y="6" width="274" height="54" rx="8" fill="#edf3fa" stroke="#3b5b84" stroke-width="1.3"/>
            <text x="162" y="22" font-size="8.0" font-weight="800" fill="#1e3a5f">1. SELF-PLAY PUCT (Champion tự đấu với chính mình)</text>
            <text x="162" y="35" font-size="7.0" fill="#334155">• Bật nhiễu Dirichlet tại gốc: Dir(α=0.3), ε=0.25 (khám phá đa dạng).</text>
            <text x="162" y="48" font-size="7.0" font-weight="600" fill="#2b6cb0">• Nhiệt độ τ=1.0 (20 plies đầu) &rarr; τ=0.1; 100 sims/nước, 20 ván/vòng.</text>

            <!-- Arrow down to Replay Buffer -->
            <line x1="340" y1="60" x2="340" y2="80" stroke="#475569" stroke-width="1.3" marker-end="url(#a8)"/>

            <!-- Step 2: Replay Buffer -->
            <rect x="234" y="82" width="190" height="54" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.2"/>
            <text x="329" y="98" text-anchor="middle" font-size="8.0" font-weight="800" fill="#1e3a5f">2. CIRCULAR REPLAY BUFFER</text>
            <text x="244" y="112" font-size="7.0" fill="#334155">• Lưu bộ ba: (s_t, π_t, z_t)</text>
            <text x="244" y="124" font-size="7.0" fill="#2b6cb0">• Đã thu thập: 12,534 mẫu (6 vòng).</text>

            <!-- Arrow left to Training -->
            <line x1="234" y1="109" x2="206" y2="109" stroke="#475569" stroke-width="1.3" marker-end="url(#a8)"/>

            <!-- Step 3: Training Candidate -->
            <rect x="6" y="82" width="198" height="54" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.2"/>
            <text x="105" y="98" text-anchor="middle" font-size="8.0" font-weight="800" fill="#1e3a5f">3. HUẤN LUYỆN CANDIDATE</text>
            <text x="16" y="112" font-size="7.0" fill="#334155">• Học phân phối mềm π_t (Cross-Entropy)</text>
            <text x="16" y="124" font-size="7.0" fill="#334155">  + kết cục tự chơi z_t (MSE) trên GPU.</text>

            <!-- Arrow down to Arena Gating -->
            <line x1="105" y1="136" x2="105" y2="156" stroke="#475569" stroke-width="1.3" marker-end="url(#a8)"/>

            <!-- Step 4: Arena Gating -->
            <rect x="6" y="158" width="276" height="66" rx="8" fill="#fefce8" stroke="#ca8a04" stroke-width="1.3"/>
            <text x="18" y="174" font-size="8.1" font-weight="800" fill="#854d0e">4. CHECKPOINT ARENA GATING (CHỐNG SUY THOÁI)</text>
            <text x="18" y="188" font-size="7.1" fill="#334155">• Cho Candidate đấu đối kháng trực tiếp với Champion hiện tại (20–40 ván).</text>
            <text x="18" y="201" font-size="7.1" fill="#15803d" font-weight="700">✓ Nếu điểm &ge; 55%: Thăng hạng Candidate &rarr; Champion mới!</text>
            <text x="18" y="214" font-size="7.1" fill="#dc2626" font-weight="700">✗ Nếu điểm &lt; 55%: Loại bỏ, bảo toàn Champion (l8_alphazero_best.pt)!</text>

            <!-- Feedback loop back to Self-Play -->
            <path d="M 218 158 L 218 68 L 265 68 L 265 61" fill="none" stroke="#16a34a" stroke-width="1.4" stroke-dasharray="3,2" marker-end="url(#a8g)"/>
            <text x="214" y="148" text-anchor="end" font-size="6.3" font-weight="700" fill="#15803d">Champion mới</text>
            <rect x="292" y="158" width="132" height="66" rx="8" fill="#edf3fa" stroke="#3b5b84" stroke-width="1.3"/>
            <text x="358" y="175" text-anchor="middle" font-size="7.6" font-weight="800" fill="#1e3a5f">KẾT QUẢ THỰC NGHIỆM</text>
            <text x="358" y="190" text-anchor="middle" font-size="7.2" fill="#0f766e" font-weight="800">6 Vòng · 12,534 mẫu</text>
            <text x="358" y="203" text-anchor="middle" font-size="7.1" fill="#334155">Champion v0 được bảo toàn</text>
            <text x="358" y="215" text-anchor="middle" font-size="7.1" font-weight="700" fill="#2b6cb0">RR 7×7: 72.21% · Elo 1458</text>
          </svg>
        </div>
        <div style="flex:0.65;">
          <div class="panel-gray" style="height:100%;">
            <div class="sub-h" style="margin-top:0;">Vai trò thực tiễn của Arena Gating</div>
            <p>Khi huấn luyện trên <b>1 GPU T4</b> (6 vòng, 120 ván tự chơi, buffer 12.5K mẫu), dữ liệu tự sinh chưa đủ lớn để vượt qua trọng số khởi tạo từ 1 triệu mẫu Lichess Elite.</p>
            <p style="margin-top:4px;"><b>Giá trị thiết kế:</b> Cổng <b>Arena Gating &ge; 55%</b> đã chặn chính xác các bản Candidate bị overfitting trên buffer nhỏ, bảo toàn sức cờ <b>72.21% (Elo 1458.1)</b> và triệt tiêu hiện tượng quên thảm họa (<i>catastrophic forgetting</i>).</p>
          </div>
        </div>
      </div>
    </div>

    <!-- BOTTOM HALF: DESKTOP UI V2.0 & THINKING VISUALIZER ARCHITECTURE -->
    <div class="panel-white" style="flex:1; padding:8px 10px; display:flex; flex-direction:column;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
        <div class="sec-h" style="margin:0;">B. KIẾN TRÚC GIAO DIỆN DESKTOP PYGAME V2.0 &amp; MÔ PHỎNG TƯ DUY AI</div>
        <span class="mono">desktop_pygame.py · reasoning_tracer.py</span>
      </div>
      <div class="two-col" style="gap:8px; flex:1;">
        <div style="flex:1.3;">
          <svg viewBox="0 0 420 238" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <marker id="au" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
              </marker>
            </defs>

            <!-- Col 1: ChessEnv Clone -->
            <rect x="6" y="14" width="102" height="58" rx="7" fill="#f1f6fc" stroke="#94a3b8" stroke-width="1.2"/>
            <text x="57" y="30" text-anchor="middle" font-size="7.6" font-weight="800" fill="#1e3a5f">ChessEnv.clone()</text>
            <text x="57" y="43" text-anchor="middle" font-size="6.7" fill="#475569">Bàn cờ độc lập</text>
            <text x="57" y="54" text-anchor="middle" font-size="6.6" fill="#2b6cb0">Không làm đơ UI</text>
            <text x="57" y="64" text-anchor="middle" font-size="6.4" fill="#64748b">(Worker Thread)</text>

            <line x1="108" y1="43" x2="128" y2="43" stroke="#475569" stroke-width="1.2" marker-end="url(#au)"/>

            <!-- Col 2: ReasoningTracer (Single Source of Truth) -->
            <rect x="130" y="8" width="144" height="72" rx="8" fill="#edf3fa" stroke="#3b5b84" stroke-width="1.3"/>
            <text x="202" y="23" text-anchor="middle" font-size="7.7" font-weight="800" fill="#1e3a5f">ReasoningTracer (SSOT)</text>
            <text x="140" y="36" font-size="6.7" fill="#334155">• Chạy trực tiếp thuật toán thật L1–L8</text>
            <text x="140" y="48" font-size="6.7" fill="#334155">• Ghi TraceStep: PV, Cut, N/Q/P, Heat</text>
            <text x="140" y="60" font-size="6.7" font-weight="600" fill="#2b6cb0">• Chuẩn hóa dấu góc nhìn (MAX/MIN)</text>
            <text x="140" y="72" font-size="6.6" fill="#0f766e">• TT mới cho L3 &amp; cặp (path, leaf_v)</text>

            <line x1="274" y1="43" x2="294" y2="43" stroke="#475569" stroke-width="1.2" marker-end="url(#au)"/>

            <!-- Col 3: 3 Main UI Tabs -->
            <rect x="296" y="8" width="118" height="22" rx="5" fill="#f8fafc" stroke="#94a3b8"/>
            <text x="355" y="22" text-anchor="middle" font-size="7.3" font-weight="800" fill="#1e3a5f">Tab 1 · PLAY &amp; REPLAY</text>

            <rect x="296" y="34" width="118" height="24" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
            <text x="355" y="49" text-anchor="middle" font-size="7.3" font-weight="800" fill="#1e3a8a">Tab 2 · ANALYSIS [T]</text>

            <rect x="296" y="62" width="118" height="22" rx="5" fill="#f8fafc" stroke="#94a3b8"/>
            <text x="355" y="76" text-anchor="middle" font-size="7.3" font-weight="800" fill="#1e3a5f">Tab 3 · EXPERIMENT (8/8)</text>

            <!-- Bottom comparison: 2 Visualizer Modes -->
            <rect x="6" y="96" width="198" height="82" rx="8" fill="#f4fbf7" stroke="#16a34a" stroke-width="1.3"/>
            <rect x="14" y="102" width="128" height="15" rx="4" fill="#15803d"/>
            <text x="78" y="112" text-anchor="middle" font-size="7.1" font-weight="800" fill="#fff">CHẾ ĐỘ CƠ BẢN (MẶC ĐỊNH)</text>
            <text x="14" y="129" font-size="6.9" fill="#1e293b">• Tối ưu tuyệt đối cho máy yếu (0 overhead).</text>
            <text x="14" y="141" font-size="6.9" fill="#334155">• Vẽ cây tĩnh sắc nét theo đúng từng bước</text>
            <text x="14" y="152" font-size="6.9" fill="#334155">  TraceStep; đổi trực tiếp tại Cài đặt &rarr; Mô phỏng AI.</text>
            <text x="14" y="166" font-size="6.9" font-weight="700" fill="#15803d">• Đủ chú thích màu trạng thái cho mọi cấp AI.</text>

            <rect x="214" y="96" width="200" height="82" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.3"/>
            <rect x="222" y="102" width="138" height="15" rx="4" fill="#2b6cb0"/>
            <text x="291" y="112" text-anchor="middle" font-size="7.1" font-weight="800" fill="#fff">CHẾ ĐỘ NÂNG CAO (ONE-SHOT)</text>
            <text x="222" y="129" font-size="6.9" fill="#1e293b">• Luồng sáng hữu hạn (One-Shot Flow): dừng</text>
            <text x="222" y="140" font-size="6.9" fill="#334155">  hẳn khi bước kết thúc, không nhấp nháy vô hạn.</text>
            <text x="222" y="152" font-size="6.9" fill="#334155">• MCTS chạy 2 tầng (Root&rarr;Con&rarr;Cháu&rarr;Backprop).</text>
            <text x="222" y="166" font-size="6.9" font-weight="700" fill="#2b6cb0">• α-β mở dần trái&rarr;phải: Chờ &rarr; Đang dò &rarr; CUT.</text>

            <!-- Performance & Fidelity footer -->
            <rect x="6" y="186" width="408" height="44" rx="7" fill="#edf3fa" stroke="#93b4d8" stroke-width="1.2"/>
            <text x="16" y="202" font-size="7.4" font-weight="800" fill="#1e3a5f">KIỂM ĐỊNH ĐỒ HỌA &amp; HIỆU NĂNG (tests/test_ui_logic.py):</text>
            <text x="16" y="216" font-size="6.9" fill="#334155">• Font Cache + Board Overlay tái dùng (416×416) &rarr; ~7–8.5 ms/frame (&gt;115 FPS headroom).</text>
            <text x="16" y="226" font-size="6.9" font-weight="600" fill="#2b6cb0">• Toàn bộ 8/8 biểu đồ Tab Experiment đồng bộ Dark Slate, không còn lóe nền trắng.</text>
          </svg>
        </div>
        <div style="flex:0.7;">
          <div class="panel-gray" style="height:100%;">
            <div class="sub-h" style="margin-top:0;">Nguyên tắc "Single Source of Truth"</div>
            <p>Mọi hình ảnh trong <b>Mô phỏng tư duy AI</b> đều trích xuất từ kết quả chạy thật của từng tác tử (không dựng dữ liệu giả):</p>
            <ul>
              <li><b>L2:</b> Phễu 6 Tiers + phân rã Static/Center/SEE + Xung đột luật.</li>
              <li><b>L3:</b> Cây α-β 2 tầng theo <span class="mono">ROOT Trắng MAX / Đen MIN</span>.</li>
              <li><b>L4 / L7 / L8:</b> Cây MCTS 2 tầng (xanh lá: dẫn đầu, vàng: đang dò, xanh dương: đã thăm <span class="mono">N&gt;0</span>, xám: <span class="mono">N=0</span>).</li>
              <li><b>L5:</b> Heatmap Policy 8×8 + thanh xác suất Top-6 + Value <span class="mono">v̂</span>.</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  </div>
  <div class="page-footer">
    <span>Dự án 101_TTNTNC — Kiến trúc Cấp 8 (Self-Play + Arena Gating) &amp; Giao diện Desktop V2.0</span>
    <span>Trang 7 / 8</span>
  </div>
</div>
"""


def page_8_experiments_and_summary() -> str:
    return r"""
<div class="page">
  <div class="sheet-frame">
    <div class="header-row">
      <div>
        <div class="title-main">GIAO THỨC KIỂM ĐỊNH, KẾT QUẢ &amp; TỔNG KẾT RQ1–RQ4</div>
        <div class="title-sub">Tổng hợp định lượng từ 4,200 ván Round-Robin 7×7, Ablation 1 &amp; 2 và trả lời 4 Câu hỏi Nghiên cứu của đề tài</div>
      </div>
      <div class="badge-pill accent">THỰC NGHIỆM · RQ1–RQ4</div>
    </div>

    <div class="ribbon">
      Nguồn dữ liệu thực nghiệm tái lập 100%: results/round_robin_200/summary_7x7_200.json · results/ablation1/ · results/ablation2/ (50 khai cuộc đối xứng 2 màu)
    </div>

    <!-- Two side-by-side SVG Charts -->
    <div class="two-col" style="flex:0 0 auto;">
      <!-- Chart 1: Round-Robin 7x7 Score & Elo -->
      <div class="svg-wrap" style="flex:1.05; padding:6px;">
        <svg viewBox="0 0 340 218" xmlns="http://www.w3.org/2000/svg">
          <text x="10" y="15" font-size="8.4" font-weight="800" fill="#0f172a">1. BẢNG XẾP HẠNG ROUND-ROBIN 7×7 (4,200 VÁN)</text>
          <text x="10" y="26" font-size="6.8" fill="#64748b">200 ván/cặp · 50 khai cuộc đối xứng 2 màu · Tỷ lệ điểm (%) &amp; Elo</text>

          <!-- L3: 92.04% -->
          <text x="8" y="48" font-size="7.4" font-weight="800" fill="#1e3a5f">L3 Alpha-Beta</text>
          <rect x="86" y="38" width="190" height="14" rx="3" fill="#e8eef6"/>
          <rect x="86" y="38" width="175" height="14" rx="3" fill="#3b5b84"/>
          <text x="282" y="48" font-size="7.3" font-weight="800" fill="#1e3a5f">92.0% · 1699</text>

          <!-- L7: 72.29% -->
          <text x="8" y="72" font-size="7.4" font-weight="800" fill="#1e3a8a">L7 Guided PUCT</text>
          <rect x="86" y="62" width="190" height="14" rx="3" fill="#e2e8f0"/>
          <rect x="86" y="62" width="137" height="14" rx="3" fill="#1d4ed8"/>
          <text x="282" y="72" font-size="7.3" font-weight="800" fill="#1d4ed8">72.3% · 1459</text>

          <!-- L8: 72.21% -->
          <text x="8" y="96" font-size="7.4" font-weight="800" fill="#1e3a8a">L8 Self-Play</text>
          <rect x="86" y="86" width="190" height="14" rx="3" fill="#e2e8f0"/>
          <rect x="86" y="86" width="137" height="14" rx="3" fill="#2563eb"/>
          <text x="282" y="96" font-size="7.3" font-weight="800" fill="#2563eb">72.2% · 1458</text>

          <!-- L2: 57.33% -->
          <text x="8" y="120" font-size="7.4" font-weight="700" fill="#334155">L2 Heuristic</text>
          <rect x="86" y="110" width="190" height="14" rx="3" fill="#e2e8f0"/>
          <rect x="86" y="110" width="109" height="14" rx="3" fill="#475569"/>
          <text x="282" y="120" font-size="7.3" font-weight="700" fill="#334155">57.3% · 1301</text>

          <!-- L5: 31.87% -->
          <text x="8" y="144" font-size="7.4" font-weight="700" fill="#334155">L5 ResNet (0-ply)</text>
          <rect x="86" y="134" width="190" height="14" rx="3" fill="#e2e8f0"/>
          <rect x="86" y="134" width="61" height="14" rx="3" fill="#64748b"/>
          <text x="282" y="144" font-size="7.3" font-weight="700" fill="#475569">31.9% · 1007</text>

          <!-- L4: 18.92% -->
          <text x="8" y="168" font-size="7.4" font-weight="700" fill="#64748b">L4 MCTS UCT</text>
          <rect x="86" y="158" width="190" height="14" rx="3" fill="#e2e8f0"/>
          <rect x="86" y="158" width="36" height="14" rx="3" fill="#94a3b8"/>
          <text x="282" y="168" font-size="7.3" font-weight="700" fill="#64748b">18.9% · 841</text>

          <!-- L1: 5.33% -->
          <text x="8" y="192" font-size="7.4" font-weight="700" fill="#94a3b8">L1 Random</text>
          <rect x="86" y="182" width="190" height="14" rx="3" fill="#e2e8f0"/>
          <rect x="86" y="182" width="10" height="14" rx="3" fill="#cbd5e1"/>
          <text x="282" y="192" font-size="7.3" font-weight="700" fill="#94a3b8">5.3% · 635</text>

          <!-- 50% vertical reference -->
          <line x1="181" y1="34" x2="181" y2="202" stroke="#dc2626" stroke-width="0.9" stroke-dasharray="3,2"/>
          <text x="181" y="212" text-anchor="middle" font-size="6.4" fill="#dc2626">Mốc 50%</text>
        </svg>
      </div>

      <!-- Chart 2: Ablation 2A Sensitivity Curve (PUCT vs UCT) -->
      <div class="svg-wrap" style="flex:0.95; padding:6px;">
        <svg viewBox="0 0 320 218" xmlns="http://www.w3.org/2000/svg">
          <text x="10" y="15" font-size="8.4" font-weight="800" fill="#0f172a">2. ABLATION 2A: ĐỘ NHẠY SỐ MÔ PHỎNG (VS L2)</text>
          <text x="10" y="26" font-size="6.8" fill="#64748b">Tỷ lệ điểm (%) khi tăng ngân sách từ 50 &rarr; 1,000 sims (50 ván/mốc)</text>

          <line x1="36" y1="40" x2="36" y2="184" stroke="#334155" stroke-width="1.1"/>
          <line x1="36" y1="184" x2="306" y2="184" stroke="#334155" stroke-width="1.1"/>

          <line x1="36" y1="148" x2="306" y2="148" stroke="#e2e8f0" stroke-width="0.8"/>
          <line x1="36" y1="112" x2="306" y2="112" stroke="#dc2626" stroke-width="0.8" stroke-dasharray="3,2"/>
          <line x1="36" y1="76" x2="306" y2="76" stroke="#e2e8f0" stroke-width="0.8"/>
          <line x1="36" y1="40" x2="306" y2="40" stroke="#e2e8f0" stroke-width="0.8"/>

          <text x="31" y="187" text-anchor="end" font-size="6.6" fill="#64748b">0%</text>
          <text x="31" y="151" text-anchor="end" font-size="6.6" fill="#64748b">25%</text>
          <text x="31" y="115" text-anchor="end" font-size="6.6" fill="#dc2626">50%</text>
          <text x="31" y="79" text-anchor="end" font-size="6.6" fill="#64748b">75%</text>
          <text x="31" y="43" text-anchor="end" font-size="6.6" fill="#64748b">100%</text>

          <text x="52" y="196" text-anchor="middle" font-size="6.8" fill="#334155">50</text>
          <text x="100" y="196" text-anchor="middle" font-size="6.8" fill="#334155">100</text>
          <text x="148" y="196" text-anchor="middle" font-size="6.8" fill="#334155">200</text>
          <text x="196" y="196" text-anchor="middle" font-size="6.8" fill="#334155">400</text>
          <text x="244" y="196" text-anchor="middle" font-size="6.8" fill="#334155">800</text>
          <text x="292" y="196" text-anchor="middle" font-size="6.8" fill="#334155">1000</text>
          <text x="172" y="210" text-anchor="middle" font-size="6.8" font-weight="700" fill="#475569">Số lượt mô phỏng (N_sim)</text>

          <!-- PUCT L7 line: 62%, 73%, 84%, 79%, 85%, 86% -->
          <polyline points="52,95 100,79 148,63 196,70 244,62 292,60" fill="none" stroke="#1d4ed8" stroke-width="2.2"/>
          <circle cx="52" cy="95" r="3.5" fill="#1d4ed8"/><text x="52" y="88" text-anchor="middle" font-size="6.5" font-weight="800" fill="#1d4ed8">62%</text>
          <circle cx="100" cy="79" r="3.5" fill="#1d4ed8"/><text x="100" y="72" text-anchor="middle" font-size="6.5" font-weight="800" fill="#1d4ed8">73%</text>
          <circle cx="148" cy="63" r="3.5" fill="#1d4ed8"/><text x="148" y="55" text-anchor="middle" font-size="6.5" font-weight="800" fill="#1d4ed8">84%</text>
          <circle cx="196" cy="70" r="3.5" fill="#1d4ed8"/><text x="196" y="83" text-anchor="middle" font-size="6.5" font-weight="800" fill="#1d4ed8">79%</text>
          <circle cx="244" cy="62" r="3.5" fill="#1d4ed8"/><text x="244" y="54" text-anchor="middle" font-size="6.5" font-weight="800" fill="#1d4ed8">85%</text>
          <circle cx="292" cy="60" r="3.5" fill="#1d4ed8"/><text x="292" y="52" text-anchor="middle" font-size="6.5" font-weight="800" fill="#1d4ed8">86%</text>

          <!-- UCT L4 line: 0% -> 2% -->
          <polyline points="52,184 100,184 148,183 196,182 244,182 292,181" fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="4,2"/>
          <circle cx="52" cy="184" r="3" fill="#64748b"/>
          <circle cx="292" cy="181" r="3" fill="#64748b"/>
          <text x="266" y="174" text-anchor="middle" font-size="6.6" font-weight="700" fill="#475569">L4 UCT (0%&rarr;2%)</text>

          <!-- Legend -->
          <rect x="44" y="122" width="118" height="32" rx="4" fill="#f8fafc" stroke="#cbd5e1"/>
          <line x1="50" y1="132" x2="64" y2="132" stroke="#1d4ed8" stroke-width="2.2"/>
          <text x="69" y="135" font-size="6.6" font-weight="700" fill="#1e3a8a">L7 Guided PUCT</text>
          <line x1="50" y1="145" x2="64" y2="145" stroke="#64748b" stroke-width="1.8" stroke-dasharray="3,2"/>
          <text x="69" y="148" font-size="6.6" font-weight="700" fill="#475569">L4 Vanilla UCT</text>
        </svg>
      </div>
    </div>

    <!-- 4 Research Questions Summary Table -->
    <div class="panel-white">
      <div class="sec-h">3. Tổng kết trả lời 4 Câu hỏi Nghiên cứu (RQ1–RQ4) của Dự án 101_TTNTNC</div>
      <table>
        <thead>
          <tr>
            <th style="width:10%;">Câu hỏi</th>
            <th style="width:32%;">Trọng tâm kiểm định</th>
            <th style="width:58%;">Kết luận định lượng từ thực nghiệm 101_TTNTNC</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><b>RQ1</b></td>
            <td>Policy Prior &amp; Value Head đóng góp gì cho MCTS?</td>
            <td><b>Cộng hưởng bắt buộc:</b> L7 (Full PUCT) thắng L5 (Policy-only) <b>94.5%</b> và thắng Value-Only MCTS <b>96.5%</b> (+452 Elo so với L5, +618 Elo so với L4 UCT).</td>
          </tr>
          <tr>
            <td><b>RQ2</b></td>
            <td>Cắt tỉa α-β/TT và Quiescence xử lý Horizon Effect ra sao?</td>
            <td>Move Ordering + TT cắt giảm <b>96.2% số nút</b> (51,495 &rarr; 1,968 nút); <b>Quiescence Search</b> nâng tỷ lệ giải đúng WAC-50 từ <b>50% &rarr; 72% (d=3)</b> và <b>86% (d=4)</b>.</td>
          </tr>
          <tr>
            <td><b>RQ3</b></td>
            <td>Lợi ích biên khi tăng ngân sách mô phỏng MCTS?</td>
            <td>L7 PUCT tăng mạnh từ <b>62% (50 sims) &rarr; 84% (200 sims)</b> rồi dần bão hòa quanh <b>85–86% (800–1000 sims)</b> trong khi độ trễ tăng tuyến tính (<i>diminishing returns</i>).</td>
          </tr>
          <tr>
            <td><b>RQ4</b></td>
            <td>Sự khác biệt phong cách giữa Cổ điển và Học sâu?</td>
            <td>Nhóm Học sâu (<b>L5/L7/L8</b>) nhập thành rất cao (<b>85.8–86.2%</b>) và chơi ván dài chiến lược (~82.5 plies); <b>L3</b> sắc bén chiến thuật, kết liễu nhanh (~56.5 plies, Castling 67.3%).</td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Synthesis Box (100% project design & next engineering roadmap) -->
    <div class="panel-dark">
      <div style="font-size:9.0pt; font-weight:800; color:#1e3a5f; margin-bottom:4px;">4. TỔNG KẾT THIẾT KẾ &amp; HƯỚNG PHÁT TRIỂN KỸ THUẬT CHO 101_TTNTNC</div>
      <p style="color:#334155;">
        Hệ thống <b>101_TTNTNC</b> đã hoàn thiện trọn vẹn từ kiến trúc lõi <span class="mono">Clean Architecture</span>, đường ống dữ liệu <span class="mono">ETL memmap</span>, đủ <b>8 cấp độ tác tử (L1–L8)</b>, khung thi đấu thống kê <b>4,200 ván</b> đến <b>Desktop UI V2.0</b> trực quan hóa luồng suy nghĩ thật. Thực nghiệm chứng minh rõ sự đánh đổi thực tế trên phần cứng cá nhân: <b>(1)</b> <span class="mono">L3 Alpha-Beta + QS</span> tối ưu cho chiến thuật sắc bén (Elo 1699, 528ms); <b>(2)</b> <span class="mono">L7/L8 PUCT</span> phát huy thế mạnh chiến lược dài hạn nhờ kết hợp mạng ResNet 4.66M tham số (Elo 1459); <b>(3)</b> Để nâng sức cờ nhánh Học sâu vượt L3 ở phiên bản kế tiếp, lộ trình trực tiếp gồm mở rộng thân mạng lên 10–12 ResBlocks, tăng tốc suy luận ONNX/TensorRT và chạy Self-Play đa tiến trình nhiều vòng hơn.
      </p>
    </div>

    <div class="panel-gray" style="padding:6px 10px;">
      <div class="sub-h" style="margin-top:0;">Hệ thống Tài liệu Kỹ thuật &amp; Tái lập Nội bộ Dự án</div>
      <ul style="font-size:7.1pt;">
        <li><span class="mono">docs/PROMPT_AND_FILE_SPEC.md</span> — Đặc tả Clean Architecture, ranh giới thư viện và hợp đồng API <span class="mono">GameEnv / BaseAgent</span>.</li>
        <li><span class="mono">docs/DATASET_SPEC.md</span> &amp; <span class="mono">docs/DECISIONS.md</span> — Quy trình ETL Lichess Elite, Tensor 18 kênh và 9 quyết định kiến trúc đóng băng (<span class="mono">ADR-01..ADR-09</span>).</li>
        <li><span class="mono">docs/EXPERIMENT_PROTOCOL.md</span> &amp; <span class="mono">docs/VERSION_2_UPGRADES.md</span> — Giao thức Round-Robin/Ablation và đặc tả Desktop UI V2.0 (Tab Analysis &amp; Mô phỏng tư duy AI).</li>
        <li><span class="mono">scripts/reproduce_experiment.py</span> &amp; <span class="mono">scripts/build_architecture_pdf.py</span> — Tái tạo toàn bộ 8 biểu đồ Dark Theme và tệp PDF kiến trúc này.</li>
      </ul>
    </div>
  </div>
  <div class="page-footer">
    <span>Dự án 101_TTNTNC — Giao thức Kiểm định, Kết quả Định lượng &amp; Tổng kết Hệ thống</span>
    <span>Trang 8 / 8</span>
  </div>
</div>
"""


def build_html() -> str:
    pages = "\n".join(
        [
            page_1_system_overview(),
            page_2_classical_l1_l2(),
            page_3_level3_alphabeta(),
            page_4_level4_and_level6(),
            page_5_level5_resnet(),
            page_6_level7_puct(),
            page_7_level8_and_ui_v2(),
            page_8_experiments_and_summary(),
        ]
    )
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <title>101_TTNTNC — Kiến trúc Hệ thống Game AI Cờ vua Đa cấp độ</title>
  <style>{CSS}</style>
</head>
<body>
{pages}
</body>
</html>
"""


def find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    for name in ("msedge", "chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise FileNotFoundError("Không tìm thấy Microsoft Edge hoặc Google Chrome để xuất PDF.")


def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    html_text = build_html()
    TMP_HTML.write_text(html_text, encoding="utf-8")

    browser = find_browser()
    file_url = TMP_HTML.resolve().as_uri()
    with tempfile.TemporaryDirectory(prefix="pdf_profile_") as tmp_profile:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "--no-pdf-header-footer",
            f"--user-data-dir={tmp_profile}",
            f"--print-to-pdf={OUT_PDF.resolve()}",
            file_url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"Xuất PDF thất bại (code={proc.returncode}): {proc.stderr}")

    TMP_HTML.unlink(missing_ok=True)
    size_kb = OUT_PDF.stat().st_size / 1024.0
    print(f"OK: Đã xuất {OUT_PDF} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
