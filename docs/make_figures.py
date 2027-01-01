#!/usr/bin/env python
"""Generate publication-ready PNG (+ SVG) figures for report.pdf from results/*.json."""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
SCALE = 2


def _font(size: int, bold: bool = False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(name, size * SCALE)
    except OSError:
        return ImageFont.load_default()


def _text(draw, x, y, txt, size=12, bold=False, color="#0f172a", anchor="la"):
    draw.text((x * SCALE, y * SCALE), txt, font=_font(size, bold), fill=color, anchor=anchor)


def _rect(draw, x, y, w, h, fill=None, outline=None, width=1.5, radius=0):
    box = [x * SCALE, y * SCALE, (x + w) * SCALE, (y + h) * SCALE]
    if radius > 0:
        draw.rounded_rectangle(box, radius=radius * SCALE, fill=fill, outline=outline, width=int(round(width * SCALE)))
    else:
        draw.rectangle(box, fill=fill, outline=outline, width=int(round(width * SCALE)))


def _line(draw, x1, y1, x2, y2, fill="#334155", width=1.5):
    draw.line([x1 * SCALE, y1 * SCALE, x2 * SCALE, y2 * SCALE], fill=fill, width=int(round(width * SCALE)))


def _arrow(draw, x1, y1, x2, y2, fill="#334155", width=1.8):
    _line(draw, x1, y1, x2, y2, fill=fill, width=width)
    dx, dy = x2 - x1, y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    ah, aw = 8, 4.5
    pts = [
        (x2 * SCALE, y2 * SCALE),
        ((x2 - ah * ux + aw * px) * SCALE, (y2 - ah * uy + aw * py) * SCALE),
        ((x2 - ah * ux - aw * px) * SCALE, (y2 - ah * uy - aw * py) * SCALE),
    ]
    draw.polygon(pts, fill=fill)


def _new_canvas(w: int, h: int):
    img = Image.new("RGB", (w * SCALE, h * SCALE), "#ffffff")
    return img, ImageDraw.Draw(img)


def make_architecture_diagram():
    w, h = 980, 430
    img, d = _new_canvas(w, h)
    _text(d, w / 2, 24, "Dvikaal BatchedEngine: One step(arrivals, emit) Execution Cycle", size=17, bold=True, anchor="mm")

    def box(x, y, bw, bh, title, lines, fill="#f8fafc", stroke="#475569", tcol="#0f172a"):
        _rect(d, x, y, bw, bh, fill=fill, outline=stroke, width=1.8, radius=8)
        _text(d, x + bw / 2, y + 18, title, size=12.5, bold=True, color=tcol, anchor="mm")
        for i, line in enumerate(lines):
            _text(d, x + bw / 2, y + 39 + i * 17, line, size=11, color="#334155", anchor="mm")

    box(22, 65, 178, 88, "1. Admit FIFO", ["Enqueue arrivals", "Admit up to max_active=8", "Excess stays queued"], "#eef2ff", "#4f46e5", "#312e81")
    box(238, 65, 226, 88, "2. Batched Decode", ["Gather active DECODE KV", "Left-pad to max_ctx", "1 pass (SDPBackend.MATH)"], "#ecfdf5", "#059669", "#064e3b")
    box(504, 65, 212, 88, "3. Single Sync Check", ["Compute argmax(dim=-1)", "Flag top1 - top2 < 0.06", "(1 host sync per step)"], "#fffbeb", "#d97706", "#78350f")

    _arrow(d, 200, 109, 238, 109)
    _arrow(d, 464, 109, 504, 109)

    box(758, 48, 200, 86, "Confident (>= 0.06)", ["_FastCache slice views", "(no .clone() / update())", "emit(rid, tok)"], "#ecfdf5", "#059669", "#064e3b")
    box(758, 148, 200, 86, "Low Margin (< 0.06)", ["Re-run B=1 forward()", "on pre-step KV cache", "emit(rid, exact_tok)"], "#fef2f2", "#dc2626", "#7f1d1d")

    _arrow(d, 716, 90, 758, 90)
    _text(d, 737, 79, ">=0.06", size=10.5, bold=True, color="#065f46", anchor="mm")
    _line(d, 610, 153, 610, 192, width=1.8)
    _arrow(d, 610, 192, 758, 192)
    _text(d, 684, 181, "<0.06 (6-9/trace)", size=10.5, bold=True, color="#991b1b", anchor="mm")

    box(238, 265, 315, 96, "4. Oldest Active Prefill (FIFO)", [
        "Run 1 chunk <= 128 tokens for oldest PREFILL",
        "Skip unused logits (logits_to_keep=1)",
        "Final chunk: commit 1st token -> DECODE",
    ], "#f0f9ff", "#0284c7", "#0c4a6e")

    box(608, 265, 315, 96, "5. Lifecycle & Isolation", [
        "EOS is ordinary until output_tokens reached",
        "When emitted == output_tokens: cache = None",
        "Fresh engine & empty KV state per replay",
    ], "#f8fafc", "#64748b", "#0f172a")

    _line(d, 958, 90, 968, 90, fill="#64748b", width=1.5)
    _line(d, 958, 192, 968, 192, fill="#64748b", width=1.5)
    _line(d, 968, 90, 968, 248, fill="#64748b", width=1.5)
    _line(d, 968, 248, 395, 248, fill="#64748b", width=1.5)
    _arrow(d, 395, 248, 395, 265, fill="#64748b", width=1.5)
    _arrow(d, 553, 313, 608, 313)

    _text(d, w / 2, 398, "Ablation variant disables only Step 2 (batch_decode=False), keeping Steps 1, 4, and 5 identical.", size=11.5, color="#475569", anchor="mm")
    img.save(OUT / "fig1_architecture.png")


def make_latency_comparison(summary: dict):
    w, h = 980, 420
    img, d = _new_canvas(w, h)
    _text(d, w / 2, 24, "Colab T4 Latency Comparison (Median of 3 Trials, 100% Exact)", size=16.5, bold=True, anchor="mm")

    colors = {"baseline": "#94a3b8", "ablation": "#f59e0b", "optimized": "#10b981"}
    labels = {
        "baseline": "Baseline (FIFO, unbatched)",
        "ablation": "Ablation (unbatched + logits_to_keep)",
        "optimized": "Optimized (Batched + MATH + vm=0.06)",
    }
    lx = 110
    for v in ("baseline", "ablation", "optimized"):
        _rect(d, lx, 44, 14, 14, fill=colors[v], radius=3)
        _text(d, lx + 20, 51, labels[v], size=11.5, anchor="lm")
        lx += 235 if v != "ablation" else 285

    def panel(x0, y0, pw, ph, title, groups, max_y, ticks, unit, ref_line=None):
        _text(d, x0 + pw / 2, y0 - 14, title, size=13.5, bold=True, anchor="mm")
        for yt in ticks:
            yy = y0 + ph - (yt / max_y) * ph
            _line(d, x0, yy, x0 + pw, yy, fill="#e2e8f0", width=1)
            _text(d, x0 - 8, yy, f"{yt:,}", size=10.5, color="#64748b", anchor="rm")
        _line(d, x0, y0, x0, y0 + ph, fill="#475569", width=1.4)
        _line(d, x0, y0 + ph, x0 + pw, y0 + ph, fill="#475569", width=1.4)
        if unit:
            _text(d, x0, y0 - 30, unit, size=10.5, color="#64748b", anchor="lm")

        if ref_line is not None:
            ry = y0 + ph - (ref_line[0] / max_y) * ph
            for sx in range(int(x0), int(x0 + pw), 10):
                _line(d, sx, ry, min(sx + 6, x0 + pw), ry, fill="#0f766e", width=1.5)
            _text(d, x0 + pw - 2, ry - 9, ref_line[1], size=10.5, bold=True, color="#0f766e", anchor="rm")

        gw = pw / len(groups)
        bw, gap = 34, 8
        for gi, (gname, vals, badge) in enumerate(groups):
            gx = x0 + gi * gw + gw / 2
            sx = gx - (3 * bw + 2 * gap) / 2
            for vi, vname in enumerate(("baseline", "ablation", "optimized")):
                val = vals[vname]
                bh = (val / max_y) * ph
                bx = sx + vi * (bw + gap)
                by = y0 + ph - bh
                _rect(d, bx, by, bw, bh, fill=colors[vname], radius=3)
                txt = f"{val:.0f}" if val >= 100 else f"{val:.1f}"
                _text(d, bx + bw / 2, by - 9, txt, size=10.5, bold=True, anchor="mm")
            _text(d, gx, y0 + ph + 16, gname, size=12, bold=True, anchor="mm")
            if badge:
                _text(d, gx, y0 + ph + 33, badge, size=11, bold=True, color="#047857", anchor="mm")

    bm, pm = summary["burst"], summary["pressure"]
    panel(
        75, 110, 385, 250, "Burst Workload (12 requests)",
        [
            ("p95 TTFT", {v: bm[v]["median"]["ttft_p95_ms"] for v in ("baseline", "ablation", "optimized")}, "2.55x faster (20/20 cap)"),
            ("Makespan", {v: bm[v]["median"]["makespan_ms"] for v in ("baseline", "ablation", "optimized")}, "39.4% of baseline (<=125%)"),
        ],
        15000, [0, 3000, 6000, 9000, 12000, 15000], "ms",
    )
    panel(
        540, 110, 200, 250, "Pressure Primary",
        [("p95 Worst Gap", {v: pm[v]["median"]["worst_gap_p95_ms"] for v in ("baseline", "ablation", "optimized")}, "2.56x faster (20/20 cap)")],
        500, [0, 100, 200, 300, 400, 500], "ms",
        ref_line=(pm["baseline"]["median"]["worst_gap_p95_ms"] / 2.0, "2x cap: 220"),
    )
    panel(
        800, 110, 160, 250, "Pressure Guard",
        [("Makespan", {v: pm[v]["median"]["makespan_ms"] for v in ("baseline", "ablation", "optimized")}, "46.6% (<=125%)")],
        16000, [0, 4000, 8000, 12000, 16000], "ms",
    )
    img.save(OUT / "fig2_latency_comparison.png")


def make_profile_breakdown(profile: dict):
    w, h = 940, 420
    img, d = _new_canvas(w, h)
    _text(d, w / 2, 22, "CUDA-Event GPU Time & Decode Forward Count (results/profile.json)", size=16.5, bold=True, anchor="mm")

    leg = [
        ("#3b82f6", "Decode GPU (single / fallback)"),
        ("#10b981", "Batched Decode GPU"),
        ("#cbd5e1", "Prefill GPU (128-tok chunks)"),
    ]
    lx = 155
    for col, txt in leg:
        _rect(d, lx, 40, 14, 14, fill=col, radius=3)
        _text(d, lx + 20, 47, txt, size=11.5, anchor="lm")
        lx += 225

    bd = profile["burst"]["baseline"]["by_shape"]["decode:1"]["gpu_ms_mean"]
    pd = profile["pressure"]["baseline"]["by_shape"]["decode:1"]["gpu_ms_mean"]
    bp = profile["burst"]["baseline"]["by_shape"]["prefill:128"]["gpu_ms_mean"]
    pp = profile["pressure"]["baseline"]["by_shape"]["prefill:128"]["gpu_ms_mean"]
    _text(
        d,
        w / 2,
        69,
        f"Baseline per-forward mean: decode:1 = {bd:.1f} ms (Burst) / {pd:.1f} ms (Pressure)  |  prefill:128 = {bp:.1f}-{pp:.1f} ms",
        size=11,
        color="#475569",
        anchor="mm",
    )

    def panel(x0, y0, pw, ph, title, wdata):
        max_y = 18000
        _text(d, x0 + pw / 2, y0 - 20, title, size=13.5, bold=True, anchor="mm")
        for yt in (0, 4500, 9000, 13500, 18000):
            yy = y0 + ph - (yt / max_y) * ph
            _line(d, x0, yy, x0 + pw, yy, fill="#e2e8f0", width=1)
            _text(d, x0 - 8, yy, f"{yt/1000:.1f}s" if yt % 1000 else f"{yt//1000}s", size=10.5, color="#64748b", anchor="rm")
        _line(d, x0, y0, x0, y0 + ph, fill="#475569", width=1.4)
        _line(d, x0, y0 + ph, x0 + pw, y0 + ph, fill="#475569", width=1.4)

        bw, step = 68, pw / 3
        for idx, v in enumerate(("baseline", "ablation", "optimized")):
            dd = wdata[v]
            g = dd["gpu_ms_by_kind"]
            segs = [(g.get("decode_batch", 0.0), "#10b981"), (g.get("decode", 0.0), "#3b82f6"), (g.get("prefill", 0.0), "#cbd5e1")]
            tot = sum(s[0] for s in segs)
            cx = x0 + idx * step + step / 2
            bx = cx - bw / 2
            cur_y = y0 + ph
            for val, col in segs:
                if val <= 0:
                    continue
                sh = (val / max_y) * ph
                cur_y -= sh
                _rect(d, bx, cur_y, bw, sh, fill=col, outline="#ffffff", width=0.8)

            dfwd = dd["forwards"]["decode"]
            fb = dd.get("margin_fallbacks", 0)
            sub = f"{dfwd} dec fwds" + (f" ({fb} fb)" if fb else "")
            _text(d, cx, cur_y - 22, f"{tot/1000:.2f}s", size=11.5, bold=True, anchor="mm")
            _text(d, cx, cur_y - 8, sub, size=10, color="#334155", anchor="mm")
            _text(d, cx, y0 + ph + 16, v, size=12, bold=True, anchor="mm")

    panel(75, 118, 375, 250, "Burst GPU Time Breakdown", profile["burst"])
    panel(515, 118, 375, 250, "Pressure GPU Time Breakdown", profile["pressure"])
    img.save(OUT / "fig3_profile_gpu_breakdown.png")


def make_pressure_gap_trace(practice: dict):
    w, h = 940, 410
    img, d = _new_canvas(w, h)
    p = practice["workloads"]["pressure"]
    c_base = p["baseline"]["trials"][2]["commit_ms"]["s0"]
    c_opt = p["optimized"]["trials"][2]["commit_ms"]["s0"]
    g_base = [b - a for a, b in zip(c_base, c_base[1:])]
    g_opt = [b - a for a, b in zip(c_opt, c_opt[1:])]

    _text(d, w / 2, 24, "Streaming Pressure Trace: Inter-Token Gaps on Steady Stream s0 (Median Trial)", size=16, bold=True, anchor="mm")

    x0, y0, pw, ph = 80, 75, 815, 265
    max_y = 480
    for yt in (0, 100, 200, 300, 400):
        yy = y0 + ph - (yt / max_y) * ph
        _line(d, x0, yy, x0 + pw, yy, fill="#e2e8f0", width=1)
        _text(d, x0 - 8, yy, f"{yt} ms", size=10.5, color="#64748b", anchor="rm")
    for xt in (1, 10, 20, 30, 40, 47):
        xx = x0 + ((xt - 1) / 46) * pw
        _text(d, xx, y0 + ph + 16, str(xt), size=10.5, color="#64748b", anchor="mm")

    tx = x0 + (2 / 46) * pw
    for sy in range(y0, y0 + ph, 10):
        _line(d, tx, sy, tx, min(sy + 6, y0 + ph), fill="#f59e0b", width=1.6)
    _text(d, tx + 8, y0 + 14, "4th-token trigger (768-tok prompts arrive)", size=11, bold=True, color="#b45309", anchor="lm")

    _line(d, x0, y0, x0, y0 + ph, fill="#475569", width=1.4)
    _line(d, x0, y0 + ph, x0 + pw, y0 + ph, fill="#475569", width=1.4)
    _text(d, x0 + pw / 2, y0 + ph + 38, "Consecutive Token Pair Index (1 to 47)", size=12, color="#334155", anchor="mm")

    def plot(vals, col):
        pts = [(x0 + (i / 46) * pw, y0 + ph - (v / max_y) * ph) for i, v in enumerate(vals)]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            _line(d, ax, ay, bx, by, fill=col, width=2.4)
        for px, py in pts:
            r = 3.2 * SCALE
            d.ellipse([px * SCALE - r, py * SCALE - r, px * SCALE + r, py * SCALE + r], fill=col)

    plot(g_base, "#64748b")
    plot(g_opt, "#10b981")

    _rect(d, 635, 52, 16, 4, fill="#64748b")
    _text(d, 658, 54, "Baseline (max 427.2 ms on s0)", size=11.5, color="#1e293b", anchor="lm")
    _rect(d, 635, 72, 16, 4, fill="#10b981")
    _text(d, 658, 74, "Optimized (max 172.3 ms on s0)", size=11.5, color="#065f46", anchor="lm")

    img.save(OUT / "fig4_pressure_gap_trace.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Remove any stale incomplete svg from earlier aborted run
    for p in OUT.glob("*.svg"):
        p.unlink()
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    profile = json.loads((ROOT / "results" / "profile.json").read_text(encoding="utf-8"))
    practice = json.loads((ROOT / "results" / "practice.json").read_text(encoding="utf-8"))
    make_architecture_diagram()
    make_latency_comparison(summary)
    make_profile_breakdown(profile)
    make_pressure_gap_trace(practice)
    print("Generated 4 PNG figures in", OUT)


if __name__ == "__main__":
    main()
