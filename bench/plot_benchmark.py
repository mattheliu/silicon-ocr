"""Generate docs/benchmark_linechart.png from bench/results.json + stepped XFUND baselines.

Uses Pillow only (no matplotlib dependency).

Usage:
  python bench/plot_benchmark.py bench/results.json docs/benchmark_linechart.png
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = False):
    cands = (
        [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for p in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size, index=1 if (bold and p.endswith("PingFang.ttc")) else 0)
            except Exception:
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def main() -> int:
    res_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("bench/results.json")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs/benchmark_linechart.png")

    data = json.loads(res_path.read_text(encoding="utf-8"))
    xf = data["xfund"]
    env = data["env_before"]

    cascade_ms = xf["cascade"]["batch50_ms_per_img"]["median"]
    accurate_ms = xf["accurate"]["batch50_ms_per_img"]["median"]
    tiny_ms = xf["tiny"]["batch50_ms_per_img"]["median"]

    cascade_f1 = xf["cascade"]["accuracy_holdout25"]["char_f1"]
    accurate_f1 = xf["accurate"]["accuracy_holdout25"]["char_f1"]
    tiny_f1 = xf["tiny"]["accuracy_holdout25"]["char_f1"]

    stages = [
        ("1. ORT CPU*", "full-res, small", 3850.0, 99.26, (100, 116, 139)),
        ("2. MNN CPU*", "det<=1600, small", 520.0, 99.43, (71, 85, 105)),
        ("3. MNN CPU Cascade*", "det<=1280", 215.0, 99.41, (2, 132, 199)),
        ("4. silicon-ocr Accurate", "CoreML ANE+GPU", accurate_ms, accurate_f1, (124, 58, 237)),
        ("5. silicon-ocr Cascade", "ANE+GPU+CPU", cascade_ms, cascade_f1, (5, 150, 105)),
        ("6. silicon-ocr Tiny", "ANE+GPU", tiny_ms, tiny_f1, (217, 119, 6)),
    ]

    W, H = 1800, 1120
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)

    f_title = _font(32, bold=True)
    f_sub = _font(19, bold=False)
    f_ax = _font(20, bold=True)
    f_lbl = _font(21, bold=True)
    f_tick = _font(17, bold=False)
    f_x1 = _font(18, bold=True)
    f_x2 = _font(15, bold=False)

    load_str = ", ".join(str(v) for v in env["loadavg_1_5_15"])
    title = f"XFUND A4 Stepped Benchmark — {env['chip']} ({env['ram_gb']}GB RAM, macOS {env['macos_version']})"
    subtitle = (
        f"Warmed batch median ({data.get('runs', 5)} runs, loadavg=[{load_str}]) | "
        f"Accuracy: whitespace-stripped multiset Char F1 on 25 holdout pages (no box/order penalty)"
    )
    d.text((W // 2, 34), title, fill=(15, 23, 42), font=f_title, anchor="mt")
    d.text((W // 2, 78), subtitle, fill=(71, 85, 105), font=f_sub, anchor="mt")

    # Plot bounds
    left, right = 150, W - 70
    top1, bot1 = 175, 655
    top2, bot2 = 725, 965
    n = len(stages)
    xs = [int(left + (right - left) * (i + 0.5) / n) for i in range(n)]

    # --- Top panel: log10 latency (30ms .. 8000ms) ---
    ymin_log, ymax_log = math.log10(30.0), math.log10(8000.0)

    def y_lat(ms: float) -> int:
        t = (math.log10(max(ms, 30.0)) - ymin_log) / (ymax_log - ymin_log)
        return int(bot1 - t * (bot1 - top1))

    for tick in (50, 100, 200, 500, 1000, 2000, 5000):
        yy = y_lat(tick)
        d.line([(left, yy), (right, yy)], fill=(226, 232, 240), width=2)
        t_lbl = f"{tick/1000:.0f}s" if tick >= 1000 else f"{tick}ms"
        d.text((left - 16, yy), t_lbl, fill=(71, 85, 105), font=f_tick, anchor="rm")
    d.line([(left, top1), (left, bot1)], fill=(148, 163, 184), width=2)
    d.line([(left, bot1), (right, bot1)], fill=(148, 163, 184), width=2)
    d.text((left, top1 - 24), "Time per A4 page in a 50-page batch (ms, log scale, lower is better)", fill=(15, 23, 42), font=f_ax, anchor="lb")

    pts1: List[Tuple[int, int]] = [(x, y_lat(s[2])) for x, s in zip(xs, stages)]
    d.line(pts1, fill=(15, 23, 42), width=4)
    for idx, ((px, py), s) in enumerate(zip(pts1, stages)):
        col = s[4]
        d.ellipse([px - 10, py - 10, px + 10, py + 10], fill=col, outline=(255, 255, 255), width=3)
        val_txt = f"{s[2]/1000:.2f}s" if s[2] >= 1000 else f"{s[2]:.1f}ms"
        dx = 34 if idx == 1 else 0
        dy = -26 if idx != 3 else -28
        d.text((px + dx, py + dy), val_txt, fill=col, font=f_lbl, anchor="mb")

    # Callout: step 3 -> step 5 keeps det<=1280 and the cascade; the engine changes
    gain = 215.0 / cascade_ms
    bx0, by0, bx1, by1 = 910, 180, 1680, 285
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=12, fill=(236, 253, 245), outline=(5, 150, 105), width=2)
    d.text(
        ((bx0 + bx1) // 2, by0 + 24),
        f"Step 3 -> Step 5 (both det<=1280 + cascade): ~{gain:.1f}x",
        fill=(6, 95, 70),
        font=_font(19, bold=True),
        anchor="mt",
    )
    d.text(
        ((bx0 + bx1) // 2, by0 + 60),
        "Step 3 is an external CPU measurement; Step 5 runs on ANE + GPU, with MNN CPU for long lines",
        fill=(55, 65, 81),
        font=_font(16, bold=False),
        anchor="mt",
    )

    # --- Bottom panel: Holdout-25 Char F1 (98.5% .. 100.0%) ---
    def y_f1(v: float) -> int:
        t = (v - 98.5) / (100.0 - 98.5)
        return int(bot2 - t * (bot2 - top2))

    for tick in (98.5, 99.0, 99.5, 100.0):
        yy = y_f1(tick)
        d.line([(left, yy), (right, yy)], fill=(226, 232, 240), width=2)
        d.text((left - 16, yy), f"{tick:.1f}%", fill=(71, 85, 105), font=f_tick, anchor="rm")
    d.line([(left, top2), (left, bot2)], fill=(148, 163, 184), width=2)
    d.line([(left, bot2), (right, bot2)], fill=(148, 163, 184), width=2)
    d.text((left, top2 - 24), "XFUND Holdout-25 Char F1 (%)", fill=(15, 23, 42), font=f_ax, anchor="lb")

    pts2 = [(x, y_f1(s[3])) for x, s in zip(xs, stages)]
    d.line(pts2, fill=(51, 65, 85), width=3)
    for (px, py), s in zip(pts2, stages):
        d.ellipse([px - 8, py - 8, px + 8, py + 8], fill=s[4], outline=(255, 255, 255), width=2)
        d.text((px, py - 18), f"{s[3]:.2f}%", fill=(30, 41, 59), font=_font(18, bold=True), anchor="mb")

    # X-axis labels
    for px, s in zip(xs, stages):
        d.text((px, bot2 + 20), s[0], fill=(15, 23, 42), font=f_x1, anchor="mt")
        d.text((px, bot2 + 48), s[1], fill=(100, 116, 139), font=f_x2, anchor="mt")

    d.text(
        (W // 2, H - 28),
        "* Steps 1-3: earlier CPU measurements on the same machine and data, hard-coded here and not reproducible from this repository. Steps 4-6: bench/run_benchmark.py.",
        fill=(100, 116, 139),
        font=_font(15, bold=False),
        anchor="mb",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    print(f"Saved chart to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
