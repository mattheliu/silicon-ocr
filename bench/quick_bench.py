"""Fast (~300 ms/trial) developer benchmark with P50/P95, cold-start & RSS, and round-robin 95% CI A/B comparison.

Implements the benchmarking practices discussed in matklad's "Benchmark in Milliseconds" + HN:
  - Target ~200-400 ms per trial (3 realistic synthetic pages) so 10-20 trials finish in seconds.
  - Report P50 (median), P95, min, max, and stage breakdown (det_ms / rec_ms).
  - For A/B comparison (--compare-wheel), run old and new builds ROUND-ROBIN in isolated
    subprocesses (A, B, A, B, ...) to cancel thermal throttling & background load drift, then
    compute the paired speedup ratio with a 95% bootstrap confidence interval.
  - Measure cold start (empty cache vs warm cache) and peak RSS (MB) separately.

Usage:
  # Single build quick check (~10s):
  python bench/quick_bench.py --trials 12

  # Round-robin A/B comparison between two wheels (or venv pythons):
  python bench/quick_bench.py --trials 12 --compare-py /tmp/venv-before/bin/python
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _find_font(size: int = 24):
    for p in (
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_workload_images(out_dir: Path) -> List[str]:
    """Create 3 representative pages (~250-400 ms total in cascade mode):
      1. Dense A4-like CN/EN technical document (~22 lines)
      2. Mixed invoice / form table (~16 lines, triggers some cascade stage-2 lines)
      3. Wide 1MP screenshot (~10 lines)
    """
    paths: List[str] = []

    # Page 1: Dense A4 CN/EN document (1000 x 1400, 22 lines)
    p1 = Image.new("RGB", (1000, 1400), (255, 255, 255))
    d1 = ImageDraw.Draw(p1)
    f1 = _find_font(24)
    lines1 = [
        "Apple Silicon 神经网络引擎静态分桶推理技术白皮书 (v0.1)",
        "1. 背景与架构：检测模型 98.9% 算子调度在 ANE 上运行",
        "Static-shape CoreML MLProgram FP16 eliminates dynamic shape fallback.",
        "2. 级联识别策略：高频简中走 tiny_rec (6,905字)，生僻字走 small_rec",
        "Throughput benchmark on M1/M2/M3/M4 with zero cloud dependencies.",
        "3. 长截图与宽全景自动切块：跨切口旋转框合并与 70% 残片去重",
        "4. EXIF 8 方向自动旋转与透明 PNG 边缘亮度自适应合成策略",
        "项目地址：https://github.com/mattheliu/silicon-ocr | Apache-2.0",
        "关键指标：P50 延迟、P95 尾延迟、配对加速比 95% 置信区间",
        "单张推理零拷贝：预处理与裁剪直接写入 MLMultiArray 内存页",
        "按需懒加载：启动仅验证清单，首次命中再编译对应静态桶模型",
    ] * 2
    for i, txt in enumerate(lines1):
        d1.text((36, 36 + i * 58), f"{i + 1:02d}. {txt}", fill=(18, 18, 18), font=f1)
    f_p1 = out_dir / "page1_a4.jpg"
    p1.save(f_p1, quality=92)
    paths.append(str(f_p1))

    # Page 2: Form with rare/Japanese/mixed chars (960 x 1100, triggers cascade CPU stage-2)
    p2 = Image.new("RGB", (960, 1100), (252, 252, 250))
    d2 = ImageDraw.Draw(p2)
    f2 = _find_font(22)
    rows = [
        ("订单编号", "ORD-2026-88412-CN", "状态：已签收"),
        ("收件地址", "東京都渋谷区道玄坂 2-10-7", "邮编 150-0043"),
        ("商品名称", "高性能神经网络加速卡 Pro", "数量 × 2"),
        ("备注信息", "请核对发票抬头：華興科技股份有限公司", "含税 ¥12,480.00"),
        ("检验结论", "CHAR-F1: 99.38% | 2-GRAM: 97.61%", "PASS"),
        ("流水摘要", "龖龘生僻字级联回落测试 2026-12-05", "Stage-2"),
    ]
    for i, (k, v, s) in enumerate(rows * 2):
        y = 40 + i * 82
        d2.text((30, y), k, fill=(30, 30, 30), font=f2)
        d2.text((190, y), v, fill=(10, 10, 10), font=f2)
        d2.text((710, y), s, fill=(40, 40, 40), font=f2)
    f_p2 = out_dir / "page2_form.png"
    p2.save(f_p2)
    paths.append(str(f_p2))

    # Page 3: 1MP desktop screenshot (1280 x 780, 10 lines)
    p3 = Image.new("RGB", (1280, 780), (248, 250, 252))
    d3 = ImageDraw.Draw(p3)
    f3 = _find_font(26)
    lines3 = [
        "silicon-ocr serve --host 127.0.0.1 --port 8123 --timeout 30",
        "POST /ocr -> 200 OK (application/json | raw image bytes)",
        "Deterministic single-image and batch lane assignment (ANE / GPU / BOTH)",
        "内存占用监控：8GB Unified Memory 下保持低常驻 RSS，避免 Swap 抖动",
        "支持 RapidOCR v1/v2/v3 与 PaddleOCR 2.x/3.x 双风格兼容调用",
        "Release v0.1.0 | macOS 14.0+ arm64 | Python 3.9, 3.10, 3.11, 3.12, 3.13",
        "SHA-256 verified model bundle with atomic renamex_np directory swap",
        "Zero third-party dynamic library dependencies (static MNN + libjpeg-turbo)",
        "All 39 unit & integration tests passing on macOS 15 and macOS 26 CI",
        "Benchmarking with round-robin controls and 95% bootstrap confidence intervals",
    ]
    for i, txt in enumerate(lines3):
        d3.text((40, 40 + i * 68), txt, fill=(15, 23, 42), font=f3)
    f_p3 = out_dir / "page3_screen.png"
    p3.save(f_p3)
    paths.append(str(f_p3))

    return paths


def _percentile(vals: Sequence[float], pct: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def _summarize(vals: Sequence[float]) -> Dict[str, float]:
    return {
        "p50": round(_percentile(vals, 50), 2),
        "p95": round(_percentile(vals, 95), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def _bootstrap_speedup_ci(
    a_vals: Sequence[float], b_vals: Sequence[float], *, n_boot: int = 4000, seed: int = 42
) -> Tuple[float, float, float]:
    """Paired bootstrap 95% CI for speedup = median(a_i / b_i), where >1.0 means B is faster than A."""
    ratios = [a / b for a, b in zip(a_vals, b_vals) if b > 0]
    obs = statistics.median(ratios)
    rng = random.Random(seed)
    n = len(ratios)
    boots = []
    for _ in range(n_boot):
        sample = [ratios[rng.randrange(n)] for _ in range(n)]
        boots.append(statistics.median(sample))
    return round(obs, 3), round(_percentile(boots, 2.5), 3), round(_percentile(boots, 97.5), 3)


def _run_probe(py_exe: str, mode: str, img_paths: List[str], *, trials: int, cache_dir: Optional[str]) -> Dict[str, object]:
    code = f"""
import json, os, resource, time
from silicon_ocr import SiliconOCR

paths = {img_paths!r}
t0 = time.perf_counter()
ocr = SiliconOCR(mode={mode!r})
t1 = time.perf_counter()
first = ocr(paths[0])
t2 = time.perf_counter()

# Warm all 3 pages once before timed trials
for p in paths[1:]:
    ocr(p)

single_trials, det_trials, rec_trials = [], [], []
batch_trials = []
line_counts = []
for t in range({trials}):
    ts = 0.0; td = 0.0; tr = 0.0
    lc = 0
    for p in paths:
        s0 = time.perf_counter()
        out = ocr(p)
        ts += (time.perf_counter() - s0) * 1000.0
        td += out._page.det_ms
        tr += out._page.rec_ms
        lc += len(out)
    single_trials.append(ts)
    det_trials.append(td)
    rec_trials.append(tr)
    if t == 0:
        line_counts.append(lc)

    b0 = time.perf_counter()
    pages, _ = ocr.batch(paths)
    batch_trials.append((time.perf_counter() - b0) * 1000.0)

rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
ocr.close()
print(json.dumps({{
    "load_ms": round((t1 - t0) * 1000.0, 2),
    "first_infer_ms": round((t2 - t1) * 1000.0, 2),
    "first_total_ms": round((t2 - t0) * 1000.0, 2),
    "peak_rss_mb": round(rss_mb, 1),
    "total_lines_3pages": line_counts[0],
    "single_3pages_ms": single_trials,
    "det_3pages_ms": det_trials,
    "rec_3pages_ms": rec_trials,
    "batch_3pages_ms": batch_trials,
}}))
"""
    env = dict(os.environ)
    if cache_dir is not None:
        env["SILICON_OCR_CACHE_DIR"] = cache_dir
    out = subprocess.check_output([py_exe, "-c", code], text=True, env=env)
    return json.loads(out.strip().splitlines()[-1])


def _run_one_round_robin_pair(
    py_a: str, py_b: str, mode: str, img_paths: List[str], *, rounds: int
) -> Dict[str, object]:
    """Interleave A and B across `rounds` pairs (A, B, B, A, ...) in persistent worker processes
    so thermal throttling and OS noise hit both implementations equally."""
    worker_code = f"""
import json, sys, time
from silicon_ocr import SiliconOCR

paths = {img_paths!r}
ocr = SiliconOCR(mode={mode!r})
# Warmup
for p in paths:
    ocr(p)
ocr.batch(paths)
print("READY", flush=True)

for line in sys.stdin:
    cmd = line.strip()
    if cmd == "QUIT":
        break
    if cmd == "SINGLE":
        t0 = time.perf_counter()
        td = tr = 0.0
        for p in paths:
            r = ocr(p)
            td += r._page.det_ms
            tr += r._page.rec_ms
        print(json.dumps({{"ms": (time.perf_counter() - t0) * 1000.0, "det_ms": td, "rec_ms": tr}}), flush=True)
    elif cmd == "BATCH":
        t0 = time.perf_counter()
        ocr.batch(paths)
        print(json.dumps({{"ms": (time.perf_counter() - t0) * 1000.0}}), flush=True)
ocr.close()
"""
    pa = subprocess.Popen([py_a, "-c", worker_code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    pb = subprocess.Popen([py_b, "-c", worker_code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert pa.stdout and pb.stdout and pa.stdin and pb.stdin
        assert pa.stdout.readline().strip() == "READY"
        assert pb.stdout.readline().strip() == "READY"

        a_single, b_single, a_batch, b_batch = [], [], [], []
        a_det, b_det, a_rec, b_rec = [], [], [], []
        for r in range(rounds):
            # Alternate order (AB, BA, AB, BA...) to cancel monotonic thermal drift
            order = [("A", pa), ("B", pb)] if (r % 2 == 0) else [("B", pb), ("A", pa)]
            for tag, proc in order:
                proc.stdin.write("SINGLE\n")
                proc.stdin.flush()
                res = json.loads(proc.stdout.readline())
                if tag == "A":
                    a_single.append(res["ms"]); a_det.append(res["det_ms"]); a_rec.append(res["rec_ms"])
                else:
                    b_single.append(res["ms"]); b_det.append(res["det_ms"]); b_rec.append(res["rec_ms"])
            for tag, proc in order:
                proc.stdin.write("BATCH\n")
                proc.stdin.flush()
                res = json.loads(proc.stdout.readline())
                if tag == "A":
                    a_batch.append(res["ms"])
                else:
                    b_batch.append(res["ms"])
        for proc in (pa, pb):
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
    finally:
        for proc in (pa, pb):
            if proc.poll() is None:
                proc.terminate()

    s_med, s_lo, s_hi = _bootstrap_speedup_ci(a_single, b_single)
    b_med, b_lo, b_hi = _bootstrap_speedup_ci(a_batch, b_batch)
    return {
        "single_A": _summarize(a_single),
        "single_B": _summarize(b_single),
        "single_det_p50_A_B": [round(_percentile(a_det, 50), 2), round(_percentile(b_det, 50), 2)],
        "single_rec_p50_A_B": [round(_percentile(a_rec, 50), 2), round(_percentile(b_rec, 50), 2)],
        "single_speedup_95ci": [s_med, s_lo, s_hi],
        "batch_A": _summarize(a_batch),
        "batch_B": _summarize(b_batch),
        "batch_speedup_95ci": [b_med, b_lo, b_hi],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Fast ~300ms developer benchmark with P50/P95 & round-robin 95% CI")
    ap.add_argument("--modes", nargs="+", default=["cascade", "accurate"], choices=["cascade", "accurate", "tiny"])
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--compare-py", default=None, help="Baseline Python executable (A) to compare against current Python (B)")
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    load = [round(x, 2) for x in os.getloadavg()]
    print(f"loadavg={load} | trials={args.trials} | modes={args.modes}")
    report: Dict[str, object] = {"loadavg": load, "trials": args.trials, "modes": {}}

    with tempfile.TemporaryDirectory(prefix="silicon-ocr-qbench-") as td:
        imgs = _make_workload_images(Path(td))
        for mode in args.modes:
            # Cold start (empty cache vs warm cache) + peak RSS for current build
            with tempfile.TemporaryDirectory(prefix="silicon-ocr-cold-") as cdir:
                cold_empty = _run_probe(sys.executable, mode, imgs, trials=1, cache_dir=cdir)
                cold_warm = _run_probe(sys.executable, mode, imgs, trials=args.trials, cache_dir=cdir)

            entry: Dict[str, object] = {
                "cold_empty": {
                    "load_ms": cold_empty["load_ms"],
                    "first_infer_ms": cold_empty["first_infer_ms"],
                    "first_total_ms": cold_empty["first_total_ms"],
                    "peak_rss_mb": cold_empty["peak_rss_mb"],
                },
                "cold_warm": {
                    "load_ms": cold_warm["load_ms"],
                    "first_infer_ms": cold_warm["first_infer_ms"],
                    "first_total_ms": cold_warm["first_total_ms"],
                    "peak_rss_mb": cold_warm["peak_rss_mb"],
                },
                "single_3pages_ms": _summarize(cold_warm["single_3pages_ms"]),
                "det_3pages_ms": _summarize(cold_warm["det_3pages_ms"]),
                "rec_3pages_ms": _summarize(cold_warm["rec_3pages_ms"]),
                "batch_3pages_ms": _summarize(cold_warm["batch_3pages_ms"]),
                "lines": cold_warm["total_lines_3pages"],
            }
            print(
                f"[{mode:8s}] cold_empty={cold_empty['load_ms']:.0f}+{cold_empty['first_infer_ms']:.0f}={cold_empty['first_total_ms']:.0f}ms "
                f"| cold_warm={cold_warm['load_ms']:.0f}+{cold_warm['first_infer_ms']:.0f}={cold_warm['first_total_ms']:.0f}ms "
                f"| RSS={cold_warm['peak_rss_mb']:.0f}MB"
            )
            print(
                f"           single3 P50={entry['single_3pages_ms']['p50']:.1f}ms P95={entry['single_3pages_ms']['p95']:.1f}ms "
                f"(det={entry['det_3pages_ms']['p50']:.1f} rec={entry['rec_3pages_ms']['p50']:.1f}) "
                f"| batch3 P50={entry['batch_3pages_ms']['p50']:.1f}ms P95={entry['batch_3pages_ms']['p95']:.1f}ms "
                f"| lines={entry['lines']}"
            )

            if args.compare_py:
                # Compare cold starts too
                with tempfile.TemporaryDirectory(prefix="silicon-ocr-cold-a-") as cdir_a:
                    a_empty = _run_probe(args.compare_py, mode, imgs, trials=1, cache_dir=cdir_a)
                    a_warm = _run_probe(args.compare_py, mode, imgs, trials=1, cache_dir=cdir_a)
                rr = _run_one_round_robin_pair(args.compare_py, sys.executable, mode, imgs, rounds=args.trials)
                entry["round_robin_vs_baseline"] = rr
                entry["baseline_cold_empty"] = {
                    "load_ms": a_empty["load_ms"], "first_infer_ms": a_empty["first_infer_ms"],
                    "first_total_ms": a_empty["first_total_ms"], "peak_rss_mb": a_empty["peak_rss_mb"],
                }
                entry["baseline_cold_warm"] = {
                    "load_ms": a_warm["load_ms"], "first_infer_ms": a_warm["first_infer_ms"],
                    "first_total_ms": a_warm["first_total_ms"], "peak_rss_mb": a_warm["peak_rss_mb"],
                }
                s_med, s_lo, s_hi = rr["single_speedup_95ci"]
                b_med, b_lo, b_hi = rr["batch_speedup_95ci"]
                print(
                    f"           A/B cold_empty: {a_empty['first_total_ms']:.0f}ms -> {cold_empty['first_total_ms']:.0f}ms "
                    f"| cold_warm: {a_warm['first_total_ms']:.0f}ms -> {cold_warm['first_total_ms']:.0f}ms "
                    f"| RSS: {a_warm['peak_rss_mb']:.0f}MB -> {cold_warm['peak_rss_mb']:.0f}MB"
                )
                print(
                    f"           A/B single3: {rr['single_A']['p50']:.1f}ms -> {rr['single_B']['p50']:.1f}ms "
                    f"(speedup {s_med:.2f}x, 95% CI [{s_lo:.2f}x, {s_hi:.2f}x]; det {rr['single_det_p50_A_B'][0]}->{rr['single_det_p50_A_B'][1]}, "
                    f"rec {rr['single_rec_p50_A_B'][0]}->{rr['single_rec_p50_A_B'][1]})"
                )
                print(
                    f"           A/B batch3:  {rr['batch_A']['p50']:.1f}ms -> {rr['batch_B']['p50']:.1f}ms "
                    f"(speedup {b_med:.2f}x, 95% CI [{b_lo:.2f}x, {b_hi:.2f}x])"
                )
            report["modes"][mode] = entry

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
