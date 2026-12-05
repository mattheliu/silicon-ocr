"""Reproducible benchmark suite for silicon-ocr (cold start, warmed latency, holdout XFUND & synthetic accuracy).

Usage:
  python bench/run_benchmark.py [--xfund-dir /path/to/xfund] [--screenshot /path/to/img.png] [--runs 5] [--out bench/results.json]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from silicon_ocr import RapidOCR, __version__


# --------------------------------------------------------------------------- Metrics
def _norm(s: str) -> str:
    return "".join(unicodedata.normalize("NFKC", s).split())


def _semi_global_ed(pattern: str, text: str) -> int:
    m, n = len(pattern), len(text)
    if m == 0:
        return 0
    if n == 0:
        return m
    if pattern in text:
        return 0
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        pc = pattern[i - 1]
        for j in range(1, n + 1):
            cost = 0 if pc == text[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return min(prev)


def score_docs(gt_docs: Dict[str, List[str]], pred: Dict[str, List[str]]) -> Dict[str, float]:
    """Compute whitespace-stripped multiset Char F1 + order-sensitive 2-gram F1 / Line Hit / Entity NED."""
    tp = np_ = ng = 0
    btp = bnp = bng = 0
    hit = tot = 0
    ned_sum = 0.0
    for name, ents in gt_docs.items():
        if name not in pred:
            continue
        lines = [_norm(t) for t in pred[name]]
        gts = [_norm(e) for e in ents]
        pc, gc = Counter("".join(lines)), Counter("".join(gts))
        tp += sum((pc & gc).values())
        np_ += sum(pc.values())
        ng += sum(gc.values())

        pb = Counter(l[i : i + 2] for l in lines for i in range(len(l) - 1))
        gb = Counter(g[i : i + 2] for g in gts for i in range(len(g) - 1))
        btp += sum((pb & gb).values())
        bnp += sum(pb.values())
        bng += sum(gb.values())

        for g in gts:
            if len(g) >= 2:
                tot += 1
                if any(g in l for l in lines):
                    hit += 1
                    ned_sum += 1.0
                else:
                    best = len(g)
                    for l in lines:
                        if not l:
                            continue
                        d = _semi_global_ed(g, l)
                        if d < best:
                            best = d
                            if best == 0:
                                break
                    ned_sum += max(0.0, 1.0 - best / len(g))
    p = tp / max(np_, 1)
    r = tp / max(ng, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    bp = btp / max(bnp, 1)
    br = btp / max(bng, 1)
    bf1 = 2 * bp * br / max(bp + br, 1e-9)
    return {
        "char_f1": round(f1 * 100, 2),
        "char_p": round(p * 100, 2),
        "char_r": round(r * 100, 2),
        "bigram_f1": round(bf1 * 100, 2),
        "line_hit": round(hit / max(tot, 1) * 100, 2),
        "entity_ned": round(ned_sum / max(tot, 1) * 100, 2),
        "n_gt": tot,
    }


def _env_info() -> Dict[str, object]:
    def _cmd(args: List[str]) -> str:
        try:
            return subprocess.check_output(args, text=True).strip()
        except Exception:
            return "unknown"

    mem_bytes = int(_cmd(["sysctl", "-n", "hw.memsize"]) or "0")
    power_line = _cmd(["pmset", "-g", "batt"]).splitlines()[0] if platform.system() == "Darwin" else "unknown"
    return {
        "package_version": __version__,
        "python": platform.python_version(),
        "macos_version": _cmd(["sw_vers", "-productVersion"]),
        "macos_build": _cmd(["sw_vers", "-buildVersion"]),
        "chip": _cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "ram_gb": round(mem_bytes / (1024**3), 1) if mem_bytes else None,
        "power": power_line,
        "loadavg_1_5_15": [round(x, 2) for x in os.getloadavg()],
    }


def _measure_cold_start(mode: str, img_path: str, model_dir: Optional[str], cache_dir: str) -> Dict[str, float]:
    code = f"""
import json, time
from silicon_ocr import RapidOCR
t0 = time.perf_counter()
ocr = RapidOCR(mode={mode!r}, model_dir={model_dir!r})
t1 = time.perf_counter()
res = ocr({img_path!r})
t2 = time.perf_counter()
ocr.close()
print(json.dumps({{"load_ms": (t1 - t0) * 1000.0, "first_infer_ms": (t2 - t1) * 1000.0, "lines": len(res)}}))
"""
    env = dict(os.environ, SILICON_OCR_CACHE_DIR=cache_dir)
    out = subprocess.check_output([sys.executable, "-c", code], text=True, env=env)
    return json.loads(out.strip().splitlines()[-1])


def _measure_cold_starts(mode: str, img_path: str, model_dir: Optional[str]) -> Dict[str, Dict[str, float]]:
    """Cold start in a fresh process, twice: with an empty .mlmodelc cache, then with that cache warm.

    The first run includes compiling every .mlpackage to .mlmodelc; the second is the cost a user
    sees on every later launch. macOS keeps its own ANE compilation caches outside
    SILICON_OCR_CACHE_DIR, so "empty_cache" is a lower bound on a true first launch.
    """
    with tempfile.TemporaryDirectory(prefix="silicon-ocr-bench-cache-") as cache_dir:
        empty = _measure_cold_start(mode, img_path, model_dir, cache_dir)
        warm = _measure_cold_start(mode, img_path, model_dir, cache_dir)
    return {"empty_cache": empty, "warm_cache": warm}


def _find_font(size: int = 26):
    for p in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_synthetic_mixed_dataset() -> Tuple[List[np.ndarray], Dict[str, List[str]]]:
    """20 synthetic non-form pages mixing Simplified Chinese, English, digits, and technical text."""
    corpus = [
        ["苹果自研芯片神经网络引擎加速技术说明", "Apple Silicon Neural Engine Static Bucketing", "Throughput: 13.5 pages/sec at 1280px max side", "版本 0.1.0 | 最低支持 macOS 14.0 (arm64)"],
        ["第一章 分布式系统与一致性协议概述", "Raft Consensus Algorithm: Leader Election & Log Replication", "关键指标：P99 延迟 < 45ms，可用性 99.99%", "参考编号：DOC-2026-04819"],
        ["2026年第四季度财务简报（摘要）", "Total Revenue: USD 12,480,500.00 (+18.4% YoY)", "研发投入占比提升至 24.6%，现金流保持稳健", "审计机构：示例会计师事务所（虚构）"],
        ["用户协议与隐私保护条款更新通知", "Effective Date: December 5, 2026", "所有数据仅在本地设备处理，不上传任何云端服务器", "联系邮箱：support@example.org"],
        ["嵌入式编译器静态形状折叠优化笔记", "Constant Folding for Shape/Slice/Concat/Reshape Chains", "输出张量从 300MB 压缩至 85KB，带宽降低 3500 倍", "测试环境：M1 8GB RAM / CoreML MLProgram FP16"],
    ]
    font = _find_font(size=26)
    imgs: List[np.ndarray] = []
    gt: Dict[str, List[str]] = {}
    for idx in range(20):
        base_lines = corpus[idx % len(corpus)]
        lines = [f"[{idx + 1:02d}] {ln}" for ln in base_lines]
        im = Image.new("RGB", (960, 320), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        for li, text in enumerate(lines):
            draw.text((28, 28 + li * 66), text, fill=(15, 15, 15), font=font)
        imgs.append(np.asarray(im)[:, :, ::-1].copy())
        gt[f"synth_{idx:02d}"] = lines
    return imgs, gt


def _percentile(vals: List[float], pct: float) -> float:
    s = sorted(vals)
    if len(s) <= 1:
        return s[0] if s else 0.0
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _summarize(vals: List[float]) -> Dict[str, float]:
    return {
        "median": round(statistics.median(vals), 2),
        "p95": round(_percentile(vals, 95), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
        "runs": [round(v, 2) for v in vals],
    }


def _run_xfund_mode_isolated(
    mode: str,
    rec_eng: str,
    xfund_dir: str,
    model_dir: Optional[str],
    runs: int,
) -> Dict[str, object]:
    """Run one XFUND mode in a fresh subprocess so CoreML/Metal memory is fully reclaimed between modes."""
    code = f"""
import json, statistics, time
from pathlib import Path
from silicon_ocr import RapidOCR
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from run_benchmark import score_docs, _summarize

xdir = Path({xfund_dir!r})
img_paths = [str(p) for p in sorted((xdir / "img").glob("*.jpg"))]
gt_raw = json.loads((xdir / "zh.val.json").read_text(encoding="utf-8"))
gt_all = {{doc["img"]["fname"]: [e["text"] for e in doc["document"] if e["text"].strip()] for doc in gt_raw["documents"]}}
gt_holdout = {{k: v for k, v in gt_all.items() if int(k.split("_")[-1].split(".")[0]) % 2 == 1}}

ocr = RapidOCR(model_dir={model_dir!r}, mode={mode!r}, rec_engine={rec_eng!r}, text_score=0.0)
try:
    ocr(img_paths[0])
    single_vals = []
    for _ in range({runs}):
        t0 = time.perf_counter()
        ocr(img_paths[0])
        single_vals.append((time.perf_counter() - t0) * 1000.0)

    batch_vals = []
    pred_all = {{}}
    for r in range({runs}):
        pages, sec = ocr.batch(img_paths)
        batch_vals.append(sec * 1000.0 / len(img_paths))
        if r == 0:
            pred_all = {{Path(p).name: list(pg.txts or ()) for p, pg in zip(img_paths, pages)}}
    out = {{
        "rec_engine": {rec_eng!r},
        "single_a4_ms": _summarize(single_vals),
        "batch50_ms_per_img": _summarize(batch_vals),
        "accuracy_all50": score_docs(gt_all, pred_all),
        "accuracy_holdout25": score_docs(gt_holdout, pred_all),
    }}
    print(json.dumps(out, ensure_ascii=False))
finally:
    ocr.close()
"""
    raw = subprocess.check_output([sys.executable, "-c", code], text=True)
    return json.loads(raw.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xfund-dir", default=None, help="Directory containing img/*.jpg and zh.val.json")
    ap.add_argument("--screenshot", default=None, help="Optional screenshot image path (README uses 896x528)")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", default="bench/results.json")
    args = ap.parse_args()

    env_before = _env_info()
    print(f"Environment: {json.dumps(env_before, ensure_ascii=False)}")
    if env_before["loadavg_1_5_15"][0] >= 2.0:
        print(f"WARNING: 1-min load average is {env_before['loadavg_1_5_15'][0]} (>= 2.0); numbers will be tagged with actual load.")

    results: Dict[str, object] = {"env_before": env_before, "runs": args.runs}

    # Prepare synthetic non-form mixed CN/EN dataset
    synth_imgs, synth_gt = _make_synthetic_mixed_dataset()

    # 1. Cold start (fresh subprocess; empty vs warm .mlmodelc cache)
    cold = {}
    with tempfile.TemporaryDirectory(prefix="silicon-ocr-bench-") as td:
        cold_probe_img = os.path.join(td, "probe.png")
        Image.fromarray(synth_imgs[0][:, :, ::-1]).save(cold_probe_img)
        if args.screenshot and os.path.exists(args.screenshot):
            cold_probe_img = args.screenshot
        for mode in ("cascade", "accurate"):
            cold[mode] = _measure_cold_starts(mode, cold_probe_img, args.model_dir)
            for state, m in cold[mode].items():
                print(f"Cold start [{mode}, {state}]: load={m['load_ms']:.0f}ms, first_infer={m['first_infer_ms']:.1f}ms")
    results["cold_start"] = cold

    # 2. Warmed single-image & synthetic mixed dataset
    results["synthetic_mixed_20"] = {}
    results["screenshot_1mp"] = {}
    for mode, rec_eng in (("cascade", "gpu"), ("accurate", "gpu"), ("tiny", "gpu")):
        ocr = RapidOCR(model_dir=args.model_dir, mode=mode, rec_engine=rec_eng, text_score=0.0)
        try:
            # Warmup
            ocr(synth_imgs[0])
            # Synthetic 20-page accuracy + latency
            lat_ms = []
            pred_synth: Dict[str, List[str]] = {}
            for r in range(args.runs):
                pages, sec = ocr.batch(synth_imgs)
                lat_ms.append(sec * 1000.0 / len(synth_imgs))
                if r == 0:
                    pred_synth = {f"synth_{i:02d}": list(p.txts or ()) for i, p in enumerate(pages)}
            sc = score_docs(synth_gt, pred_synth)
            results["synthetic_mixed_20"][mode] = {"ms_per_img": _summarize(lat_ms), "accuracy": sc}
            print(f"Synthetic 20 [{mode}]: median={statistics.median(lat_ms):.1f}ms/img | CharF1={sc['char_f1']} | 2-gramF1={sc['bigram_f1']} | NED={sc['entity_ned']}")

            if args.screenshot and os.path.exists(args.screenshot):
                ocr(args.screenshot)  # warmup
                s_vals = []
                for _ in range(args.runs):
                    t0 = time.perf_counter()
                    out = ocr(args.screenshot)
                    s_vals.append((time.perf_counter() - t0) * 1000.0)
                with Image.open(args.screenshot) as im:
                    wh = list(im.size)
                # Key kept as "screenshot_1mp" for compatibility with older results files; the
                # actual image size is recorded next to it.
                results["screenshot_1mp"][mode] = {"ms": _summarize(s_vals), "lines": len(out), "image_wh": wh}
                print(f"Screenshot {wh[0]}x{wh[1]} [{mode}]: median={statistics.median(s_vals):.1f}ms (min={min(s_vals):.1f}, max={max(s_vals):.1f})")
        finally:
            ocr.close()

    # 3. XFUND 50 A4 scans (all 50 + holdout 25 odd-indexed pages), isolated subprocess per mode
    if args.xfund_dir and Path(args.xfund_dir).is_dir():
        xfund_res: Dict[str, object] = {"n_all": 50, "n_holdout": 25}
        for mode, rec_eng in (("cascade", "gpu"), ("accurate", "gpu"), ("tiny", "gpu")):
            mres = _run_xfund_mode_isolated(mode, rec_eng, args.xfund_dir, args.model_dir, args.runs)
            xfund_res[mode] = mres
            s_med = mres["single_a4_ms"]["median"]
            b_med = mres["batch50_ms_per_img"]["median"]
            sc_all = mres["accuracy_all50"]
            sc_hold = mres["accuracy_holdout25"]
            print(
                f"XFUND [{mode}/{rec_eng}]: single={s_med:.1f}ms | "
                f"batch50={b_med:.1f}ms/img ({1000/b_med:.1f} img/s) | "
                f"all50 F1={sc_all['char_f1']} / 2g={sc_all['bigram_f1']} | "
                f"holdout25 F1={sc_hold['char_f1']} / 2g={sc_hold['bigram_f1']}",
                flush=True,
            )
        results["xfund"] = xfund_res

    results["env_after"] = _env_info()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved benchmark results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
