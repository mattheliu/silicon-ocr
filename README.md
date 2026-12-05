# silicon-ocr

**Fast, local Chinese/English OCR built natively for Apple Silicon (M1–M4).**
Runs PP-OCRv6 on the **Apple Neural Engine (ANE) + GPU + CPU** inside a single 1.3 MB wheel — no cloud calls, no PyTorch or ONNX Runtime required, and compatible with **RapidOCR** and **PaddleOCR** call styles.

[![CI](https://github.com/mattheliu/silicon-ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/mattheliu/silicon-ocr/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/silicon-ocr)](https://pypi.org/project/silicon-ocr/)
[![macOS](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-black)](https://github.com/mattheliu/silicon-ocr)
[![Python](https://img.shields.io/badge/python-3.9--3.13-blue)](https://pypi.org/project/silicon-ocr/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/mattheliu/silicon-ocr/blob/main/LICENSE)

**English** | [中文说明](https://github.com/mattheliu/silicon-ocr/blob/main/README_zh.md)

> Independent open-source project — not affiliated with or endorsed by RapidAI or PaddlePaddle.

![XFUND A4 Stepped Benchmark](https://raw.githubusercontent.com/mattheliu/silicon-ocr/main/docs/benchmark_linechart.png)

---

## 30-Second Quick Start

**Requirements**: Apple Silicon Mac (`arm64`), **macOS 14.0+**, Python 3.9–3.13.

```bash
pip install silicon-ocr
silicon-ocr download        # downloads & SHA-256 verifies PP-OCRv6 models (~94 MB)
silicon-ocr ocr page.jpg    # prints recognized text to stdout
```

In Python:

```python
from silicon_ocr import SiliconOCR

ocr = SiliconOCR()          # default: "cascade" (fast + high accuracy)
res = ocr("page.jpg")
print(res.txts)             # list of recognized text lines (or None if empty)
```

### Which mode should I pick?

| Mode | Best for | Vocabulary | Default hardware |
|---|---|---|---|
| `cascade` *(default)* | Everyday Chinese/English docs, screenshots, PDFs | 6,905 fast + 18,709 fallback | Det on **ANE**, Rec on **GPU** + CPU fallback |
| `accurate` | Japanese, Traditional Chinese, rare characters, dense forms | 18,709 chars (100% small_rec) | Det on **ANE**, Rec alternating **ANE + GPU** |
| `tiny` | Maximum throughput on clean Simplified Chinese + English | 6,905 chars | Det on **ANE**, Rec on **GPU** |

Pass `rec_engine="ane"` if you want recognition to run on the Neural Engine as well (e.g., to keep the GPU completely free).

---

## Why silicon-ocr?

- **Actually uses Apple Silicon hardware**: 18 static-shape FP16 Core ML buckets with compile-time shape folding and in-graph `argmax` (Core ML schedules **98.9%** of detection ops, **95.2%** of tiny-rec ops, and **97.7%** of small-rec ops on the ANE when loaded for ANE — verify anytime with `python bench/check_ane_placement.py`).
- **One-line migration**: Drop-in compatible calling conventions for **RapidOCR** (`v1` tuple & `v2/v3` attribute styles) and **PaddleOCR** (`2.x .ocr()` & `3.x .predict()`).
- **Handles messy real-world images**:
  - Long screenshots, receipts, and wide panoramas are automatically tiled and stitched back together.
  - Phone photos with EXIF rotation (all 8 orientations) are auto-rotated.
  - Transparent PNG / RGBA / LA images automatically pick a black or white background based on glyph edge brightness.
  - Blank pages cleanly return zero boxes.
- **Built-in CLI & local HTTP server**: Batch-process folders from the terminal or run a persistent local OCR server (`silicon-ocr serve`) with zero extra dependencies.
- **Self-contained & verified**: Statically links MNN 3.6.2 and libjpeg-turbo 3.1.0 (compiled for `minos=14.0`, no Homebrew dylib dependencies), thread-safe, SHA-256 verified models, and CI-tested on **macOS 15 & macOS 26** across Python 3.9, 3.11, and 3.13.

---

## Usage

### 1. Python API (`SiliconOCR` / `RapidOCR`)

`SiliconOCR` is an alias of `RapidOCR` and supports both attribute access (`v2/v3`) and tuple unpacking (`v1`).

```python
from silicon_ocr import SiliconOCR  # or: from silicon_ocr import RapidOCR

ocr = SiliconOCR(mode="cascade")    # "cascade" | "accurate" | "tiny"

# Attribute style (v2/v3)
out = ocr("page.jpg")
print(out.txts, out.scores, out.boxes)  # None when nothing was recognized

# Tuple style (rapidocr_onnxruntime 1.4.x)
result, elapse = ocr("page.jpg")        # ([[box, text, score], ...], [det_s, cls_s, rec_s]) or (None, None)

# Multi-page batch (cross-image ANE + GPU + CPU streaming)
pages, total_sec = ocr.batch(["p1.jpg", "p2.jpg", "p3.jpg"])

# Bounded-memory generator for large PDFs / folders
for page in ocr.iter_batch(image_generator, chunk_size=16):
    print(page.txts)

# Recognition-only or detection-only
rec_only = ocr(cropped_line_bgr, use_det=False)
det_only = ocr("page.jpg", use_rec=False)
```

**Supported inputs**: file path, raw `bytes`, `PIL.Image`, or `uint8` `numpy` array (BGR by default; pass `is_rgb=True` for RGB; grayscale / RGBA / LA accepted). Non-`uint8` arrays raise `TypeError`; `http(s)://` URLs raise `ValueError` (no implicit network fetches).

> Need a drop-in monkey-patch for legacy `rapidocr_onnxruntime` code? See [examples/patch_rapidocr_v1.py](https://github.com/mattheliu/silicon-ocr/blob/main/examples/patch_rapidocr_v1.py).
> Want to OCR PDFs directly? See [examples/fast_pdf_ocr.py](https://github.com/mattheliu/silicon-ocr/blob/main/examples/fast_pdf_ocr.py).

### 2. PaddleOCR-Compatible Style (`2.x` & `3.x`)

```python
from silicon_ocr import PaddleOCR

ocr = PaddleOCR(mode="cascade")

# PaddleOCR 3.x style
res = ocr.predict(["p1.jpg", "p2.jpg"])
print(res[0]["rec_texts"], res[0]["rec_scores"])
res[0].save_to_json("out/")             # writes out/p1_res.json

# PaddleOCR 2.x style
res2 = ocr.ocr("p1.jpg")
lines = ocr.ocr([crop1, crop2], det=False)
```

### 3. CLI & Local HTTP Server

```bash
# Single image or batch folder (stdout = text only; timing stats go to stderr)
silicon-ocr ocr page.jpg
silicon-ocr ocr --mode accurate --out result.json pages/*.jpg

# Start a persistent local HTTP server (loopback only by default)
silicon-ocr serve --host 127.0.0.1 --port 8123

# Call it with raw image bytes or JSON {"image_base64": "..."}
curl -X POST http://127.0.0.1:8123/ocr --data-binary @page.jpg
```

By default the server binds to loopback (`127.0.0.1` or `::1`), blocks non-loopback `Host` headers (DNS-rebinding protection), disables `image_path` unless `--allow-path DIR` is explicitly passed (with symlink-safe real-path verification), caps body size (`--max-body-mb 50`), enforces a whole-request timeout (`--timeout 30`), and limits concurrent connections (`--max-connections 32`).

### 4. Model Management

```bash
silicon-ocr download                    # download from GitHub Releases + SHA-256 verify
silicon-ocr download --archive file.tar.gz  # install from a local archive
silicon-ocr models                      # inspect installed models & compiled .mlmodelc cache
```

Lookup order: `model_dir` argument → `SILICON_OCR_MODELS` env var → `~/.cache/silicon-ocr/v0.1.0` → `~/.cache/silicon-ocr`. Compiled `.mlmodelc` bundles are cached atomically under `~/Library/Caches/silicon-ocr/mlmodelc/` (override with `SILICON_OCR_CACHE_DIR`), so read-only model directories work out of the box.

---

## Benchmarks & Accuracy

Every `silicon-ocr` number below is taken verbatim from [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json) (recorded on an **Apple M1, 8 GB RAM, macOS 26.6.2, AC power**).

> **Note on measurement load**: [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json) was captured under heavy background desktop load (`loadavg` 10.5 → 8.1) on an 8 GB Mac, which adds scheduling variance and memory-swap overhead (including cold-start spikes). Treat these numbers as a conservative upper bound; you can reproduce on your own machine at idle (`loadavg < 2`) with `python bench/run_benchmark.py --xfund-dir <dir> --runs 5`.

### Throughput on XFUND 50 A4 Chinese Forms (warmed median of 5 runs)

| Engine / Configuration | Batch (ms/page) | Single A4 (ms) | Throughput | Notes |
|---|---:|---:|---:|---|
| 1. ONNX Runtime CPU (full-res, `small`) | ~3,850 ms | — | 0.26 img/s | External CPU reference* |
| 2. MNN CPU (`det<=1600`, `small`) | ~520 ms | — | 1.9 img/s | External CPU reference* |
| 3. MNN CPU Cascade (`det<=1280`) | ~215 ms | — | 4.7 img/s | External CPU reference* |
| 4. `silicon-ocr` `accurate` (`rec_engine="both"`) | **231.1 ms** (216.9–234.5) | **296.4 ms** | **4.3 img/s** | `loadavg=10.5` |
| 5. `silicon-ocr` `cascade` (`rec_engine="gpu"`) | **112.1 ms** (90.1–118.1) | **283.8 ms** | **8.9 img/s** | `loadavg=10.5` |
| 6. `silicon-ocr` `tiny` (`rec_engine="gpu"`) | **66.6 ms** (65.4–215.9) | **136.8 ms** | **15.0 img/s** | `loadavg=10.5` |

*\*Steps 1–3 are same-machine, same-dataset CPU baselines hard-coded in [bench/plot_benchmark.py](https://github.com/mattheliu/silicon-ocr/blob/main/bench/plot_benchmark.py). Holding `det<=1280` and cascading constant (Step 3 → Step 5), Apple Silicon ANE+GPU gives **~1.9×** even under `loadavg=10.5`.*

**896×528 screenshot (30 lines, warmed median)**: `cascade` **93.8 ms** (min 52.9) · `tiny` **96.0 ms** (min 76.1) · `accurate` **224.8 ms** (min 162.0).
**Cold start**: the first launch compiles `.mlpackage` buckets into `~/Library/Caches/silicon-ocr/mlmodelc/` (one-time cost); subsequent launches reuse the cache (see [bench/run_benchmark.py](https://github.com/mattheliu/silicon-ocr/blob/main/bench/run_benchmark.py) for `empty_cache` vs `warm_cache` measurement).

### Accuracy

Evaluated with `text_score=0.0` using NFKC-normalized, whitespace-stripped **Char F1** plus order-sensitive **2-gram F1** and **Entity NED**. Because the cascade threshold (`0.5`) was tuned on even-indexed XFUND pages, the **held-out 25 odd-indexed pages** are reported separately alongside 20 synthetic clean-rendered mixed CN/EN pages:

| Mode | XFUND Holdout-25 (Char F1 / 2-gram F1) | XFUND All-50 (Char F1 / 2-gram F1) | Synthetic CN/EN 20p (Char F1 / 2-gram / NED) |
|---|---:|---:|---:|
| ORT CPU full-res `small` ref | **99.26%** / — | — | — |
| MNN CPU `det<=1600` `small` ref | **99.43%** / — | — | — |
| MNN CPU `det<=1280` `cascade` ref | **99.41%** / — | — | — |
| `silicon-ocr` `accurate` | **99.40%** / 97.69% | 98.85% / 97.05% | **100.00%** / 100.00% / 100.00% |
| `silicon-ocr` `cascade` | **99.38%** / 97.61% | 98.83% / 96.99% | **99.84%** / 99.67% / 99.80% |
| `silicon-ocr` `tiny` | **99.34%** / 97.48% | 98.81% / 96.87% | **99.80%** / 99.59% / 99.74% |

---

## Good to Know (Limitations)

1. **No orientation / unwarping classifier**: 180° upside-down text lines (`use_cls=True`) and curved-page unwarping (UVDoc) are not included; unsupported options emit a `UserWarning`.
2. **Japanese / Traditional Chinese / rare characters**: `cascade` uses the 6,905-char `tiny` model first and only re-runs low-confidence lines with `small`, so an out-of-vocabulary character that looks like a Simplified Chinese character can occasionally slip through. Use `mode="accurate"` for Japanese or rare characters.
3. **Vertical text**: Vertical columns are recognized and returned left-to-right (matching PaddleOCR); reverse the list if you need right-to-left reading order.
4. **Platform & CI**: Apple Silicon (`arm64`) + **macOS 14.0+** only. Binaries are built for `minos=14.0` with `-Werror=unguarded-availability-new`. Because GitHub retired `macos-14` runners on 2026-11-02, [CI](https://github.com/mattheliu/silicon-ocr/blob/main/.github/workflows/ci.yml) runs the full build + 39-test OCR integration suite on **macOS 15** and **macOS 26** (Python 3.9, 3.11, 3.13).
5. **2-D tiling edge cases**: On 50 XFUND forms with `det_limit_side_len=2560`, 7 pairs of partially overlapping boxes (62–69% overlap) still emit duplicate text, and a few neighbouring words split by a tile cut are returned as one box.
6. **Concurrency**: Each engine instance is thread-safe via an internal lock (one call at a time per instance, and `close()` waits for in-flight calls). For parallel request throughput, create multiple engine instances.

---

<details>
<summary><strong>Compatibility Matrix (RapidOCR & PaddleOCR)</strong></summary>

| Parameter / Feature | `RapidOCR` | `PaddleOCR` | Notes |
|---|---|---|---|
| Input: path / bytes / PIL / uint8 ndarray (BGR, RGB, gray, RGBA, LA) | Supported | Supported | EXIF auto-rotated; alpha composited. Non-uint8 → `TypeError`; URLs → `ValueError` |
| `use_det` / `det`, `use_rec` / `rec` | Supported | Supported | Positional args supported (`ocr(img, False)` runs rec-only) |
| `text_score` / `drop_score` / `text_rec_score_thresh` | Supported (0.5) | Supported (2.x: 0.5, 3.x: 0.0) | Applied only when detection runs |
| `det_limit_side_len` / `text_det_limit_side_len` | Partial | Partial | **Max-side** semantics (`>1280` triggers tiling) |
| DB params (`det_thresh`, `det_box_thresh`, `det_unclip_ratio` / `text_det_*`) | Supported | Supported | 0 is valid; defaults 0.3 / 0.6 / 1.5 |
| v1 tuple shapes (`rapidocr_onnxruntime` 1.4.x) | Supported | — | `(None, None)` when empty; rec-only `[[text, score]]`; det-only `[box, ...]` |
| PaddleOCR 3.x result: item access, `.json`, `.print()`, `.save_to_json()` | — | Supported | `.save_to_img()` not provided; empty-text boxes dropped from `dt_polys` & `rec_*` |
| PaddleOCR 2.x `ocr(list_of_crops, det=False)` | — | Supported | Returns `[[(text, score), ...]]` |
| RapidOCR 3.x helpers (`vis`, `to_json`, `to_markdown`, word boxes) | Unsupported | — | Draw `boxes` / `txts` yourself |
| `use_cls` / `cls` / `lang` / `params` / `*_model_path` / UVDoc | Unsupported | Unsupported | Emits `UserWarning` (except matching no-ops like `lang="ch"` or `False`) |
| PDF input | Unsupported | Unsupported | Render pages first (see [examples/fast_pdf_ocr.py](https://github.com/mattheliu/silicon-ocr/blob/main/examples/fast_pdf_ocr.py)) |

</details>

<details>
<summary><strong>Building From Source, C ABI, & RapidOCR InferSession Draft</strong></summary>

### Building From Source

```bash
# 1. Build static MNN 3.6.2 (CPU+ARM82, minos 14.0) & libjpeg-turbo 3.1.0 (minos 14.0)
./third_party/build_deps.sh

# 2. Compile libfastocr_ane.dylib (minos 14.0, exports only _fastocr_*)
./native/build_dylib.sh

# 3. Build and install the macOS 14.0 arm64 wheel
python -m build --wheel
pip install --force-reinstall dist/silicon_ocr-0.1.0-py3-none-macosx_14_0_arm64.whl

# 4. Run tests (set SILICON_OCR_REQUIRE_MODELS=1 to fail if models are missing)
pytest -v tests/

# Optional: regenerate all CoreML / MNN models & dicts from pinned PaddleOCR ONNX releases
python scripts/export_models.py --only all --out-dir /tmp/models_coreml
python scripts/export_mnn_and_dicts.py --out-dir /tmp/models_mnn
python bench/check_ane_placement.py /tmp/models_coreml --min-share 0.9
```

### C ABI

Declared in [native/fastocr_ane.h](https://github.com/mattheliu/silicon-ocr/blob/main/native/fastocr_ane.h) (ABI v3). Start from `fastocr_config_init()` (negative or non-finite float thresholds mean default; `0` is a valid value). Image limits: 32,768 px per side, 100 MP max, 1 GiB max regular file, plus truncated-JPEG decompression-bomb rejection.

### RapidOCR `InferSession` Example

[examples/rapidocr_plugin.py](https://github.com/mattheliu/silicon-ocr/blob/main/examples/rapidocr_plugin.py) provides a `CoreMLInferSession` draft matching RapidOCR's `InferSession` interface (with >1280 px det tiling and blank-seam rec windowing). Note that `infer_argmax` is currently on RapidOCR's GitHub `main` branch (not PyPI `rapidocr==3.10.0`), and RapidOCR's factory would need to register it.

</details>

---

## Licenses

- Repository source code: **Apache License 2.0** ([LICENSE](https://github.com/mattheliu/silicon-ocr/blob/main/LICENSE)).
- Prebuilt wheel (statically links MNN 3.6.2 + embedded `half.hpp` / FlatBuffers / Skia matrix / TensorFlow-derived code, and libjpeg-turbo 3.1.0): `Apache-2.0 AND MIT AND BSD-3-Clause AND IJG AND Zlib` — full attributions in [THIRD_PARTY_NOTICES.md](https://github.com/mattheliu/silicon-ocr/blob/main/THIRD_PARTY_NOTICES.md) (bundled in every wheel).
- Pre-trained PP-OCRv6 models & dictionaries (distributed separately in the model bundle): Apache License 2.0, Copyright (c) PaddlePaddle Authors (see `LICENSE` and `NOTICE.md` inside the bundle).
