# silicon-ocr

**Fast, local Chinese/English OCR built natively for Apple Silicon (M1–M4).**
Runs PP-OCRv6 on the **Apple Neural Engine (ANE) + GPU + CPU** inside a single 1.3 MB wheel — no cloud calls, no PyTorch or ONNX Runtime required, with a compatible call-style subset for **RapidOCR** and **PaddleOCR**.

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

**Requirements**: Apple Silicon Mac (`arm64`), **macOS 14.0+** (built for 14.0; CI runs on macOS 15 and 26, see [Known Limitations](#known-limitations)), Python 3.9–3.13.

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
| `cascade` *(default)* | Everyday Simplified Chinese/English docs, screenshots, PDFs | 6,905 fast + 18,709 fallback | Det on **ANE**; Stage-1 & Stage-2 Rec on **GPU** (CPU MNN for `>1280 px` lines or fallback) |
| `accurate` | Japanese, Traditional Chinese, rare characters, dense forms | 18,709 chars (100% `small_rec`) | Det on **ANE**; Rec on **GPU** (`rec_engine="gpu"`, CPU MNN for `>1280 px` or fallback) |
| `tiny` | Maximum throughput on clean Simplified Chinese + English | 6,905 chars | Det on **ANE**; Rec on **GPU** (CPU MNN for `>1280 px`) |

Pass `rec_engine="ane"` if you want recognition to stay off the GPU (Stage-1 runs on the Neural Engine and cascade Stage-2 runs on CPU MNN, keeping the GPU free). Pass `rec_engine="both"` to alternate lines across ANE and GPU.

---

## Highlights

- **Apple Silicon ANE + GPU execution**: 18 static-shape FP16 Core ML buckets with compile-time shape folding, in-graph `argmax`, and lazy per-bucket loading with automatic fallback if a bucket is unavailable (Core ML schedules **98.9%** of detection ops, **95.2%** of tiny-rec ops, and **97.7%** of small-rec ops on the ANE when loaded for ANE — verify anytime with `python bench/check_ane_placement.py`).
- **Compatible calling-convention subset**: Supports common **RapidOCR** (`v1` tuple & `v2/v3` attribute styles) and **PaddleOCR** (`2.x .ocr()` & `3.x .predict()`) calling patterns; unsupported options emit a `UserWarning` (see the [Compatibility Matrix](#compatibility-matrix) below).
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

> Need a compatibility shim for legacy `rapidocr_onnxruntime` code? See [examples/patch_rapidocr_v1.py](https://github.com/mattheliu/silicon-ocr/blob/main/examples/patch_rapidocr_v1.py).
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
silicon-ocr download                        # download from GitHub Releases + SHA-256 verify
silicon-ocr download --archive file.tar.gz  # install from a local archive
silicon-ocr models                          # inspect installed models & compiled .mlmodelc cache
```

Lookup order: `model_dir` argument → `SILICON_OCR_MODELS` env var → `~/.cache/silicon-ocr/v0.1.0` → `~/.cache/silicon-ocr`. Compiled `.mlmodelc` bundles are cached atomically under `~/Library/Caches/silicon-ocr/mlmodelc/` (override with `SILICON_OCR_CACHE_DIR`), so read-only model directories work out of the box.

---

## Benchmarks & Accuracy

Every `silicon-ocr` latency and accuracy number below is taken **verbatim** from [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json) (generated by [bench/run_benchmark.py](https://github.com/mattheliu/silicon-ocr/blob/main/bench/run_benchmark.py) on `v0.1.0` and plotted by [bench/plot_benchmark.py](https://github.com/mattheliu/silicon-ocr/blob/main/bench/plot_benchmark.py)). Note that [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json) was recorded on `v0.1.0` (before lazy bucket loading, `accurate` defaulting to `rec_engine="gpu"`, and `cascade` GPU Stage-2) and has not yet been re-recorded on XFUND.

> **Measurement Condition Caveat**: [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json) was recorded on an **Apple M1 (8 GB RAM), macOS 26.6.2, AC Power** while background desktop load was high (`loadavg` before: `10.52, 10.90, 10.49`; after: `8.06, 9.20, 9.83`). On an 8 GB Mac under `loadavg > 2`, memory swapping and CoreML scheduling introduce substantial latency variance (including cold-start spikes). Re-run `python bench/run_benchmark.py --xfund-dir <dir> --runs 5 && python bench/plot_benchmark.py` when `loadavg < 2` to measure your machine at idle.

### Cold Start (fresh subprocess, from `bench/results.json`)

> These two `v0.1.0` runs did not record whether the `.mlmodelc` cache was empty. The 45.57 s `accurate` load most likely includes compiling the models on first use plus memory swapping on 8 GB RAM, and is not what a later launch costs. `bench/run_benchmark.py` now measures each mode twice, with an empty cache (`empty_cache`) and then with that cache warm (`warm_cache`), and both numbers will replace this table after a low-load re-run.

| Mode | Engine Load | First Inference (896×528 screenshot) | Notes |
|---|---:|---:|---|
| `cascade` | **1.96 s** (1,957 ms) | **264.3 ms** | `v0.1.0`, recorded at `loadavg=10.52` |
| `accurate` | **45.57 s** (45,567 ms) | **465.4 ms** | `v0.1.0` (`rec_engine="both"`), recorded at `loadavg=10.52` under 8 GB RAM swap pressure |

### Warmed Latency — Stepped Comparison on XFUND 50 A4 Chinese Forms

All `silicon-ocr` rows report the median and min–max over 5 runs from [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json); each mode runs in its own subprocess. Batch latency is the time per page when the 50 pages are processed as one batch:

| Step / Configuration | Batch Latency (ms/page) | Single A4 (ms) | Throughput | Notes |
|---|---:|---:|---:|---|
| 1. ONNX Runtime CPU (full-res, `small`) | ~3,850 ms | — | 0.26 img/s | External historical baseline* |
| 2. MNN CPU (`det<=1600`, `small`) | ~520 ms | — | 1.9 img/s | External historical baseline* |
| 3. MNN CPU Cascade (`det<=1280`) | ~215 ms | — | 4.7 img/s | External historical baseline* |
| 4. `silicon-ocr` `accurate` (`rec_engine="both"`) | **231.1 ms** (216.9–234.5 ms) | **296.4 ms** (292.8–348.4 ms) | **4.3 img/s** | `v0.1.0`, `bench/results.json` (`loadavg=10.5`) |
| 5. `silicon-ocr` `cascade` (`rec_engine="gpu"`) | **112.1 ms** (90.1–118.1 ms) | **283.8 ms** (253.4–374.9 ms) | **8.9 img/s** | `v0.1.0`, `bench/results.json` (`loadavg=10.5`) |
| 6. `silicon-ocr` `tiny` (`rec_engine="gpu"`) | **66.6 ms** (65.4–215.9 ms) | **136.8 ms** (136.1–140.4 ms) | **15.0 img/s** | `v0.1.0`, `bench/results.json` (`loadavg=10.5`) |

*\*Steps 1–3 (latency and the Holdout-25 accuracies below) were measured with a separate CPU benchmarking setup on the same machine and dataset; they are hard-coded in [bench/plot_benchmark.py](https://github.com/mattheliu/silicon-ocr/blob/main/bench/plot_benchmark.py) and **cannot be regenerated from this repository**. Comparing Step 5 directly to Step 1 mixes resolution scaling (`det<=1280`), omitting document orientation/unwarping/cls, and cascading. Holding `det<=1280` and cascading constant (Step 3 → Step 5) gives **~1.9×** in this `loadavg=10.5` run; Step 3's setup and load were not recorded, so treat this ratio as indicative.*

**896×528 screenshot (0.47 MP, 30 lines, warmed median over 5 runs from `bench/results.json`)**:
- `cascade`: **93.8 ms** (min 52.9, max 124.5 ms)
- `accurate`: **224.8 ms** (min 162.0, max 392.6 ms)
- `tiny`: **96.0 ms** (min 76.1, max 126.2 ms)

### Accuracy

**Scoring metric**: NFKC-normalized, whitespace-stripped **Char F1** (page-level character multiset micro-F1; does not evaluate box IoU or reading order), alongside order-sensitive **2-gram F1** and **Entity NED**. All accuracy figures are computed with `text_score=0.0` (no confidence filtering). The default `text_score=0.5` additionally drops low-confidence lines; that setting is not measured in `bench/results.json`.

Because the `cascade` threshold (`0.5`) was chosen during development using the even-indexed XFUND pages (that tuning script is not part of this repository), we report the **held-out 25 odd-indexed XFUND pages** separately alongside a **20-page synthetic clean-rendered text dataset** (mixed Simplified Chinese + English + digits rendered via Pillow — *clean synthetic text, not real-world scanned non-form photos*):

| Mode | XFUND Holdout-25 (Char F1 / 2-gram F1) | XFUND All-50 (Char F1 / 2-gram F1) | Synthetic Clean-Rendered CN/EN 20p (Char F1 / 2-gram / NED) |
|---|---:|---:|---:|
| ORT CPU full-res `small` ref (Holdout-25)* | **99.26%** / — | — | — |
| MNN CPU `det<=1600` `small` ref (Holdout-25)* | **99.43%** / — | — | — |
| MNN CPU `det<=1280` `cascade` ref (Holdout-25)* | **99.41%** / — | — | — |
| `silicon-ocr` `accurate` | **99.40%** / 97.69% | 98.85% / 97.05% | **100.00%** / 100.00% / 100.00% |
| `silicon-ocr` `cascade` | **99.38%** / 97.61% | 98.83% / 96.99% | **99.84%** / 99.67% / 99.80% |
| `silicon-ocr` `tiny` | **99.34%** / 97.48% | 98.81% / 96.87% | **99.80%** / 99.59% / 99.74% |

---

## Known Limitations

1. **No orientation / unwarping modules**: Does not include text-line orientation classification (`cls`, so 180° upside-down lines are not corrected), document orientation classification, or UVDoc geometric unwarping; unsupported options emit a `UserWarning`.
2. **Vocabulary & cascade caveat**: `tiny_rec` has a 6,905-character dictionary (Simplified Chinese + ASCII/digits, no Japanese kana/kanji). Cascade fallback (`mode="cascade"`) was tuned on Chinese forms and only re-runs low-confidence lines (`min_char_prob < cascade_thr`) with `small_rec`. Characters missing from the tiny dictionary usually get low confidence and are re-read correctly, but a visually similar out-of-vocabulary character can be misread with high confidence and slip through: in a spot check on a synthetic Japanese sample (not part of the benchmark), `cascade` read **渋** as **浅** while `accurate` read it correctly. Use `mode="accurate"` for Japanese or rare characters.
3. **Unbenchmarked scripts & real-world non-form accuracy**: Although `accurate` uses the 18,709-character `PP-OCRv6_small` vocabulary, **Japanese, Traditional Chinese, historical texts, and real-world non-form scanned documents have not yet been quantitatively benchmarked**.
4. **Vertical text reading order**: Vertical columns are recognized and returned left-to-right (same as PaddleOCR). Reverse the order yourself if you need right-to-left reading.
5. **Platform & CI status**: Apple Silicon (`arm64`) + **macOS 14.0+** only. The static libraries and `libfastocr_ane.dylib` are built for `minos=14.0`, and the build fails on any API newer than macOS 14 (`-Werror=unguarded-availability-new`). They have **not been run on macOS 14 itself**: GitHub retired its `macos-14` runners on 2026-11-02, so [CI](https://github.com/mattheliu/silicon-ocr/blob/main/.github/workflows/ci.yml) runs on **macOS 15** and **macOS 26** (Python 3.9, 3.11, 3.13), and its OCR integration tests run only when `MODEL_BUNDLE_URL` is configured.
6. **2-D tiling residue**: On the 50 XFUND forms with `det_limit_side_len=2560` (2-D tiling), 7 pairs of partially overlapping boxes (overlap 62–69%) still carry the same text twice, and a few neighbouring words that a tile edge split are returned as one box.
7. **Concurrency model**: Each `RapidOCR` / `PaddleOCR` engine instance is thread-safe via an engine-level lock (one call executes at a time per instance, and `close()` waits for in-flight calls). For parallel multi-request throughput, instantiate multiple engine objects (noting additional RAM usage per instance).

---

<a id="compatibility-matrix"></a>
<details>
<summary><strong>Compatibility Matrix (RapidOCR & PaddleOCR)</strong></summary>

| Parameter / Feature | `RapidOCR` | `PaddleOCR` | Notes |
|---|---|---|---|
| Input: path / bytes / PIL / uint8 ndarray (BGR, RGB, gray, RGBA, LA) | Supported | Supported | EXIF auto-rotated; alpha composited. Non-uint8 → `TypeError`; URLs → `ValueError` |
| `use_det` / `det`, `use_rec` / `rec` | Supported | Supported | Positional args supported (`ocr(img, False)` runs rec-only) |
| `text_score` / `drop_score` / `text_rec_score_thresh` | Supported (0.5) | Supported (2.x: 0.5, 3.x: 0.0) | Applied only when detection runs |
| `det_limit_side_len` / `text_det_limit_side_len` | Partial | Partial | **Max-side** semantics here (RapidOCR default is `limit_type=min, 736`); `>1280` triggers tiling |
| DB params (`det_thresh`, `det_box_thresh`, `det_unclip_ratio` / `text_det_*`) | Supported | Supported | 0 is valid; defaults 0.3 / 0.6 / 1.5 (RapidOCR 3.x: 0.3 / 0.5 / 1.6) |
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
pip install --force-reinstall dist/silicon_ocr-*.whl

# 4. Run tests (set SILICON_OCR_REQUIRE_MODELS=1 to fail if models are missing)
pytest -v tests/

# Optional: regenerate all CoreML / MNN models & dicts from pinned PaddleOCR ONNX releases
python scripts/export_models.py --only all --out-dir /tmp/models_coreml
python scripts/export_mnn_and_dicts.py --out-dir /tmp/models_mnn
python bench/check_ane_placement.py /tmp/models_coreml --min-share 0.9
```

The sdist (`python -m build --sdist`) carries the sources and these build scripts but no prebuilt binary, so steps 1–2 must run before a wheel can be built from it.

### C ABI

Declared in [native/fastocr_ane.h](https://github.com/mattheliu/silicon-ocr/blob/main/native/fastocr_ane.h) (ABI v3). Start from `fastocr_config_init()` (negative or non-finite float thresholds mean default; `0` is a valid value). Image limits: 32,768 px per side, 100 MP max, 1 GiB max regular file, plus truncated-JPEG decompression-bomb rejection.

### RapidOCR `InferSession` Example

[examples/rapidocr_plugin.py](https://github.com/mattheliu/silicon-ocr/blob/main/examples/rapidocr_plugin.py) provides a `CoreMLInferSession` draft matching RapidOCR's `InferSession` interface (with `>1280 px` det tiling and blank-seam rec windowing). It is a draft for an upstream integration, not a plug-in for released RapidOCR: `infer_argmax` is currently on RapidOCR's GitHub `main` branch (not PyPI `rapidocr==3.10.0`), and RapidOCR's factory would need to register it.

</details>

---

## Licenses

- Repository source code: **Apache License 2.0** ([LICENSE](https://github.com/mattheliu/silicon-ocr/blob/main/LICENSE)).
- Prebuilt wheel (statically links MNN 3.6.2 + embedded `half.hpp` / FlatBuffers / Skia matrix / TensorFlow-derived code, and libjpeg-turbo 3.1.0): `Apache-2.0 AND MIT AND BSD-3-Clause AND IJG AND Zlib` — full attributions in [THIRD_PARTY_NOTICES.md](https://github.com/mattheliu/silicon-ocr/blob/main/THIRD_PARTY_NOTICES.md) (bundled in every wheel).
- Pre-trained PP-OCRv6 models & dictionaries (distributed separately in the model bundle): Apache License 2.0, Copyright (c) PaddlePaddle Authors (see `LICENSE` and `NOTICE.md` inside the bundle).
