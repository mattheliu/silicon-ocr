# silicon-ocr

An independent Apple Silicon (**ANE + GPU + CPU**) native PP-OCRv6 inference engine for macOS 14+ (arm64), providing a compatible call-style subset for **RapidOCR (v1 & v2/v3)** and **PaddleOCR (2.x & 3.x)**, plus an example `CoreMLInferSession` written against RapidOCR's `InferSession` interface (see the caveats in [Section 4](#4-rapidocr-infersession-engine-example)).

> **Affiliation Notice**:
> - This is an independent project providing RapidOCR / PaddleOCR compatible calling conventions. It is **not affiliated with or endorsed by RapidAI or PaddlePaddle**.

![XFUND A4 Stepped Benchmark](https://raw.githubusercontent.com/mattheliu/silicon-ocr/main/docs/benchmark_linechart.png)

---

## Highlights

- **Apple Neural Engine + GPU execution**: 18 static-shape FP16 CoreML `.mlpackage` buckets (6 detection + 6 tiny rec + 6 small rec) with compile-time shape folding and in-graph `argmax`/`max_prob`. When loaded for the ANE, Core ML's compute plan schedules 98.9% of detection ops, 95.2% of tiny-rec ops and 97.7% of small-rec ops on it (reproduce with `python bench/check_ane_placement.py`).
  - Which unit runs what by default: detection always runs on the **ANE**. Recognition runs on the **GPU** in `cascade` and `tiny` mode (`rec_engine="gpu"`), and alternates line by line between ANE and GPU in `accurate` mode (`rec_engine="both"`). Pass `rec_engine="ane"` to keep recognition on the ANE as well. Lines wider than the largest bucket and the cascade's second pass run on the CPU (MNN).
- **Real-world input handling**:
  - Automatic tiling for tall screenshots, wide panoramas and `det_limit_side_len > 1280`. A line (or vertical column) is merged across tiles only where a tile edge actually split it, and copies of the same text from overlapping tiles are de-duplicated, keeping the longest copy.
  - EXIF 8-orientation auto-rotation on file, bytes, and PIL inputs.
  - Transparent-background PNG / RGBA / LA compositing. The background colour is taken from the anti-aliased edge pixels (partly transparent): light edges mean light text, which is put on black; otherwise the image is put on white. Without such pixels, the average of the visible pixels decides.
  - Blank pages return no lines.
- **Thread-safe**: Engine-level serialization prevents crashes under concurrent calls and `close()`; RAII thread guards and per-stage exception handlers turn errors inside the batch pipeline into per-item errors instead of aborting the process. Single-image and batch calls assign recognition lines to the ANE and GPU the same way, so they return the same text (checked on synthetic pages in the tests).
- **Self-contained macOS 14.0+ wheel**: Static MNN 3.6.2 (CPU+ARM82, logs routed to stderr) + libjpeg-turbo 3.1.0, built from pinned commits with `CMAKE_OSX_DEPLOYMENT_TARGET=14.0`; `-Werror=unguarded-availability-new` makes any API newer than macOS 14 a build error. Exports only `_fastocr_*` symbols, has no third-party dynamic library dependencies and bundles `THIRD_PARTY_NOTICES.md`.
- **Regenerable models**: `scripts/export_models.py` (CoreML) and `scripts/export_mnn_and_dicts.py` (MNN + dictionaries) rebuild the bundle's models from the PaddleOCR ONNX releases pinned in its `NOTICE.md`: the same programs, weights and dictionaries, with identical outputs. The files are not byte-identical: CoreML and MNN store random UUIDs and a conversion date, and CoreML serialises fields in varying order.
- **Content-hashed `.mlmodelc` cache**: Compiled models are atomically cached under `~/Library/Caches/silicon-ocr/mlmodelc/`, supporting read-only model directories and concurrent first-run compilation.

---

## Installation

**Requirements**: Apple Silicon Mac (`arm64`), **macOS 14.0+** (built for 14.0; CI runs on macOS 15 and 26, see [Known Limitations](#known-limitations)), Python 3.9+, `numpy>=1.21`.

Install the binary `macosx_14_0_arm64` wheel from [GitHub Releases](https://github.com/mattheliu/silicon-ocr/releases) (or PyPI once published; source archives are published on GitHub Releases rather than PyPI):

```bash
# Install the prebuilt macOS arm64 wheel:
pip install https://github.com/mattheliu/silicon-ocr/releases/download/v0.1.0/silicon_ocr-0.1.0-py3-none-macosx_14_0_arm64.whl
```

Download and verify the pre-converted model bundle (SHA-256 verified against the built-in registry before atomic extraction into `~/.cache/silicon-ocr/v0.1.0/`):

```bash
# Download from GitHub Releases (SHA-256 verified automatically):
silicon-ocr download

# Or install from a local bundle archive:
silicon-ocr download --archive dist/silicon-ocr-models-v0.1.0.tar.gz

# Inspect installed models & compiled .mlmodelc cache:
silicon-ocr models
```

Model lookup order: `model_dir` → `SILICON_OCR_MODELS` → `~/.cache/silicon-ocr/v0.1.0` → `~/.cache/silicon-ocr`. An explicit `model_dir` or `SILICON_OCR_MODELS` that does not contain the models raises `FileNotFoundError` instead of silently using another copy. Lookup **never** falls back to the current working directory and **never** downloads during `RapidOCR()` / `PaddleOCR()` initialization unless `auto_download=True` is passed.

---

## Quick Start

### 1. RapidOCR-compatible call style (v1 tuples & v2/v3 attributes)

```python
from silicon_ocr import SiliconOCR  # alias of RapidOCR (RapidOCR/PaddleOCR call styles also exported)

ocr = SiliconOCR(mode="cascade")  # "cascade" | "accurate" | "tiny"

# v2/v3 attribute style
out = ocr("page.jpg")
print(out.txts, out.scores, out.boxes)  # each is None when nothing was recognized

# v1 tuple style (rapidocr_onnxruntime 1.4.x shapes)
result, elapse = ocr("page.jpg")  # ([[box, text, score], ...], [det_s, cls_s, rec_s]) or (None, None)
first = ocr("page.jpg")[0]        # indexing works too

# High-throughput cross-image batch streaming
pages, total_sec = ocr.batch(["p1.jpg", "p2.jpg", "p3.jpg"])

# Bounded-memory generator for large PDFs / folders
for page in ocr.iter_batch(image_generator, chunk_size=16):
    print(page.txts)

# rec-only / det-only
rec_only = ocr(cropped_line_bgr, use_det=False)  # boxes=None; v1: ([[text, score]], [rec_s])
det_only = ocr("page.jpg", use_rec=False)        # txts=None; v1: ([box, ...], [det_s])
```

Inputs: file path, `bytes`, `PIL.Image`, or a **uint8** `numpy` array (BGR by default, `is_rgb=True` for RGB; gray / RGBA / LA accepted). Non-uint8 arrays raise `TypeError` (convert to uint8 first) and `http(s)://` URLs raise `ValueError` (download first; nothing is fetched implicitly). A file path must name a regular file of at most 1 GiB; directories, FIFOs and devices fail immediately instead of blocking. Images are limited to 32,768 px per side and 100 MP, and a JPEG whose data is far too small for the size its header declares is rejected (decompression-bomb guard). Decoding needs about 3 bytes per pixel, plus a temporary 4 bytes per pixel for formats other than JPEG; `batch()` decodes up to `decoders` (default 4) images at a time.

As in RapidOCR, the image may be passed as `img_content=` and `use_det`, `use_cls` and `use_rec` may be passed positionally (`ocr(img, False)` runs rec-only). Per-call `box_thresh` / `unclip_ratio` keyword arguments are ignored with a `UserWarning`; set `det_box_thresh` / `det_unclip_ratio` on the constructor instead. Rec-only and det-only calls return the same `RapidOCROutput` type with `boxes` or `txts`/`scores` set to `None`, not RapidOCR 3.x's separate `TextRecOutput` / `TextDetOutput` classes, and RapidOCR 3.x's result helpers (`vis()`, `to_json()`, `to_markdown()`, word boxes) are not provided. The DB defaults are PaddleOCR's (`det_box_thresh=0.6`, `det_unclip_ratio=1.5`); RapidOCR 3.x uses 0.5 / 1.6.

`batch()` / `iter_batch()` honour the constructor's `use_det` / `use_rec`. `text_score` (default 0.5) filters results only when detection runs; rec-only results are unfiltered, as in RapidOCR. For drop-in use with code written for `rapidocr_onnxruntime`, see [examples/patch_rapidocr_v1.py](https://github.com/mattheliu/silicon-ocr/blob/main/examples/patch_rapidocr_v1.py), which returns real tuples.

### 2. PaddleOCR-compatible call style (2.x `.ocr()` & 3.x `.predict()`)

```python
from silicon_ocr import PaddleOCR

ocr = PaddleOCR(mode="cascade")

# PaddleOCR 3.x style: list of PaddleV3Result (dict subclass)
res = ocr.predict(["p1.jpg", "p2.jpg"])
print(res[0]["rec_texts"], res[0]["rec_scores"], res[0]["rec_boxes"].dtype)  # int16
res[0].print()               # json_format / indent / ensure_ascii as in PaddleOCR
res[0].save_to_json("out/")  # writes out/p1_res.json (in-memory inputs: out/<timestamp>_<random>_res.json)

# PaddleOCR 2.x style (returns [None] on empty pages, applies drop_score=0.5 when det runs)
res2 = ocr.ocr("p1.jpg")                   # det / rec / cls may also be passed positionally
lines = ocr.ocr([crop1, crop2], det=False)  # [[(text, score), ...]] for a list of line crops
```

As in PaddleOCR 3.x, `dt_polys` is not filtered by score while `rec_*` are filtered by `text_rec_score_thresh` (default 0.0); unlike PaddleOCR, boxes whose recognized text is empty are dropped from both, and `page_index` is `None` for images. `save_to_img()` is not provided.

### 3. CLI & Local HTTP Server

```bash
# Single or batch OCR (clean stdout: OCR text only, stats go to stderr)
silicon-ocr ocr page.jpg
silicon-ocr ocr --mode accurate --out result.json pages/*.jpg

# Persistent local HTTP server (loopback only by default; image_path disabled by default)
silicon-ocr serve --host 127.0.0.1 --port 8123 --max-body-mb 50 --timeout 30 --max-connections 32

# Send raw image bytes (any non-JSON Content-Type) or JSON {"image_base64": ...}
curl -X POST http://127.0.0.1:8123/ocr --data-binary @page.jpg
```

HTTP behaviour:
- Only a request whose media type is exactly `application/json` is parsed as JSON; every other `Content-Type` (including curl's default form type, or none) is treated as raw image bytes. A `text/plain` request therefore cannot carry `image_path`.
- `image_path` JSON requests return `403` unless started with `--allow-path /safe/dir`. Relative paths are taken relative to that directory. The server opens the file itself without following a final symlink and checks the real path of the opened file, so a file swapped for a symlink after the check still cannot leak data from outside the directory (`403`). The path must be a regular file (`400` otherwise) no larger than `--max-body-mb` (`413` otherwise).
- When bound to a loopback address, requests whose `Host` header is not loopback return `403` (DNS-rebinding protection).
- Malformed JSON (including very deep nesting), invalid base64, undecodable images, a malformed `Content-Length` or any `Transfer-Encoding` return `400`; bodies larger than `--max-body-mb` (default 50 MB) return `413`.
- A client must send its complete request, headers and body, within `--timeout` seconds (default 30); otherwise the connection is closed (`408` if the body was cut short). At most `--max-connections` (default 32) connections are served at once; further ones get `503`.
- A `500` response says only "internal error"; the details go to the server's stderr.
- IPv6 loopback (`--host ::1`) is supported. Binding to a non-loopback `--host` prints a security warning.

### 4. RapidOCR `InferSession` engine example

[examples/rapidocr_plugin.py](https://github.com/mattheliu/silicon-ocr/blob/main/examples/rapidocr_plugin.py) contains a `CoreMLInferSession` written against RapidOCR's `InferSession` interface (`__init__(cfg)`, `__call__`, `infer_argmax`, `have_key`, `get_character_list`), with overlapping tiling for detection inputs larger than 1280 px and overlapping windows for recognition inputs wider than 1280 px (joined where both windows predict blank). If the PP-OCRv6 dictionary is not found, `get_dict_key_url()` raises instead of letting RapidOCR fall back to its default dictionary, which belongs to a different model. It is a draft for an upstream integration, not a plug-in for released RapidOCR: `infer_argmax` exists only on RapidOCR's GitHub `main` branch (PyPI `rapidocr==3.10.0` calls the session directly for recognition), and RapidOCR's engine factory would need to register it.

---

## Compatibility Matrix

| Parameter / Feature | `RapidOCR` | `PaddleOCR` | Notes |
|---|---|---|---|
| Input: path / bytes / PIL / uint8 ndarray (BGR, RGB, gray, RGBA, LA) | Supported | Supported | EXIF auto-rotated on file/bytes/PIL; alpha composited. Non-uint8 arrays → `TypeError`; URLs → `ValueError` |
| `use_det` / `det` | Supported | Supported | `False` runs rec-only on the whole input (`boxes=None`) |
| `use_rec` / `rec` | Supported | Supported | `False` runs det-only (`txts=None`) |
| `text_score` / `drop_score` / `text_rec_score_thresh` | Supported (0.5) | Supported (2.x: 0.5, 3.x: 0.0) | Applied only when detection runs |
| `det_limit_side_len` / `text_det_limit_side_len` | Partial | Partial | **Max-side** semantics here (RapidOCR's default is `limit_type=min, 736`); `>1280` triggers tiling |
| RapidOCR `det_thresh`, `det_box_thresh`, `det_unclip_ratio` | Supported | — | Matches Paddle DB post-processing; 0 is a valid value. Defaults 0.3 / 0.6 / 1.5 (RapidOCR 3.x: 0.3 / 0.5 / 1.6) |
| PaddleOCR `text_det_thresh`, `text_det_box_thresh`, `text_det_unclip_ratio` | — | Supported | Same as above (2.x `det_db_*` names are ignored with a warning) |
| v1 tuple shapes (`rapidocr_onnxruntime` 1.4.x) | Supported | — | `(None, None)` when empty; rec-only `[[text, score]]`; det-only `[box, ...]` |
| PaddleOCR 3.x result: item access, `.json`, `.print()`, `.save_to_json()` | — | Supported | `.save_to_img()` not provided |
| PaddleOCR 2.x `ocr(list_of_crops, det=False)` | — | Supported | Returns `[[(text, score), ...]]` |
| RapidOCR 3.x result helpers (`vis`, `to_json`, `to_markdown`, word boxes) | Unsupported | — | Draw `boxes` / `txts` yourself |
| `use_cls` / `cls` / `use_angle_cls` / `use_textline_orientation` | Unsupported | Unsupported | Emits `UserWarning`; 180° inverted lines are not corrected |
| `lang`, `params`, `*_model_path`, UVDoc / doc orientation | Unsupported | Unsupported | Emits `UserWarning` listing ignored keys (not for `lang="ch"` or for features set to `False`, which match this engine) |
| PDF input | Unsupported | Unsupported | Render pages yourself (see [examples/fast_pdf_ocr.py](https://github.com/mattheliu/silicon-ocr/blob/main/examples/fast_pdf_ocr.py)) |

---

## Benchmarks & Accuracy

Every `silicon-ocr` latency number below is taken **verbatim** from [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json) (generated by [bench/run_benchmark.py](https://github.com/mattheliu/silicon-ocr/blob/main/bench/run_benchmark.py) and plotted by [bench/plot_benchmark.py](https://github.com/mattheliu/silicon-ocr/blob/main/bench/plot_benchmark.py)).

> **Measurement Condition Caveat**: [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json) was recorded on an **Apple M1 (8 GB RAM), macOS 26.6.2, AC Power** while background desktop load was high (`loadavg` before: `10.52, 10.90, 10.49`; after: `8.06, 9.20, 9.83`). On an 8 GB Mac under loadavg > 2, memory swapping and CoreML scheduling introduce substantial latency variance (including cold-start spikes). Re-run `python bench/run_benchmark.py --xfund-dir <dir> --runs 5 && python bench/plot_benchmark.py` when `loadavg < 2` before final public release.

### Cold Start (fresh subprocess, from `bench/results.json`)

> These two runs did not record whether the `.mlmodelc` cache was empty. The 45.6 s `accurate` load most likely includes compiling the models on first use plus memory swapping, and is not what a later launch costs. `bench/run_benchmark.py` now measures each mode twice, with an empty cache (`empty_cache`) and then with that cache warm (`warm_cache`), and both numbers will replace this table after the low-load re-run.

| Mode | Engine Load | First Inference (896×528 screenshot) | Notes |
|---|---:|---:|---|
| `cascade` | **1.96 s** (1,957 ms) | **264.3 ms** | Recorded at `loadavg=10.52` |
| `accurate` | **45.57 s** (45,567 ms) | **465.4 ms** | Recorded at `loadavg=10.52` under 8 GB RAM swap pressure |

### Warmed Latency — Stepped Comparison on XFUND 50 A4 Chinese Forms

All `silicon-ocr` rows report the median and min–max over 5 runs from [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json); each mode runs in its own subprocess. Batch latency is the time per page when the 50 pages are processed as one batch:

| Step / Configuration | Batch Latency (ms/page) | Single A4 (ms) | Throughput | Notes |
|---|---:|---:|---:|---|
| 1. ONNX Runtime CPU (full-res, `small`) | ~3,850 ms | — | 0.26 img/s | External historical baseline* |
| 2. MNN CPU (`det<=1600`, `small`) | ~520 ms | — | 1.9 img/s | External historical baseline* |
| 3. MNN CPU Cascade (`det<=1280`) | ~215 ms | — | 4.7 img/s | External historical baseline* |
| 4. `silicon-ocr` `accurate` (`rec_engine="both"`) | **231.1 ms** (216.9–234.5 ms) | **296.4 ms** (292.8–348.4 ms) | **4.3 img/s** | From `bench/results.json` (`loadavg=10.5`) |
| 5. `silicon-ocr` `cascade` (`rec_engine="gpu"`) | **112.1 ms** (90.1–118.1 ms) | **283.8 ms** (253.4–374.9 ms) | **8.9 img/s** | From `bench/results.json` (`loadavg=10.5`) |
| 6. `silicon-ocr` `tiny` (`rec_engine="gpu"`) | **66.6 ms** (65.4–215.9 ms) | **136.8 ms** (136.1–140.4 ms) | **15.0 img/s** | From `bench/results.json` (`loadavg=10.5`) |

\* *Steps 1–3 (latency and the Holdout-25 accuracies below) were measured with a separate CPU benchmarking setup on the same machine and dataset; they are hard-coded in `bench/plot_benchmark.py` and cannot be regenerated from this repository. Comparing Step 5 directly to Step 1 mixes resolution scaling (`det<=1280`), omitting document orientation/unwarping/cls, and cascading. Holding `det<=1280` and cascading constant (Step 3 → Step 5) gives **~1.9×** in this `loadavg=10.5` run; Step 3's setup and load were not recorded, so treat this ratio as indicative. Step 5 runs detection on the ANE, recognition on the GPU and long lines on the CPU.*

**896×528 screenshot (0.47 MP, 30 lines, warmed median over 5 runs from `bench/results.json`)**:
- `cascade`: **93.8 ms** (min 52.9, max 124.5 ms)
- `accurate`: **224.8 ms** (min 162.0, max 392.6 ms)
- `tiny`: **96.0 ms** (min 76.1, max 126.2 ms)

### Accuracy

**Scoring metric**: NFKC-normalized, whitespace-stripped **Char F1** (page-level character multiset micro-F1; does not evaluate box IoU or reading order), alongside order-sensitive **2-gram F1** and **Entity NED**. All accuracy figures are computed with `text_score=0.0` (no confidence filtering). The default `text_score=0.5` additionally drops low-confidence lines; that setting is not measured in `bench/results.json`.

Because the `cascade` threshold (`0.5`) was chosen during development using the even-indexed XFUND pages (that tuning script is not part of this repository), we report the **held-out 25 odd-indexed XFUND pages** separately (comparing apples-to-apples against CPU Holdout-25 baselines: ORT full-res `small` **99.26%**, MNN `det<=1600` `small` **99.43%**, MNN `det<=1280` `cascade` **99.41%**). We also report a **20-page synthetic clean-rendered text dataset** (mixed Simplified Chinese + English + digits rendered via Pillow — *note: clean synthetic text, not real-world scanned non-form photos*):

| Mode | XFUND Holdout-25 Char F1 / 2-gram F1 | XFUND All-50 Char F1 / 2-gram F1 | Synthetic Clean-Rendered CN/EN (20 pages) Char F1 / 2-gram F1 / NED |
|---|---:|---:|---:|
| ORT CPU full-res `small` ref (Holdout-25) | **99.26%** / — | — | — |
| MNN CPU `det<=1600` `small` ref (Holdout-25) | **99.43%** / — | — | — |
| MNN CPU `det<=1280` `cascade` ref (Holdout-25) | **99.41%** / — | — | — |
| `silicon-ocr` `accurate` | **99.40%** / 97.69% | 98.85% / 97.05% | **100.00%** / 100.00% / 100.00% |
| `silicon-ocr` `cascade` | **99.38%** / 97.61% | 98.83% / 96.99% | **99.84%** / 99.67% / 99.80% |
| `silicon-ocr` `tiny` | **99.34%** / 97.48% | 98.81% / 96.87% | **99.80%** / 99.59% / 99.74% |

---

## Known Limitations

1. **No orientation / unwarping modules**: Does not include text-line orientation classification (`cls`, so 180° upside-down lines are not corrected), document orientation classification, or UVDoc geometric unwarping.
2. **Vocabulary & cascade caveat**: `tiny_rec` has a 6,905-character dictionary (Simplified Chinese + ASCII/digits, no Japanese kana/kanji). Cascade fallback (`mode="cascade"`) was tuned on Chinese forms and only re-runs low-confidence lines (`min_char_prob < cascade_thr`) with `small_rec`. Characters missing from the tiny dictionary usually get low confidence and are re-read correctly, but a visually similar out-of-vocabulary character can be misread with high confidence and slip through: in a spot check on a synthetic Japanese sample (not part of the benchmark), `cascade` read 渋 as 浅 while `accurate` read it correctly. Use `mode="accurate"` for Japanese or rare characters.
3. **Unbenchmarked scripts & real-world non-form accuracy**: Although `accurate` uses the 18,709-character `PP-OCRv6_small` vocabulary, Japanese, Traditional Chinese, historical texts, and real-world non-form scanned documents have **not yet been quantitatively benchmarked**.
4. **Vertical text reading order**: Vertical columns are recognized correctly but returned left-to-right (same as PaddleOCR). Reverse the order yourself if you need right-to-left reading.
5. **Platform & CI status**: Apple Silicon (`arm64`) + **macOS 14.0+** only. The static libraries and `libfastocr_ane.dylib` are built for `minos=14.0`, and the build fails on any API newer than macOS 14 (`-Werror=unguarded-availability-new`). They have not been run on macOS 14 itself: GitHub retired its macos-14 runners on 2026-11-02, so [the CI](https://github.com/mattheliu/silicon-ocr/blob/main/.github/workflows/ci.yml) runs on macOS 15 and 26, and its OCR tests run only when a hosted model bundle is configured (`MODEL_BUNDLE_URL`).
6. **Tiling residue**: on the 50 XFUND forms with `det_limit_side_len=2560` (2-D tiling), 7 pairs of partially overlapping boxes (overlap 62–69%) still carry the same text twice, and a few neighbouring words that a tile edge split are returned as one box.
7. **Concurrency model**: Each `RapidOCR` / `PaddleOCR` engine instance is thread-safe via an engine-level lock (one call executes at a time per instance, and `close()` waits for in-flight calls). For parallel multi-request throughput, instantiate multiple engine objects (note additional RAM usage per instance).

---

## Building From Source

```bash
# 1. Build static MNN 3.6.2 (CPU+ARM82, minos 14.0) & libjpeg-turbo 3.1.0 (minos 14.0).
#    Builds in a private temp dir and only replaces third_party/ after the minos check passes.
./third_party/build_deps.sh

# 2. Compile libfastocr_ane.dylib (minos 14.0, exports only _fastocr_*)
./native/build_dylib.sh

# 3. Build the macOS 14.0 arm64 wheel (fails if the dylib was not built) and install it
python -m build --wheel
pip install --force-reinstall dist/silicon_ocr-0.1.0-py3-none-macosx_14_0_arm64.whl

# 4. Run unit & integration tests against the installed wheel
#    (SILICON_OCR_REQUIRE_MODELS=1 turns missing models into failures)
pytest -v tests/

# Optional: regenerate the models from the pinned ONNX releases and check ANE placement
python scripts/export_models.py --only all --out-dir /tmp/models_coreml
python scripts/export_mnn_and_dicts.py --out-dir /tmp/models_mnn
python bench/check_ane_placement.py /tmp/models_coreml --min-share 0.9
```

The sdist (`python -m build --sdist`) carries the sources and these build scripts but no prebuilt binary, so steps 1–2 must run before a wheel can be built from it.

The C ABI is declared in [native/fastocr_ane.h](https://github.com/mattheliu/silicon-ocr/blob/main/native/fastocr_ane.h) (ABI version 3). C callers should start from `fastocr_config_init()`: since ABI 3, negative float thresholds mean "default" and 0 is a valid value, so a zero-initialised config is no longer equivalent to the defaults. Image strides must be 0 (packed) or at least `width * 3`. Single-image calls return `NULL` on failure (read `fastocr_last_error()` on the same thread); batch calls report a status and error per item.

---

## Licenses

- Source code in this repository: **Apache License 2.0** ([LICENSE](https://github.com/mattheliu/silicon-ocr/blob/main/LICENSE)). The wheel as a whole, which includes the statically linked libraries below, is declared as `Apache-2.0 AND MIT AND BSD-3-Clause AND IJG AND Zlib`.
- Statically linked libraries — MNN (Apache-2.0) together with code it bundles or derives from: `half.hpp` (MIT), FlatBuffers (Apache-2.0), Skia matrix code (BSD-3-Clause) and TensorFlow-derived code (Apache-2.0); and libjpeg-turbo (IJG + Modified BSD-3-Clause + zlib). See [THIRD_PARTY_NOTICES.md](https://github.com/mattheliu/silicon-ocr/blob/main/THIRD_PARTY_NOTICES.md) (bundled inside every wheel).
- Pre-trained PP-OCRv6 model weights & dictionaries (distributed separately): Apache License 2.0, Copyright (c) PaddlePaddle Authors (see `LICENSE` and `NOTICE.md` inside the model bundle).
