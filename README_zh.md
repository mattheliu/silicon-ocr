# silicon-ocr

**专为 Apple Silicon（M1–M4）打造的本地高速中英文 OCR 引擎。**
直接把 PP-OCRv6 跑在 **Apple Neural Engine（ANE）+ GPU + CPU** 上，单个 1.3 MB 二进制包开箱即用——零云端调用、不依赖 PyTorch / ONNX Runtime，提供与 **RapidOCR** 和 **PaddleOCR** 兼容的常用调用子集。

[![CI](https://github.com/mattheliu/silicon-ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/mattheliu/silicon-ocr/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/silicon-ocr)](https://pypi.org/project/silicon-ocr/)
[![macOS](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-black)](https://github.com/mattheliu/silicon-ocr)
[![Python](https://img.shields.io/badge/python-3.9--3.13-blue)](https://pypi.org/project/silicon-ocr/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/mattheliu/silicon-ocr/blob/main/LICENSE)

[English](https://github.com/mattheliu/silicon-ocr/blob/main/README.md) | **中文说明**

> 独立开源项目，与 RapidAI 或 PaddlePaddle 官方无隶属关系。

![silicon-ocr — Apple Silicon 原生本地 OCR](https://raw.githubusercontent.com/mattheliu/silicon-ocr/main/docs/social_preview.png)

---

## 30 秒上手

**系统要求**：Apple Silicon Mac（`arm64`）、**macOS 14.0+**（按 `minos=14.0` 编译，CI 实测于 macOS 15 与 26，详见下方[已知限制](#已知限制)）、Python 3.9–3.13。

```bash
pip install silicon-ocr
silicon-ocr download        # 自动从 GitHub Release 下载并校验 PP-OCRv6 模型包（约 94 MB）
silicon-ocr ocr page.jpg    # 直接在终端输出识别文字
```

Python 调用：

```python
from silicon_ocr import SiliconOCR

ocr = SiliconOCR()          # 默认 cascade 模式：速度与精度兼顾
res = ocr("page.jpg")
print(res.txts)             # 识别出的文本行列表（空页返回 None）
```

### 三种模式怎么选？

| 模式 | 适用场景 | 词表规模 | 默认硬件分工 |
|---|---|---|---|
| `cascade` *（默认）* | 日常简体中文/英文文档、截图、PDF 批量识别 | 6,905 常用字 + 18,709 字兜底 | 检测走 **ANE**；一/二阶段识别默认走 **GPU**（超 1280 px 长行或回退走 CPU MNN） |
| `accurate` | 日文、繁体、生僻字、密集表格 | 18,709 字全量识别（`small_rec`） | 检测走 **ANE**；识别默认走 **GPU**（`rec_engine="gpu"`，超 1280 px 长行或回退走 CPU MNN） |
| `tiny` | 纯简中/英文追求极限吞吐 | 6,905 常用字 | 检测走 **ANE**；识别走 **GPU**（超 1280 px 长行走 CPU MNN） |

如果想让识别完全不占用 GPU，传 `rec_engine="ane"`（一阶段走神经网络引擎，cascade 二阶段走 CPU MNN）；传 `rec_engine="both"` 可按行在 ANE 与 GPU 间交替执行。

---

## 核心特点

- **Apple Silicon ANE + GPU 原生执行**：18 个静态形状 FP16 Core ML 模型桶 + 编译期形状折叠 + 图内 `argmax` + 按桶懒加载与失败自动降级（加载到 ANE 时，检测 **98.9%**、tiny 识别 **95.2%**、small 识别 **97.7%** 算子落在 ANE，可用 `python bench/check_ane_placement.py` 复现）。
- **常用接口兼容子集**：覆盖 **RapidOCR**（v1 元组 / v2/v3 属性）和 **PaddleOCR**（2.x `.ocr()` / 3.x `.predict()`）的常用调用方式；不支持的参数会发出 `UserWarning`（完整差异见英文版 [Compatibility Matrix](https://github.com/mattheliu/silicon-ocr/blob/main/README.md#compatibility-matrix)）。
- **对真实场景图片友好**：
  - 长截图、超长小票、宽幅全景图自动切块与拼接去重；
  - 手机拍摄带 EXIF 旋转的图片自动扶正（8 种方向全覆盖）；
  - 透明底 PNG / RGBA / LA 按文字边缘亮度自动选黑底或白底合成；
  - 空白页干净返回 0 框。
- **自带 CLI 与本地 HTTP 服务**：一行命令批量识别文件夹，或启动零第三方依赖的常驻本地 HTTP 接口（`silicon-ocr serve`）。
- **干净可靠**：静态链接 MNN 3.6.2 与 libjpeg-turbo 3.1.0（按 `minos=14.0` 编译，无外部动态库依赖），线程安全、模型包 SHA-256 强制校验，在 **macOS 15 & macOS 26**（Python 3.9 / 3.11 / 3.13）全量 CI 通过。

---

## 常用示例

### 1. Python（RapidOCR 风格）

```python
from silicon_ocr import SiliconOCR  # RapidOCR 别名，也可直接 from silicon_ocr import RapidOCR

ocr = SiliconOCR(mode="cascade")

# 属性风格（v2/v3）
out = ocr("page.jpg")
print(out.txts, out.scores, out.boxes)

# 元组风格（rapidocr_onnxruntime 1.4.x）
result, elapse = ocr("page.jpg")

# 多页跨图流水线批处理（适合 PDF / 文件夹）
pages, total_sec = ocr.batch(["p1.jpg", "p2.jpg", "p3.jpg"])

# 流式分批生成器（大 PDF 控内存）
for page in ocr.iter_batch(image_generator, chunk_size=16):
    print(page.txts)

# 仅识别 / 仅检测
rec_only = ocr(line_crop_bgr, use_det=False)
det_only = ocr("page.jpg", use_rec=False)
```

支持输入：本地文件路径、`bytes`、`PIL.Image`、`uint8` `numpy` 数组（默认 BGR，RGB 传 `is_rgb=True`，支持灰度/RGBA/LA）。非 `uint8` 数组抛出 `TypeError`；`http(s)://` URL 抛出 `ValueError`（不会隐式发网络请求）。

### 2. Python（PaddleOCR 2.x / 3.x 风格）

```python
from silicon_ocr import PaddleOCR

ocr = PaddleOCR(mode="cascade")

# PaddleOCR 3.x
res = ocr.predict(["p1.jpg", "p2.jpg"])
print(res[0]["rec_texts"], res[0]["rec_scores"])
res[0].save_to_json("out/")

# PaddleOCR 2.x
res2 = ocr.ocr("p1.jpg")
lines = ocr.ocr([crop1, crop2], det=False)
```

### 3. CLI 与本地 HTTP 服务

```bash
# 单张 / 批量识别（stdout 只输出纯文本，耗时统计走 stderr）
silicon-ocr ocr page.jpg
silicon-ocr ocr --mode accurate --out result.json pages/*.jpg

# 启动常驻本地 HTTP 服务（默认仅监听本机回环地址，校验 Host，禁用 image_path）
silicon-ocr serve --host 127.0.0.1 --port 8123

# 直接 POST 图片字节（或 JSON {"image_base64": "..."}）
curl -X POST http://127.0.0.1:8123/ocr --data-binary @page.jpg
```

---

## 速度与精度（实测数据）

![silicon-ocr v0.2.0 实测对比信息图](https://raw.githubusercontent.com/mattheliu/silicon-ocr/main/docs/benchmark_infographic_zh.png)

以下所有 `silicon-ocr` 数值均**原样取自** [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json)（基于 `v0.2.0` 由 [bench/run_benchmark.py](https://github.com/mattheliu/silicon-ocr/blob/main/bench/run_benchmark.py) 录制、[bench/plot_benchmark.py](https://github.com/mattheliu/silicon-ocr/blob/main/bench/plot_benchmark.py) 绘图）。

> **测试环境说明**：[bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json) 录于 **Apple M1（8 GB 内存）、macOS 26.6.2、插电状态**（`loadavg` 前：`2.13, 3.24, 3.76`；后：`2.24, 2.93, 3.57`）。可在自己机器上运行 `python bench/run_benchmark.py --xfund-dir <dir> --runs 5 && python bench/plot_benchmark.py` 复现。

### 冷启动（独立子进程，取自 `bench/results.json`）

> 启用按桶懒加载后，初始化引擎（`引擎加载`）仅校验文件并载入 MNN 兜底模型；首次推理（`首次推理`）再按图片尺寸编译（`empty_cache`）或从 `~/Library/Caches/silicon-ocr/mlmodelc/` 读取（`warm_cache`）对应的 Core ML 桶。以下数据测于 4 行合成测试图（`lines=4`）：

| 模式 | 缓存状态 | 引擎加载耗时 | 首次推理（4 行图） | 说明 |
|---|---|---:|---:|---|
| `cascade` | `empty_cache`（首次） | **30 ms** | **1,359.1 ms** | 含所用桶的一次性 Core ML 编译 |
| `cascade` | `warm_cache`（后续） | **9 ms** | **162.3 ms** | 复用 `.mlmodelc` 缓存 |
| `accurate` | `empty_cache`（首次） | **8 ms** | **1,264.6 ms** | `rec_engine="gpu"`，含一次性编译 |
| `accurate` | `warm_cache`（后续） | **8 ms** | **244.8 ms** | `rec_engine="gpu"`，复用缓存 |

### 预热吞吐与精度（XFUND 50 页 A4 中文表格 + 20 页合成洁净中英图）

| 配置 | XFUND 50 页批处理（5 次中位数） | 单张 A4 | 吞吐 | 留出集 25 页 Char F1 / 2-gram F1 | 合成中英 20 页 Char F1 / 2-gram / NED |
|---|---:|---:|---:|---:|---:|
| 1. ONNX Runtime CPU（原图 `small`）* | ~3,850 ms/页 | — | 0.26 页/秒 | 99.26% / — | — |
| 2. MNN CPU（`det<=1600`, `small`）* | ~520 ms/页 | — | 1.9 页/秒 | 99.43% / — | — |
| 3. MNN CPU Cascade（`det<=1280`）* | ~215 ms/页 | — | 4.7 页/秒 | 99.41% / — | — |
| 4. `silicon-ocr` `accurate`（`gpu`） | **233.5 ms/页** (233.2–235.5) | **405.1 ms** | 4.3 页/秒 | **99.40%** / 97.69% | **100.00%** / 100.00% / 100.00% |
| 5. `silicon-ocr` `cascade`（`gpu`） | **70.5 ms/页** (70.2–72.6) | **181.0 ms** | 14.2 页/秒 | **99.38%** / 97.62% | **100.00%** / 100.00% / 100.00% |
| 6. `silicon-ocr` `tiny`（`gpu`） | **64.2 ms/页** (63.8–64.7) | **154.6 ms** | 15.6 页/秒 | **99.34%** / 97.48% | **100.00%** / 100.00% / 100.00% |

*\*重要说明：*
- *步骤 1–3 的耗时与留出集 25 页精度是在同机同数据集上用外部 CPU 评测脚本测得的历史基线，硬编码在 [bench/plot_benchmark.py](https://github.com/mattheliu/silicon-ocr/blob/main/bench/plot_benchmark.py) 中，**无法从本仓库重新生成**。将步骤 5 直接对比步骤 1 会混入分辨率缩放（`det<=1280`）、省略方向/矫正模块和级联策略的影响；在同样 `det<=1280` + 级联下（步骤 3 → 步骤 5），本次记录比值约为 **3.1×**，但步骤 3 未记录当时系统负载与环境，该比值仅供参考。*
- *精度指标均在 `text_score=0.0` 下测得（默认 `text_score=0.5` 会额外丢弃低置信度行，未在 `bench/results.json` 中评测）；Char F1 为页级字符多重集 micro-F1，不评测框 IoU 或阅读顺序；cascade 阈值（0.5）曾在偶数页上调参（调参脚本不在本仓库），因此单独报告奇数留出集 25 页；20 页合成集为 Pillow 渲染洁净文本，不代表真实非表格扫描件。*

---

## 已知限制

1. **无方向分类与版面矫正模块**：不包含文本行方向分类（`cls`，不自动纠正 180° 倒置行）、文档方向分类或 UVDoc 曲面矫正；传入相关参数会发出 `UserWarning`。
2. **词表与级联漏检风险**：`tiny_rec` 词表仅含 6,905 字（简体中文 + ASCII/数字，不含日文假名/汉字）。`mode="cascade"` 仅对低置信度行（`min_char_prob < cascade_thr`）触发 `small_rec` 复核；若词表外字符与某个简中字字形相近，可能以高置信度被误识而跳过复核——在一次合成日文样本抽查中（非基准测试集），`cascade` 将 **渋** 误识为 **浅**，而 `accurate` 识别正确。日文、繁体或生僻字场景请使用 `mode="accurate"`。
3. **未评测语种与真实非表格场景**：尽管 `accurate` 使用 18,709 字的 `PP-OCRv6_small` 词表，但**日文、繁体中文、古籍以及真实非表格扫描件/拍照文档目前尚未做定量精度评测**。
4. **竖排文本阅读顺序**：竖排文本列可正常识别，但输出顺序为从左到右（与 PaddleOCR 一致）；如需传统从右到左顺序请自行反转列表。
5. **平台与 CI 覆盖范围**：仅支持 Apple Silicon（`arm64`）+ **macOS 14.0+**。静态库与 `libfastocr_ane.dylib` 均按 `minos=14.0` 编译并开启 `-Werror=unguarded-availability-new`，但**未在 macOS 14 真机或 runner 上实测运行**（GitHub 已于 2026-11-02 退役 `macos-14` runner，[CI](https://github.com/mattheliu/silicon-ocr/blob/main/.github/workflows/ci.yml) 在 **macOS 15** 与 **macOS 26** 上跑全量测试，且 OCR 集成测试需配置 `MODEL_BUNDLE_URL`）。
6. **二维切块边界残留**：在 50 页 XFUND 表格开启 `det_limit_side_len=2560`（二维切块）时，仍有 7 对部分重叠框（重叠率 62–69%）会输出重复文本，且少数被切口截断的相邻词会被合并为同一个框。
7. **并发模型**：单个 `RapidOCR` / `PaddleOCR` 实例内部通过引擎级互斥锁串行执行（线程安全，且 `close()` 会等待在途调用结束）。如需多请求并发吞吐，请创建多个实例（注意每个实例会占用额外内存）。

---

## 开源许可

- 本仓库源码：[Apache License 2.0](https://github.com/mattheliu/silicon-ocr/blob/main/LICENSE)
- 二进制 wheel 静态链接组件声明（`Apache-2.0 AND MIT AND BSD-3-Clause AND IJG AND Zlib`）见 [THIRD_PARTY_NOTICES.md](https://github.com/mattheliu/silicon-ocr/blob/main/THIRD_PARTY_NOTICES.md)（已随每个 wheel 打包）
- 预训练 PP-OCRv6 模型权重与词表源自 PaddleOCR（Apache-2.0），随模型包单独分发
