# silicon-ocr

**专为 Apple Silicon（M1–M4）打造的本地高速中英文 OCR 引擎。**
直接把 PP-OCRv6 跑在 **Apple Neural Engine（ANE）+ GPU + CPU** 上，单个 1.3 MB 二进制包开箱即用——零云端调用、不依赖 PyTorch / ONNX Runtime，并且兼容 **RapidOCR** 与 **PaddleOCR** 的调用习惯。

[![CI](https://github.com/mattheliu/silicon-ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/mattheliu/silicon-ocr/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/silicon-ocr)](https://pypi.org/project/silicon-ocr/)
[![macOS](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-black)](https://github.com/mattheliu/silicon-ocr)
[![Python](https://img.shields.io/badge/python-3.9--3.13-blue)](https://pypi.org/project/silicon-ocr/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/mattheliu/silicon-ocr/blob/main/LICENSE)

[English](https://github.com/mattheliu/silicon-ocr/blob/main/README.md) | **中文说明**

> 独立开源项目，与 RapidAI 或 PaddlePaddle 官方无隶属关系。

![XFUND A4 Stepped Benchmark](https://raw.githubusercontent.com/mattheliu/silicon-ocr/main/docs/benchmark_linechart.png)

---

## 30 秒上手

**系统要求**：Apple Silicon Mac（`arm64`）、**macOS 14.0+**、Python 3.9–3.13。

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
| `cascade` *（默认）* | 日常中英文文档、截图、PDF 批量识别 | 6,905 常用字 + 18,709 字兜底 | 检测走 **ANE**，识别走 **GPU**，低置信度行由 CPU 精修 |
| `accurate` | 日文、繁体、生僻字、密集表格 | 18,709 字全量识别 | 检测走 **ANE**，识别在 **ANE + GPU** 交替并行 |
| `tiny` | 纯简中/英文追求极限吞吐 | 6,905 常用字 | 检测走 **ANE**，识别走 **GPU** |

如果想让识别也全部跑在神经网络引擎上（把 GPU 空出来），传 `rec_engine="ane"` 即可。

---

## 核心特点

- **真正跑满 Apple Silicon**：18 个静态形状 FP16 Core ML 模型桶 + 编译期形状折叠 + 图内 `argmax`（加载到 ANE 时，检测 **98.9%**、tiny 识别 **95.2%**、small 识别 **97.7%** 算子落在 ANE，可用 `python bench/check_ane_placement.py` 一键复现）。
- **低成本迁移**：内置 **RapidOCR**（v1 元组 / v2/v3 属性）和 **PaddleOCR**（2.x `.ocr()` / 3.x `.predict()`）兼容接口，通常只需改一行 `import`。
- **对真实场景图片友好**：
  - 长截图、超长小票、宽幅全景图自动切块与拼接去重；
  - 手机拍摄带 EXIF 旋转的图片自动扶正（8 种方向全覆盖）；
  - 透明底 PNG / RGBA / LA 按文字边缘亮度自动选黑底或白底合成；
  - 空白页干净返回 0 框，不冒幽灵空框。
- **自带 CLI 与本地 HTTP 服务**：一行命令批量识别文件夹，或启动零第三方依赖的常驻本地 HTTP 接口（`silicon-ocr serve`）。
- **干净可靠**：静态链接 MNN 3.6.2 与 libjpeg-turbo 3.1.0（按 `minos=14.0` 编译，无外部动态库依赖），线程安全、模型包 SHA-256 强制校验，已在 **macOS 15 & macOS 26**（Python 3.9 / 3.11 / 3.13）全量 CI 通过。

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

支持输入：本地文件路径、`bytes`、`PIL.Image`、`uint8` `numpy` 数组（默认 BGR，RGB 传 `is_rgb=True`，支持灰度/RGBA/LA）。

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

# 启动常驻本地 HTTP 服务（默认仅监听本机回环地址，禁用 image_path）
silicon-ocr serve --host 127.0.0.1 --port 8123

# 直接 POST 图片字节（或 JSON {"image_base64": "..."}）
curl -X POST http://127.0.0.1:8123/ocr --data-binary @page.jpg
```

---

## 速度与精度（实测数据）

以下数据均直接取自 [bench/results.json](https://github.com/mattheliu/silicon-ocr/blob/main/bench/results.json)（**Apple M1 / 8 GB 内存 / macOS 26.6.2**，录于桌面高负载 `loadavg=10.5` 下，空闲负载下速度会更快；精度在 XFUND 留出集 25 页 A4 中文表格与 20 页中英混排合成图上测得）：

| 配置 | XFUND 50 页批处理 | 吞吐 | 留出集 25 页 Char F1 | 合成中英 20 页 Char F1 |
|---|---:|---:|---:|---:|
| ONNX Runtime CPU（原图 `small` 参考） | ~3,850 ms/页 | 0.26 页/秒 | 99.26% | — |
| MNN CPU Cascade（`det<=1280` 参考） | ~215 ms/页 | 4.7 页/秒 | 99.41% | — |
| `silicon-ocr` `accurate` | **231.1 ms/页** | 4.3 页/秒 | **99.40%** | **100.00%** |
| `silicon-ocr` `cascade` | **112.1 ms/页** | 8.9 页/秒 | **99.38%** | **99.84%** |
| `silicon-ocr` `tiny` | **66.6 ms/页** | 15.0 页/秒 | **99.34%** | **99.80%** |

> 完整细节、兼容矩阵、已知限制（无 180° 倒字方向分类与版面矫正、日文建议用 `accurate` 等）、源码编译与 C ABI 文档请参阅英文版 [README.md](https://github.com/mattheliu/silicon-ocr/blob/main/README.md)。

---

## 开源许可

- 本仓库源码：[Apache License 2.0](https://github.com/mattheliu/silicon-ocr/blob/main/LICENSE)
- 二进制 wheel 静态链接组件声明见 [THIRD_PARTY_NOTICES.md](https://github.com/mattheliu/silicon-ocr/blob/main/THIRD_PARTY_NOTICES.md)
- 预训练 PP-OCRv6 模型权重与词表源自 PaddleOCR（Apache-2.0），随模型包单独分发
