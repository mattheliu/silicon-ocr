"""Apple Silicon ANE + GPU + CPU OCR engine with RapidOCR/PaddleOCR-compatible call styles."""
from ._constants import VERSION as __version__
from ._native import NativeEngine, OcrPageResult
from .compat import PaddleOCR, PaddleV3Result, RapidOCR, RapidOCROutput

SiliconOCR = RapidOCR

__all__ = [
    "SiliconOCR",
    "RapidOCR",
    "RapidOCROutput",
    "PaddleOCR",
    "PaddleV3Result",
    "NativeEngine",
    "OcrPageResult",
    "__version__",
]
