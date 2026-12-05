"""Low-level ctypes binding to libfastocr_ane.dylib (ABI v3)."""
from __future__ import annotations

import ctypes
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._constants import (
    CLI_NAME,
    DEFAULT_BUNDLE_VERSION,
    DEFAULT_CACHE_ROOT,
    ENV_MODELS_DIR,
    EXPECTED_ABI_VERSION,
    PACKAGE_NAME,
)

MODE_MAP = {"cascade": 0, "accurate": 1, "tiny": 2}
REC_ENGINE_MAP = {"gpu": 0, "ane": 1, "both": 2}


class _FastOcrConfig(ctypes.Structure):
    _fields_ = [
        ("coreml_dir", ctypes.c_char_p),
        ("tiny_rec_mnn", ctypes.c_char_p),
        ("small_rec_mnn", ctypes.c_char_p),
        ("dict1_path", ctypes.c_char_p),
        ("dict2_path", ctypes.c_char_p),
        ("mode", ctypes.c_int),
        ("det_limit", ctypes.c_int),
        ("det_thresh", ctypes.c_float),
        ("box_thresh", ctypes.c_float),
        ("unclip_ratio", ctypes.c_float),
        ("cascade_thr", ctypes.c_float),
        ("rec_engine", ctypes.c_int),
        ("decoders", ctypes.c_int),
        ("cpu_workers", ctypes.c_int),
        ("decode_half", ctypes.c_int),
    ]


class _FastOcrLine(ctypes.Structure):
    _fields_ = [
        ("box", ctypes.c_float * 8),
        ("score", ctypes.c_float),
        ("text", ctypes.c_char_p),
    ]


class _FastOcrResult(ctypes.Structure):
    _fields_ = [
        ("lines", ctypes.POINTER(_FastOcrLine)),
        ("count", ctypes.c_int),
        ("det_ms", ctypes.c_double),
        ("rec_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("status", ctypes.c_int),
        ("error", ctypes.c_char_p),
    ]


class _FastOcrBatchResult(ctypes.Structure):
    _fields_ = [
        ("items", ctypes.POINTER(_FastOcrResult)),
        ("count", ctypes.c_int),
        ("total_ms", ctypes.c_double),
    ]


_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    dylib = Path(__file__).resolve().parent / "libfastocr_ane.dylib"
    if not dylib.exists():
        raise FileNotFoundError(f"Missing native library: {dylib}")
    lib = ctypes.CDLL(str(dylib))

    lib.fastocr_abi_version.argtypes = []
    lib.fastocr_abi_version.restype = ctypes.c_int
    abi = lib.fastocr_abi_version()
    if abi != EXPECTED_ABI_VERSION:
        raise RuntimeError(
            f"Native library ABI version mismatch: expected {EXPECTED_ABI_VERSION}, got {abi}"
        )

    lib.fastocr_last_error.argtypes = []
    lib.fastocr_last_error.restype = ctypes.c_char_p

    lib.fastocr_create.argtypes = [ctypes.POINTER(_FastOcrConfig)]
    lib.fastocr_create.restype = ctypes.c_void_p
    lib.fastocr_destroy.argtypes = [ctypes.c_void_p]
    lib.fastocr_destroy.restype = None

    lib.fastocr_run_bgr.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.fastocr_run_bgr.restype = ctypes.POINTER(_FastOcrResult)

    lib.fastocr_run_bgr_opts.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.fastocr_run_bgr_opts.restype = ctypes.POINTER(_FastOcrResult)

    lib.fastocr_run_bytes.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.fastocr_run_bytes.restype = ctypes.POINTER(_FastOcrResult)

    lib.fastocr_run_bytes_opts.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.fastocr_run_bytes_opts.restype = ctypes.POINTER(_FastOcrResult)

    lib.fastocr_run_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.fastocr_run_file.restype = ctypes.POINTER(_FastOcrResult)

    lib.fastocr_run_file_opts.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.fastocr_run_file_opts.restype = ctypes.POINTER(_FastOcrResult)

    lib.fastocr_free_result.argtypes = [ctypes.POINTER(_FastOcrResult)]
    lib.fastocr_free_result.restype = None

    lib.fastocr_run_files_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
    ]
    lib.fastocr_run_files_batch.restype = ctypes.POINTER(_FastOcrBatchResult)

    lib.fastocr_run_bgrs_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    lib.fastocr_run_bgrs_batch.restype = ctypes.POINTER(_FastOcrBatchResult)

    lib.fastocr_free_batch_result.argtypes = [ctypes.POINTER(_FastOcrBatchResult)]
    lib.fastocr_free_batch_result.restype = None

    _LIB = lib
    return lib


def _native_err(lib: ctypes.CDLL, fallback: str) -> str:
    raw = lib.fastocr_last_error()
    msg = raw.decode("utf-8", errors="replace").strip() if raw else ""
    return msg if msg else fallback


def resolve_model_paths(
    model_dir: Optional[Union[str, os.PathLike]] = None,
    *,
    auto_download: bool = False,
) -> Tuple[str, str, str, str, str]:
    """Locate CoreML static models, FP16 MNN fallback models, and dicts.

    Search order (never falls back to current working directory, never downloads implicitly,
    and never silently falls back when an explicit `model_dir` or `SILICON_OCR_MODELS` is missing):
      1. Explicit `model_dir` argument (exclusive if provided)
      2. `SILICON_OCR_MODELS` environment variable (exclusive if set)
      3. `~/.cache/silicon-ocr/<bundle_version>` and `~/.cache/silicon-ocr`
    """
    def _try_root(root: Path) -> Optional[Tuple[str, str, str, str, str]]:
        coreml_d = root / "models_coreml" if (root / "models_coreml").is_dir() else root
        mnn_d = root / "models_mnn" if (root / "models_mnn").is_dir() else root
        if (coreml_d / "det_1280x896.mlpackage").exists() or (coreml_d / "det_1280x896.mlmodelc").exists():
            tiny_mnn = mnn_d / "PP-OCRv6_tiny_rec_fp16.mnn"
            small_mnn = mnn_d / "PP-OCRv6_small_rec_fp16.mnn"
            dict1 = mnn_d / "PP-OCRv6_tiny_rec.dict.txt"
            dict2 = mnn_d / "PP-OCRv6_small_rec.dict.txt"
            return str(coreml_d), str(tiny_mnn), str(small_mnn), str(dict1), str(dict2)
        return None

    if model_dir is not None and os.fspath(model_dir) != "":
        found = _try_root(Path(model_dir))
        if found:
            return found
        raise FileNotFoundError(
            f"Could not locate {PACKAGE_NAME} models in explicit model_dir={os.fspath(model_dir)!r}."
        )

    env_dir = os.environ.get(ENV_MODELS_DIR)
    if env_dir:
        found = _try_root(Path(env_dir))
        if found:
            return found
        raise FileNotFoundError(
            f"Could not locate {PACKAGE_NAME} models in {ENV_MODELS_DIR}={env_dir!r}."
        )

    for root in (DEFAULT_CACHE_ROOT / DEFAULT_BUNDLE_VERSION, DEFAULT_CACHE_ROOT):
        found = _try_root(root)
        if found:
            return found

    if auto_download:
        from .models import download_bundle

        installed = download_bundle(dest_root=DEFAULT_CACHE_ROOT, version=DEFAULT_BUNDLE_VERSION)
        return resolve_model_paths(installed, auto_download=False)

    raise FileNotFoundError(
        f"Could not locate {PACKAGE_NAME} models in `{DEFAULT_CACHE_ROOT}`.\n"
        f"Install models via:\n"
        f"  {CLI_NAME} download --archive <silicon-ocr-models-{DEFAULT_BUNDLE_VERSION}.tar.gz>\n"
        f"  {CLI_NAME} download --url <https://...tar.gz>   (checksum taken from the built-in registry)\n"
        f"or pass `model_dir=...` / set `{ENV_MODELS_DIR}=/path/to/models`."
    )


@dataclass
class OcrPageResult:
    boxes: List[List[List[float]]]   # N x 4 x 2
    txts: List[str]
    scores: List[float]
    det_ms: float
    rec_ms: float
    total_ms: float
    status: int = 0
    error: Optional[str] = None


def _unpack_c_result(res: _FastOcrResult) -> OcrPageResult:
    n = res.count
    boxes: List[List[List[float]]] = []
    txts: List[str] = []
    scores: List[float] = []
    for i in range(n):
        ln = res.lines[i]
        b = ln.box
        boxes.append([[b[0], b[1]], [b[2], b[3]], [b[4], b[5]], [b[6], b[7]]])
        txts.append(ln.text.decode("utf-8", errors="replace") if ln.text else "")
        scores.append(float(ln.score))
    err_str = res.error.decode("utf-8", errors="replace") if res.error else None
    return OcrPageResult(
        boxes=boxes,
        txts=txts,
        scores=scores,
        det_ms=float(res.det_ms),
        rec_ms=float(res.rec_ms),
        total_ms=float(res.total_ms),
        status=int(res.status),
        error=err_str,
    )


def _composite_alpha(color: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
    """Composite onto a solid background; same rule as the native ImageIO decoder.

    The background is chosen from partially transparent pixels (anti-aliased glyph edges over
    transparency): bright edges -> black background, otherwise white. Large opaque regions such as
    a white card must not decide it. Without partial pixels, use the mean of all visible pixels.
    """
    alpha = alpha_u8.astype(np.float32)[..., None] / 255.0
    fg = color.astype(np.float32)
    edge_mask = (alpha_u8 > 16) & (alpha_u8 < 255)
    fg_mask = alpha_u8 > 16
    bg = 255.0
    if np.any(alpha_u8 < 255):
        ref_mask = edge_mask if np.any(edge_mask) else fg_mask
        if np.any(ref_mask) and float(fg[ref_mask].mean()) > 220.0:
            bg = 0.0
    return np.clip(fg * alpha + bg * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)


def _prepare_ndarray(arr: np.ndarray, is_rgb: bool = False) -> Tuple[np.ndarray, bool]:
    """Normalize uint8 numpy image (gray/LA/RGBA/BGRA/non-contiguous) to contiguous uint8 HxWx3."""
    if arr.dtype != np.uint8:
        raise TypeError(
            f"Expected uint8 image ndarray, got dtype={arr.dtype}. "
            "Convert image to uint8 in [0, 255] before calling OCR."
        )
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
        is_rgb = False
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
        is_rgb = False
    elif arr.ndim == 3 and arr.shape[2] == 2:
        # Grayscale + Alpha (LA)
        lum = _composite_alpha(arr[:, :, 0:1], arr[:, :, 1])
        arr = np.repeat(lum, 3, axis=2)
        is_rgb = False
    elif arr.ndim == 3 and arr.shape[2] == 4:
        # RGBA / BGRA -> composite alpha onto solid background
        arr = _composite_alpha(arr[:, :, :3], arr[:, :, 3])
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    # A single-row view can count as C-contiguous while its row stride is negative or short
    # (e.g. img[::-1] of a 1-row image); native code needs stride >= width * 3.
    # (np.ascontiguousarray would return such a view unchanged, so copy explicitly.)
    if not arr.flags["C_CONTIGUOUS"] or arr.strides[0] != arr.shape[1] * 3:
        arr = arr.copy(order="C")
    return arr, is_rgb


def _prepare_pil(img) -> Tuple[np.ndarray, bool]:
    """Apply EXIF transpose and alpha compositing for PIL.Image inputs."""
    try:
        from PIL import ImageOps  # type: ignore

        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    mode = getattr(img, "mode", "")
    info = getattr(img, "info", {}) or {}
    if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in info):
        arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    else:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return _prepare_ndarray(arr, is_rgb=True)



def _reject_url(x) -> None:
    """URLs are not fetched (no implicit network access); fail clearly instead of 'file not found'."""
    if isinstance(x, str) and x.lower().startswith(("http://", "https://")):
        raise ValueError(f"URL inputs are not supported (got {x!r}); download the image and pass a local path or bytes.")

class NativeEngine:
    def __init__(
        self,
        model_dir: Optional[Union[str, os.PathLike]] = None,
        mode: str = "cascade",
        rec_engine: str = "gpu",
        det_limit: int = 1280,
        det_thresh: float = 0.3,
        box_thresh: float = 0.6,
        unclip_ratio: float = 1.5,
        cascade_thr: float = 0.5,
        decoders: int = 4,
        cpu_workers: int = 0,
        decode_half: bool = False,
        auto_download: bool = False,
    ):
        if mode not in MODE_MAP:
            raise ValueError(f"mode must be one of {list(MODE_MAP)}, got {mode!r}")
        if rec_engine not in REC_ENGINE_MAP:
            raise ValueError(f"rec_engine must be one of {list(REC_ENGINE_MAP)}, got {rec_engine!r}")
        coreml_d, tiny_mnn, small_mnn, dict1, dict2 = resolve_model_paths(
            model_dir, auto_download=auto_download
        )
        self._lib = _get_lib()
        cfg = _FastOcrConfig(
            coreml_dir=coreml_d.encode("utf-8"),
            tiny_rec_mnn=tiny_mnn.encode("utf-8"),
            small_rec_mnn=small_mnn.encode("utf-8"),
            dict1_path=dict1.encode("utf-8"),
            dict2_path=dict2.encode("utf-8"),
            mode=MODE_MAP[mode],
            det_limit=int(det_limit),
            det_thresh=float(det_thresh),
            box_thresh=float(box_thresh),
            unclip_ratio=float(unclip_ratio),
            cascade_thr=float(cascade_thr),
            rec_engine=REC_ENGINE_MAP[rec_engine],
            decoders=int(decoders),
            cpu_workers=int(cpu_workers),
            decode_half=1 if decode_half else 0,
        )
        self._call_lock = threading.RLock()
        self._handle = self._lib.fastocr_create(ctypes.byref(cfg))
        if not self._handle:
            raise RuntimeError(_native_err(self._lib, "Failed to initialize Apple Silicon ANE OCR engine."))

    def close(self) -> None:
        lock = getattr(self, "_call_lock", None)
        if lock is None:
            if getattr(self, "_handle", None):
                self._lib.fastocr_destroy(self._handle)
                self._handle = None
            return
        with lock:
            if getattr(self, "_handle", None):
                self._lib.fastocr_destroy(self._handle)
                self._handle = None

    def __del__(self) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if not getattr(self, "_handle", None):
            raise RuntimeError("NativeEngine has already been closed.")

    def run_one(
        self,
        img,
        *,
        is_rgb: bool = False,
        use_det: bool = True,
        use_rec: bool = True,
    ) -> OcrPageResult:
        with self._call_lock:
            self._ensure_open()
            ud = 1 if use_det else 0
            ur = 1 if use_rec else 0
            _reject_url(img)
            if isinstance(img, (str, os.PathLike)):
                ptr = self._lib.fastocr_run_file_opts(self._handle, os.fspath(img).encode("utf-8"), ud, ur)
            elif isinstance(img, (bytes, bytearray, memoryview)):
                b = bytes(img)
                ptr = self._lib.fastocr_run_bytes_opts(self._handle, b, len(b), ud, ur)
            elif isinstance(img, np.ndarray):
                arr, rgb = _prepare_ndarray(img, is_rgb=is_rgb)
                h, w = arr.shape[:2]
                ptr = self._lib.fastocr_run_bgr_opts(
                    self._handle,
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    w,
                    h,
                    arr.strides[0],
                    1 if rgb else 0,
                    ud,
                    ur,
                )
            elif hasattr(img, "convert") and hasattr(img, "size"):
                arr, rgb = _prepare_pil(img)
                h, w = arr.shape[:2]
                ptr = self._lib.fastocr_run_bgr_opts(
                    self._handle,
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    w,
                    h,
                    arr.strides[0],
                    1 if rgb else 0,
                    ud,
                    ur,
                )
            else:
                raise TypeError(f"Unsupported input type: {type(img)}")

            if not ptr:
                raise RuntimeError(_native_err(self._lib, "OCR inference failed on input image."))
            try:
                page = _unpack_c_result(ptr.contents)
                if page.status != 0:
                    raise RuntimeError(page.error or "OCR inference returned error status.")
                return page
            finally:
                self._lib.fastocr_free_result(ptr)

    def run_batch(
        self,
        imgs: Sequence,
        *,
        is_rgb: bool = False,
        on_error: str = "raise",
    ) -> Tuple[List[OcrPageResult], float]:
        with self._call_lock:
            self._ensure_open()
            if on_error not in ("raise", "skip"):
                raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
            n = len(imgs)
            if n == 0:
                return [], 0.0

            labels = [os.fspath(x) if isinstance(x, (str, os.PathLike)) else f"index {i}" for i, x in enumerate(imgs)]

            for x in imgs:
                _reject_url(x)
            if all(isinstance(x, (str, os.PathLike)) for x in imgs):
                c_paths = (ctypes.c_char_p * n)(*[os.fspath(p).encode("utf-8") for p in imgs])
                bptr = self._lib.fastocr_run_files_batch(self._handle, c_paths, n)
            else:
                kept: List[np.ndarray] = []
                ptrs = (ctypes.POINTER(ctypes.c_uint8) * n)()
                ws = (ctypes.c_int * n)()
                hs = (ctypes.c_int * n)()
                strides = (ctypes.c_int * n)()
                rgbs = (ctypes.c_int * n)()
                all_mem = True
                for i, x in enumerate(imgs):
                    try:
                        if isinstance(x, np.ndarray):
                            arr, rgb = _prepare_ndarray(x, is_rgb=is_rgb)
                        elif hasattr(x, "convert") and hasattr(x, "size"):
                            arr, rgb = _prepare_pil(x)
                        else:
                            all_mem = False
                            break
                    except (TypeError, ValueError):
                        if on_error == "raise":
                            raise
                        # on_error="skip": the per-item path below reports this item and runs the rest.
                        all_mem = False
                        break
                    kept.append(arr)
                    ptrs[i] = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    hs[i], ws[i] = arr.shape[:2]
                    strides[i] = arr.strides[0]
                    rgbs[i] = 1 if rgb else 0

                if not all_mem:
                    t0 = time.perf_counter()
                    out: List[OcrPageResult] = []
                    for i, item in enumerate(imgs):
                        try:
                            out.append(self.run_one(item, is_rgb=is_rgb))
                        except Exception as exc:
                            if on_error == "raise":
                                raise RuntimeError(f"Batch OCR failed at item {i} ({labels[i]}): {exc}") from exc
                            out.append(OcrPageResult([], [], [], 0.0, 0.0, 0.0, status=-1, error=str(exc)))
                    return out, (time.perf_counter() - t0) * 1000.0

                bptr = self._lib.fastocr_run_bgrs_batch(self._handle, ptrs, ws, hs, strides, rgbs, n)

            if not bptr:
                raise RuntimeError(_native_err(self._lib, "Batch OCR inference failed."))
            try:
                br = bptr.contents
                pages = [_unpack_c_result(br.items[i]) for i in range(br.count)]
                if on_error == "raise":
                    for i, p in enumerate(pages):
                        if p.status != 0:
                            raise RuntimeError(
                                f"Batch OCR failed at item {i} ({labels[i]}): {p.error or 'unknown error'}"
                            )
                return pages, float(br.total_ms)
            finally:
                self._lib.fastocr_free_batch_result(bptr)

    def iter_batch(
        self,
        imgs: Iterable,
        *,
        chunk_size: int = 16,
        is_rgb: bool = False,
        on_error: str = "raise",
    ) -> Iterator[OcrPageResult]:
        """Yield OcrPageResult one-by-one while internally streaming chunks of `chunk_size`."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        buf: List = []
        for item in imgs:
            buf.append(item)
            if len(buf) >= chunk_size:
                pages, _ = self.run_batch(buf, is_rgb=is_rgb, on_error=on_error)
                yield from pages
                buf.clear()
        if buf:
            pages, _ = self.run_batch(buf, is_rgb=is_rgb, on_error=on_error)
            yield from pages
            buf.clear()
