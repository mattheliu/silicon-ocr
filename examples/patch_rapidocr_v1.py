"""Example: patch `rapidocr_onnxruntime` (RapidOCR v1 API) to use silicon-ocr.

Scope & Caveats:
  - Only patches `rapidocr_onnxruntime` (which exposes only `RapidOCR` with v1 tuple unpacking).
  - Intentionally does NOT replace `rapidocr` (which exposes submodules like `rapidocr.utils.*`
    needed by downstream tools such as Docling) or `paddleocr` (which exposes `PPStructureV3`, etc.).

Usage:
  python examples/patch_rapidocr_v1.py <image_path>
"""
import sys
import types

from silicon_ocr import RapidOCR


def patch_rapidocr_v1(mode: str = "cascade", rec_engine: str = "gpu") -> None:
    """Install a `rapidocr_onnxruntime` shim backed by `silicon-ocr`."""

    class _PatchedRapidOCR(RapidOCR):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("mode", mode)
            kwargs.setdefault("rec_engine", rec_engine)
            # v1 callers expect real tuples: (result, elapse), or (None, None) when nothing is found
            kwargs.setdefault("return_v1_tuple", True)
            super().__init__(*args, **kwargs)

    mod = types.ModuleType("rapidocr_onnxruntime")
    mod.RapidOCR = _PatchedRapidOCR
    sys.modules["rapidocr_onnxruntime"] = mod


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python examples/patch_rapidocr_v1.py <image_path>")
        sys.exit(2)
    patch_rapidocr_v1(mode="cascade")
    from rapidocr_onnxruntime import RapidOCR as DownstreamOCR

    ocr = DownstreamOCR()
    res, elapse = ocr(sys.argv[1])
    n = len(res) if res else 0
    print(f"rapidocr_onnxruntime v1 patch PASS: {n} lines, elapse={sum(elapse or [])*1000:.1f}ms")
    if res:
        print("Top 5:", [item[1] for item in res[:5]])
    ocr.close()
