"""Compatibility wrappers providing RapidOCR (v1 & v2/v3) and PaddleOCR (2.x & 3.x) call styles."""
from __future__ import annotations

import os
import secrets
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._constants import PACKAGE_NAME
from ._native import NativeEngine, OcrPageResult


# Feature switches of the upstream pipelines that this engine does not have. Turning them off
# (as the PaddleOCR 3.x quick start does) matches what this engine does anyway, so it is not
# worth a warning; turning them on is.
_OFF_IS_NATIVE = frozenset({
    "use_doc_orientation_classify", "use_doc_unwarping", "use_textline_orientation",
    "use_angle_cls", "use_cls", "use_det", "use_rec", "show_log",
})


def _warn_ignored(context: str, ignored: Dict[str, Any]) -> None:
    ignored = {k: v for k, v in ignored.items() if not (k in _OFF_IS_NATIVE and not v)}
    if "lang" in ignored and ignored["lang"] in ("ch", None):
        ignored.pop("lang")  # the upstream default; the bundled models are the Chinese (+English) ones
    if ignored:
        keys = ", ".join(sorted(ignored.keys()))
        warnings.warn(
            f"{PACKAGE_NAME}: {context} ignores unsupported parameter(s): {keys}",
            UserWarning,
            stacklevel=3,
        )


def _filter_page(page: OcrPageResult, *, score_thresh: float, use_det: bool, use_rec: bool) -> OcrPageResult:
    if not use_rec:
        return OcrPageResult(
            boxes=list(page.boxes),
            txts=[],
            scores=[],
            det_ms=page.det_ms,
            rec_ms=page.rec_ms,
            total_ms=page.total_ms,
            status=page.status,
            error=page.error,
        )
    # Upstream RapidOCR (v1/v3) and PaddleOCR 2.x only apply the score filter when detection ran;
    # rec-only results are returned unfiltered.
    if score_thresh > 0.0 and use_det:
        keep = [i for i, s in enumerate(page.scores) if s >= score_thresh]
        boxes = [page.boxes[i] for i in keep] if use_det else []
        txts = [page.txts[i] for i in keep]
        scores = [page.scores[i] for i in keep]
    else:
        boxes = list(page.boxes) if use_det else []
        txts = list(page.txts)
        scores = list(page.scores)
    return OcrPageResult(
        boxes=boxes,
        txts=txts,
        scores=scores,
        det_ms=page.det_ms,
        rec_ms=page.rec_ms,
        total_ms=page.total_ms,
        status=page.status,
        error=page.error,
    )


class RapidOCROutput:
    """RapidOCR v2/v3 attributes (.boxes/.txts/.scores/.elapse) plus RapidOCR v1 tuple behaviour.

    v3 semantics: `boxes`, `txts` and `scores` are `None` when there is nothing to report
    (`txts`/`scores` are also `None` in det-only mode, `boxes` is `None` in rec-only mode).

    v1 semantics (rapidocr_onnxruntime 1.4.x), via `result, elapse = ocr(img)`, `ocr(img)[0]`
    or `return_v1_tuple=True`:
      - det + rec: `([[box, text, score], ...], [det_s, cls_s, rec_s])`, or `(None, None)` if empty
      - rec-only:  `([[text, score], ...], [rec_s])`
      - det-only:  `([box, ...], [det_s])`, or `(None, None)` if no box was found

    `len(out)` is the number of recognized lines (detected boxes in det-only mode).
    """

    def __init__(self, page: OcrPageResult, *, has_boxes: bool = True, has_rec: bool = True):
        self._page = page
        self._has_boxes = has_boxes
        self._has_rec = has_rec
        self.boxes: Optional[np.ndarray] = (
            np.asarray(page.boxes, dtype=np.float32) if (has_boxes and page.boxes) else None
        )
        self.txts: Optional[Tuple[str, ...]] = tuple(page.txts) if (has_rec and page.txts) else None
        self.scores: Optional[Tuple[float, ...]] = tuple(page.scores) if (has_rec and page.txts) else None
        self.elapse_list: List[float] = [page.det_ms / 1000.0, 0.0, page.rec_ms / 1000.0]
        self.elapse: float = page.total_ms / 1000.0

    def _v1(self) -> Tuple[Optional[List[Any]], Optional[List[float]]]:
        page = self._page
        det_s, rec_s = page.det_ms / 1000.0, page.rec_ms / 1000.0
        if self._has_boxes and self._has_rec:
            if not page.txts:
                return None, None
            return [[box, txt, score] for box, txt, score in zip(page.boxes, page.txts, page.scores)], [
                det_s,
                0.0,
                rec_s,
            ]
        if self._has_rec:
            return [[txt, score] for txt, score in zip(page.txts, page.scores)], [rec_s]
        if self._has_boxes:
            if not page.boxes:
                return None, None
            return [box for box in page.boxes], [det_s]
        return None, None

    def to_v1_list(self) -> Optional[List[Any]]:
        return self._v1()[0]

    def __iter__(self):
        return iter(self._v1())

    def __getitem__(self, idx: int):
        return self._v1()[idx]

    def __len__(self) -> int:
        if self._has_rec:
            return len(self._page.txts)
        return len(self._page.boxes) if self._has_boxes else 0

    def __bool__(self) -> bool:
        return len(self) > 0

    def __repr__(self) -> str:
        return f"RapidOCROutput(n={len(self)}, elapse={self.elapse * 1000:.1f}ms)"


class RapidOCR:
    """Apple Silicon ANE-accelerated engine with RapidOCR v1/v3 compatible call style.

    Note: This package is an independent project and is not affiliated with RapidAI.
    One engine instance processes one call at a time (thread-safe via internal lock).
    """

    def __init__(
        self,
        model_dir: Optional[str] = None,
        mode: str = "cascade",
        rec_engine: Optional[str] = None,
        det_limit_side_len: int = 1280,
        det_thresh: float = 0.3,
        det_box_thresh: float = 0.6,
        det_unclip_ratio: float = 1.5,
        cascade_thr: float = 0.5,
        text_score: float = 0.5,
        use_det: bool = True,
        use_cls: bool = False,
        use_rec: bool = True,
        decoders: int = 4,
        cpu_workers: int = 0,
        decode_half: bool = False,
        auto_download: bool = False,
        return_v1_tuple: bool = False,
        **ignored_kwargs,
    ):
        self._return_v1_tuple = return_v1_tuple
        self._text_score = float(text_score)
        self._use_det = bool(use_det)
        self._use_rec = bool(use_rec)
        self._cls_warned = False

        if use_cls:
            self._warn_cls_once()
        _warn_ignored("RapidOCR.__init__", ignored_kwargs)

        if rec_engine is None:
            rec_engine = "both" if mode == "accurate" else "gpu"
        self._engine = NativeEngine(
            model_dir=model_dir,
            mode=mode,
            rec_engine=rec_engine,
            det_limit=det_limit_side_len,
            det_thresh=det_thresh,
            box_thresh=det_box_thresh,
            unclip_ratio=det_unclip_ratio,
            cascade_thr=cascade_thr,
            decoders=decoders,
            cpu_workers=cpu_workers,
            decode_half=decode_half,
            auto_download=auto_download,
        )

    def _warn_cls_once(self) -> None:
        if not self._cls_warned:
            self._cls_warned = True
            warnings.warn(
                f"{PACKAGE_NAME}: text-line orientation classifier (cls) is not included; use_cls=True is ignored.",
                UserWarning,
                stacklevel=3,
            )

    def __call__(
        self,
        img_content: Any = None,
        use_det: Optional[bool] = None,
        use_cls: Optional[bool] = None,
        use_rec: Optional[bool] = None,
        *,
        is_rgb: bool = False,
        text_score: Optional[float] = None,
        **ignored_kwargs,
    ) -> Union[RapidOCROutput, Tuple[Any, List[float]]]:
        if img_content is None and "img" in ignored_kwargs:  # accept img= as well as img_content=
            img_content = ignored_kwargs.pop("img")
        if img_content is None:
            raise TypeError("RapidOCR.__call__() missing the image (img_content)")
        img = img_content
        if use_cls:
            self._warn_cls_once()
        _warn_ignored("RapidOCR.__call__", ignored_kwargs)

        eff_det = self._use_det if use_det is None else bool(use_det)
        eff_rec = self._use_rec if use_rec is None else bool(use_rec)
        eff_score = self._text_score if text_score is None else float(text_score)

        raw = self._engine.run_one(img, is_rgb=is_rgb, use_det=eff_det, use_rec=eff_rec)
        page = _filter_page(raw, score_thresh=eff_score, use_det=eff_det, use_rec=eff_rec)
        out = RapidOCROutput(page, has_boxes=eff_det, has_rec=eff_rec)
        if self._return_v1_tuple:
            return out._v1()
        return out

    def _one_by_one(
        self, imgs: Iterable[Any], *, is_rgb: bool, eff_score: float, on_error: str
    ) -> Iterator[RapidOCROutput]:
        # The native batch pipeline always runs det + rec; honour the constructor's use_det/use_rec
        # by falling back to per-image calls when either is disabled.
        for i, img in enumerate(imgs):
            try:
                raw = self._engine.run_one(img, is_rgb=is_rgb, use_det=self._use_det, use_rec=self._use_rec)
            except Exception as exc:
                if on_error == "raise":
                    raise RuntimeError(f"Batch OCR failed at item {i}: {exc}") from exc
                raw = OcrPageResult([], [], [], 0.0, 0.0, 0.0, status=-1, error=str(exc))
            page = _filter_page(raw, score_thresh=eff_score, use_det=self._use_det, use_rec=self._use_rec)
            yield RapidOCROutput(page, has_boxes=self._use_det, has_rec=self._use_rec)

    def batch(
        self,
        imgs: Sequence[Any],
        *,
        is_rgb: bool = False,
        text_score: Optional[float] = None,
        on_error: str = "raise",
    ) -> Tuple[List[RapidOCROutput], float]:
        """High-throughput 3-engine cross-image streaming OCR for multi-page PDFs / folders."""
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
        eff_score = self._text_score if text_score is None else float(text_score)
        if not (self._use_det and self._use_rec):
            import time

            t0 = time.perf_counter()
            outs = list(self._one_by_one(imgs, is_rgb=is_rgb, eff_score=eff_score, on_error=on_error))
            return outs, time.perf_counter() - t0
        pages, total_ms = self._engine.run_batch(imgs, is_rgb=is_rgb, on_error=on_error)
        outs = [
            RapidOCROutput(_filter_page(p, score_thresh=eff_score, use_det=True, use_rec=True))
            for p in pages
        ]
        return outs, total_ms / 1000.0

    def iter_batch(
        self,
        imgs: Iterable[Any],
        *,
        chunk_size: int = 16,
        is_rgb: bool = False,
        text_score: Optional[float] = None,
        on_error: str = "raise",
    ) -> Iterator[RapidOCROutput]:
        """Bounded-memory streaming batch generator for large PDFs or image streams."""
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
        eff_score = self._text_score if text_score is None else float(text_score)
        if not (self._use_det and self._use_rec):
            yield from self._one_by_one(imgs, is_rgb=is_rgb, eff_score=eff_score, on_error=on_error)
            return
        for p in self._engine.iter_batch(imgs, chunk_size=chunk_size, is_rgb=is_rgb, on_error=on_error):
            yield RapidOCROutput(_filter_page(p, score_thresh=eff_score, use_det=True, use_rec=True))

    def close(self) -> None:
        self._engine.close()


class PaddleV3Result(dict):
    """Dict subclass compatible with PaddleOCR 3.x `predict()` result objects.

    Supports item access, `.json`, `.print()` and `.save_to_json()`. `.save_to_img()` is not
    provided (it would need a drawing/font stack); draw `rec_polys` yourself if needed.
    """

    @property
    def json(self) -> Dict[str, Any]:
        return {
            "res": {
                "input_path": self.get("input_path"),
                "page_index": self.get("page_index"),
                "dt_polys": [p.tolist() for p in self.get("dt_polys", [])],
                "rec_polys": [p.tolist() for p in self.get("rec_polys", [])],
                "rec_boxes": self["rec_boxes"].tolist() if isinstance(self.get("rec_boxes"), np.ndarray) else [],
                "rec_texts": list(self.get("rec_texts", [])),
                "rec_scores": [float(s) for s in self.get("rec_scores", [])],
                "elapse_ms": float(self.get("elapse_ms", 0.0)),
            }
        }

    def print(self, json_format: bool = True, indent: int = 4, ensure_ascii: bool = False) -> None:
        import json as _json

        if json_format:
            print(_json.dumps(self.json, ensure_ascii=ensure_ascii, indent=indent))
        else:
            print(self.json)

    def _default_stem(self) -> str:
        # PaddleX names results of in-memory inputs after a timestamp plus a random suffix, so
        # several of them can be saved to one directory without overwriting each other.
        stem = getattr(self, "_save_stem", None)
        if not stem:
            in_path = self.get("input_path")
            stem = Path(in_path).stem if in_path else f"{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(4)}"
            self._save_stem = stem
        return stem

    def save_to_json(
        self, save_path: Union[str, os.PathLike], indent: int = 4, ensure_ascii: bool = False, *args: Any, **kwargs: Any
    ) -> str:
        """Write `.json` to `save_path`. A directory gets `<input stem>_res.json` (as in PaddleOCR);
        results of in-memory inputs are named `<timestamp>_<random>_res.json`."""
        import json as _json

        target = Path(save_path)
        if target.is_dir() or not target.suffix:
            target.mkdir(parents=True, exist_ok=True)
            target = target / f"{self._default_stem()}_res.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_json.dumps(self.json, ensure_ascii=ensure_ascii, indent=indent), encoding="utf-8")
        return str(target)

    def save_to_img(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            f"{PACKAGE_NAME}: save_to_img() is not supported; draw result['rec_polys'] / ['rec_texts'] yourself."
        )


class PaddleOCR:
    """Apple Silicon ANE-accelerated engine with PaddleOCR 2.x (`.ocr()`) & 3.x (`.predict()`) style."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        mode: str = "cascade",
        rec_engine: Optional[str] = None,
        text_det_limit_side_len: int = 1280,
        text_det_thresh: float = 0.3,
        text_det_box_thresh: float = 0.6,
        text_det_unclip_ratio: float = 1.5,
        text_rec_score_thresh: float = 0.0,
        drop_score: float = 0.5,
        cascade_thr: float = 0.5,
        decode_half: bool = False,
        auto_download: bool = False,
        use_angle_cls: bool = False,
        use_textline_orientation: bool = False,
        **ignored_kwargs,
    ):
        self._drop_score = float(drop_score)
        self._text_rec_score_thresh = float(text_rec_score_thresh)
        self._cls_warned = False

        if use_angle_cls or use_textline_orientation:
            self._warn_cls_once()
        _warn_ignored("PaddleOCR.__init__", ignored_kwargs)

        if rec_engine is None:
            rec_engine = "both" if mode == "accurate" else "gpu"
        self._engine = NativeEngine(
            model_dir=model_dir,
            mode=mode,
            rec_engine=rec_engine,
            det_limit=text_det_limit_side_len,
            det_thresh=text_det_thresh,
            box_thresh=text_det_box_thresh,
            unclip_ratio=text_det_unclip_ratio,
            cascade_thr=cascade_thr,
            decode_half=decode_half,
            auto_download=auto_download,
        )

    def _warn_cls_once(self) -> None:
        if not self._cls_warned:
            self._cls_warned = True
            warnings.warn(
                f"{PACKAGE_NAME}: text-line orientation classifier (cls) is not included; cls option is ignored.",
                UserWarning,
                stacklevel=3,
            )

    @staticmethod
    def _to_v3_result(
        page: OcrPageResult,
        *,
        input_path: Optional[str] = None,
        page_index: Optional[int] = None,
        score_thresh: float = 0.0,
    ) -> PaddleV3Result:
        # PaddleOCR 3.x: `dt_polys` is not score-filtered; `rec_*` are. (The engine has already dropped
        # boxes whose recognized text is empty, so those are missing from both.)
        def _i16(b: Any) -> np.ndarray:
            return np.clip(np.rint(np.asarray(b, dtype=np.float64)), -32768, 32767).astype(np.int16)

        dt_polys = [_i16(b) for b in page.boxes]
        filtered = _filter_page(page, score_thresh=score_thresh, use_det=True, use_rec=True)
        polys = [_i16(b) for b in filtered.boxes]
        if polys:
            xyxy = [
                [
                    int(p[:, 0].min()),
                    int(p[:, 1].min()),
                    int(p[:, 0].max()),
                    int(p[:, 1].max()),
                ]
                for p in polys
            ]
            rec_boxes = np.asarray(xyxy, dtype=np.int16)
        else:
            rec_boxes = np.empty((0, 4), dtype=np.int16)
        return PaddleV3Result(
            input_path=input_path,
            page_index=page_index,
            dt_polys=dt_polys,
            rec_polys=[p.copy() for p in polys],
            rec_boxes=rec_boxes,
            rec_texts=list(filtered.txts),
            rec_scores=list(filtered.scores),
            elapse_ms=filtered.total_ms,
        )

    def predict(
        self,
        input: Any,
        *,
        is_rgb: bool = False,
        text_rec_score_thresh: Optional[float] = None,
        on_error: str = "raise",
        **ignored_kwargs,
    ) -> List[PaddleV3Result]:
        """PaddleOCR 3.x `.predict()` compatible interface (single image or list of images)."""
        _warn_ignored("PaddleOCR.predict", ignored_kwargs)
        thresh = self._text_rec_score_thresh if text_rec_score_thresh is None else float(text_rec_score_thresh)
        if isinstance(input, (list, tuple)):
            pages, _ = self._engine.run_batch(input, is_rgb=is_rgb, on_error=on_error)
            out: List[PaddleV3Result] = []
            for src, p in zip(input, pages):
                in_path = os.fspath(src) if isinstance(src, (str, os.PathLike)) else None
                # PaddleOCR sets page_index only for PDF pages; plain images get None.
                out.append(self._to_v3_result(p, input_path=in_path, page_index=None, score_thresh=thresh))
            return out
        in_path = os.fspath(input) if isinstance(input, (str, os.PathLike)) else None
        page = self._engine.run_one(input, is_rgb=is_rgb)
        return [self._to_v3_result(page, input_path=in_path, page_index=None, score_thresh=thresh)]

    def ocr(
        self,
        img: Any,
        det: bool = True,
        rec: bool = True,
        cls: bool = False,
        *,
        is_rgb: bool = False,
        **ignored_kwargs,
    ) -> List[Any]:
        """PaddleOCR 2.x `.ocr()` compatible interface (det/rec/cls may be positional, as upstream)."""
        if cls:
            self._warn_cls_once()
        _warn_ignored("PaddleOCR.ocr", ignored_kwargs)

        if isinstance(img, list):
            if det:
                raise ValueError("A list of images is only supported with det=False (a list of text-line crops), "
                                 "as in PaddleOCR 2.x; call ocr() per page instead.")
            # PaddleOCR 2.x: a list of crops with det=False gives one [(text, score), ...] list.
            res = []
            for crop in img:
                raw = self._engine.run_one(crop, is_rgb=is_rgb, use_det=False, use_rec=rec)
                res.extend((t, s) for t, s in zip(raw.txts, raw.scores))
            return [res or None]

        raw = self._engine.run_one(img, is_rgb=is_rgb, use_det=det, use_rec=rec)
        page = _filter_page(raw, score_thresh=self._drop_score, use_det=det, use_rec=rec)
        if det and rec:
            if not page.txts:
                return [None]
            return [[[b, (t, s)] for b, t, s in zip(page.boxes, page.txts, page.scores)]]
        if det and not rec:
            return [page.boxes if page.boxes else None]
        if not det and rec:
            return [[(t, s) for t, s in zip(page.txts, page.scores)] or None]
        return [None]

    def close(self) -> None:
        self._engine.close()
