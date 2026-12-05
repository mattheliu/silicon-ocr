"""RapidOCR `InferSession`-compliant CoreML static-bucket engine implementation.

Matches the interface defined in `RapidAI/RapidOCR` (`python/rapidocr/inference_engine/base.py`):
  - `__init__(cfg: dict)` (also supports direct keyword arguments for standalone use)
  - `__call__(img: np.ndarray) -> np.ndarray`
  - `infer_argmax(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]` (RapidOCR `main` argmax fast path)
  - `have_key(key: str = "character") -> bool`
  - `get_character_list(key: str = "character") -> List[str]`

Version Note:
  - RapidOCR's GitHub `main` branch supports `infer_argmax(img) -> (idx, prob)` for recognition,
    which maps directly to our fused in-graph argmax/max_prob CoreML buckets.
  - PyPI `rapidocr==3.10.0` does not yet ship `infer_argmax` on its recognizer; targeting 3.10.0
    requires exporting recognition logits (or updating RapidOCR's recognizer alongside this session).

Requires: `coremltools>=8` on Apple Silicon macOS 14+.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


DET_BUCKETS: List[Tuple[int, int, str]] = [
    (640, 640, "det_640x640.mlpackage"),
    (640, 960, "det_640x960.mlpackage"),
    (960, 640, "det_960x640.mlpackage"),
    (1280, 896, "det_1280x896.mlpackage"),
    (896, 1280, "det_896x1280.mlpackage"),
    (1280, 1280, "det_1280x1280.mlpackage"),
]

REC_BUCKETS_TINY: List[Tuple[int, int, str]] = [
    (4, 320, "rec_4x320.mlpackage"),
    (16, 320, "rec_16x320.mlpackage"),
    (4, 640, "rec_4x640.mlpackage"),
    (16, 640, "rec_16x640.mlpackage"),
    (2, 1280, "rec_2x1280.mlpackage"),
    (8, 1280, "rec_8x1280.mlpackage"),
]

REC_BUCKETS_SMALL: List[Tuple[int, int, str]] = [
    (4, 320, "srec_4x320.mlpackage"),
    (16, 320, "srec_16x320.mlpackage"),
    (4, 640, "srec_4x640.mlpackage"),
    (16, 640, "srec_16x640.mlpackage"),
    (2, 1280, "srec_2x1280.mlpackage"),
    (8, 1280, "srec_8x1280.mlpackage"),
]


class CoreMLInferSession:
    """Single-model inference session compatible with RapidOCR's `InferSession(cfg)` contract."""

    def __init__(
        self,
        cfg_or_model_dir: Mapping[str, Any] | str | Path,
        *,
        task: str = "det",
        rec_variant: str = "small",
        dict_path: Optional[str | Path] = None,
        compute_units: str = "CPU_AND_NE",
    ):
        if isinstance(cfg_or_model_dir, Mapping):  # dict or OmegaConf DictConfig
            cfg = cfg_or_model_dir
            model_dir: str | Path = cfg.get("model_dir") or cfg.get("model_path") or ""
            # cfg.model_type (mobile/server) has no equivalent here: pass rec_variant (tiny/small).
            raw_task = cfg.get("task_type", cfg.get("task", task))
            # RapidOCR passes an Enum (TaskType.DET, value "det"); plain strings also work.
            task = str(getattr(raw_task, "value", raw_task)).lower()
            rec_variant = str(cfg.get("rec_variant", rec_variant)).lower()
            dict_path = cfg.get("rec_keys_path", cfg.get("dict_path", dict_path))
            compute_units = str(cfg.get("compute_units", compute_units))
        else:
            model_dir = cfg_or_model_dir

        if not str(model_dir):
            # An empty path would silently mean "the current directory".
            raise ValueError("model_dir is required: the directory that holds models_coreml/ (and models_mnn/)")
        if task not in ("det", "rec"):
            raise ValueError(f"task must be 'det' or 'rec', got {task!r}")
        if rec_variant not in ("tiny", "small"):
            raise ValueError(f"rec_variant must be 'tiny' or 'small', got {rec_variant!r}")

        import coremltools as ct

        cu_map = {
            "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
            "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
            "ALL": ct.ComputeUnit.ALL,
            "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
        }
        if compute_units not in cu_map:
            raise ValueError(f"compute_units must be one of {list(cu_map)}")
        cu = cu_map[compute_units]

        root = Path(model_dir)
        coreml_dir = root / "models_coreml" if (root / "models_coreml").is_dir() else root
        self.task = task
        self.rec_variant = rec_variant
        self._models: Dict[Tuple[int, int], object] = {}

        specs = DET_BUCKETS if task == "det" else (
            REC_BUCKETS_SMALL if rec_variant == "small" else REC_BUCKETS_TINY
        )
        for d0, d1, fname in specs:
            pkg = coreml_dir / fname
            if pkg.exists():
                self._models[(d0, d1)] = ct.models.MLModel(str(pkg), compute_units=cu)

        if not self._models:
            raise FileNotFoundError(f"No CoreML {task} .mlpackage files found in {coreml_dir}")

        self._chars: List[str] = []
        if dict_path is not None:
            dp = Path(dict_path)
        else:
            mnn_dir = root / "models_mnn" if (root / "models_mnn").is_dir() else root
            fname = "PP-OCRv6_small_rec.dict.txt" if rec_variant == "small" else "PP-OCRv6_tiny_rec.dict.txt"
            dp = mnn_dir / fname
        if dp.is_file():
            self._chars = dp.read_text(encoding="utf-8").splitlines()

    def have_key(self, key: str = "character") -> bool:
        return key == "character" and len(self._chars) > 0

    @classmethod
    def get_dict_key_url(cls, file_info: Any = None) -> str:
        # RapidOCR asks for a download URL when have_key() is False and otherwise falls back to
        # its default dictionary, which belongs to a different model. Fail clearly instead.
        raise FileNotFoundError(
            "PP-OCRv6 character dictionary not found: pass dict_path (cfg rec_keys_path) or a model_dir "
            "whose models_mnn/ holds PP-OCRv6_{tiny,small}_rec.dict.txt"
        )

    def get_character_list(self, key: str = "character") -> List[str]:
        if key != "character":
            return []
        return list(self._chars)

    def _pick_det_bucket(self, h: int, w: int) -> Tuple[int, int]:
        candidates = [(bh, bw) for (bh, bw) in self._models if bh >= h and bw >= w]
        if not candidates:
            raise ValueError(
                f"Input det tensor shape (1, 3, {h}, {w}) exceeds largest static bucket (1280x1280). "
                "Resize or tile input before calling CoreMLInferSession."
            )
        return min(candidates, key=lambda hw: hw[0] * hw[1])

    def _pick_rec_bucket(self, batch: int, w: int) -> Tuple[int, int]:
        w_buckets = sorted({bw for (_, bw) in self._models if bw >= w})
        if not w_buckets:
            raise ValueError(f"Input rec width {w} exceeds the largest static CoreML bucket ({self._max_rec_w()})")
        target_w = w_buckets[0]
        b_buckets = sorted(bb for (bb, bw) in self._models if bw == target_w)
        for bb in b_buckets:
            if bb >= batch:
                return (bb, target_w)
        return (b_buckets[-1], target_w)

    @staticmethod
    def _axis_tiles(total: int, tile_len: int = 1280, overlap: int = 128) -> List[Tuple[int, int]]:
        if total <= tile_len:
            return [(0, total)]
        step = max(1, tile_len - overlap)
        tiles: List[Tuple[int, int]] = []
        s = 0
        while True:
            if s + tile_len >= total:
                last_s = max(0, total - tile_len)
                if not tiles or tiles[-1][0] != last_s:
                    tiles.append((last_s, total - last_s))
                break
            tiles.append((s, tile_len))
            s += step
        return tiles

    def _run_det_tile(self, tile: np.ndarray) -> np.ndarray:
        _, _, h, w = tile.shape
        bh, bw = self._pick_det_bucket(h, w)
        x = np.zeros((1, 3, bh, bw), dtype=np.float16)
        x[:, :, :h, :w] = tile.astype(np.float16, copy=False)
        out = self._models[(bh, bw)].predict({"x": x})["fetch_name_0"]
        return np.asarray(out[:, :, :h, :w], dtype=np.float32)

    def _run_det(self, img: np.ndarray) -> np.ndarray:
        if img.ndim != 4 or img.shape[0] != 1 or img.shape[1] != 3:
            raise ValueError(f"det input must have shape (1, 3, H, W), got {img.shape}")
        _, _, h, w = img.shape
        if h <= 1280 and w <= 1280:
            return self._run_det_tile(img)
        # Supports RapidOCR's default det inputs > 1280px (e.g. up to 2000px) via overlapping static tiles
        out = np.zeros((1, 1, h, w), dtype=np.float32)
        for y0, th in self._axis_tiles(h, 1280, 128):
            for x0, tw in self._axis_tiles(w, 1280, 128):
                prob = self._run_det_tile(img[:, :, y0 : y0 + th, x0 : x0 + tw])
                out[:, :, y0 : y0 + th, x0 : x0 + tw] = np.maximum(
                    out[:, :, y0 : y0 + th, x0 : x0 + tw], prob
                )
        return out

    def _max_rec_w(self) -> int:
        return max(bw for (_, bw) in self._models)

    def _infer_argmax_windows(self, img: np.ndarray, overlap: int = 256) -> Tuple[np.ndarray, np.ndarray]:
        """Lines wider than the largest bucket (RapidOCR sizes rec input to 48 * w / h, which exceeds
        1280 for any line longer than ~27x its height): run overlapping bucket-wide windows and join
        them, per row, at a time step inside the overlap where both windows predict blank, so a
        character is never cut in half or dropped at the seam."""
        n, _, _, w = img.shape
        win = self._max_rec_w()
        stride = 8  # pixels per output time step of the PP-OCR recognisers (1280 px -> 160 steps)
        wp = -(-w // stride) * stride  # pad to a whole number of time steps (0 = RapidOCR's own pad value)
        if wp != w:
            img = np.concatenate([img, np.zeros((n, 3, 48, wp - w), dtype=img.dtype)], axis=3)
        step = win - overlap
        starts = list(range(0, wp - win, step)) + [wp - win]
        outs = [self.infer_argmax(np.ascontiguousarray(img[..., s0:s0 + win])) for s0 in starts]
        t_total = max(1, int(round(w / stride)))
        idx = np.zeros((n, wp // stride), dtype=np.int32)
        prob = np.zeros((n, wp // stride), dtype=np.float32)
        for r in range(n):
            t0 = 0  # first global time step still to fill
            for k, s0 in enumerate(starts):
                a = s0 // stride
                if k + 1 < len(starts):
                    b0, b1 = starts[k + 1] // stride, (s0 + win) // stride  # overlap in time steps
                    mid = (b0 + b1) // 2
                    span = max(1, (b1 - b0) // 4)
                    cands = [t for t in range(mid - span, mid + span + 1)
                             if outs[k][0][r, t - a] == 0 and outs[k + 1][0][r, t - b0] == 0]
                    cut = min(cands, key=lambda t: abs(t - mid)) if cands else mid
                else:
                    cut = wp // stride
                idx[r, t0:cut] = outs[k][0][r, t0 - a:cut - a]
                prob[r, t0:cut] = outs[k][1][r, t0 - a:cut - a]
                t0 = cut
        return idx[:, :t_total], prob[:, :t_total]

    def infer_argmax(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fast recognition path returning `(argmax_idx, max_prob)` directly from CoreML outputs."""
        if self.task != "rec":
            raise RuntimeError("infer_argmax() is only valid for task='rec'")
        if img.ndim != 4 or img.shape[1] != 3 or img.shape[2] != 48:
            raise ValueError(f"rec input must have shape (N, 3, 48, W), got {img.shape}")

        n, _, _, w = img.shape
        if n == 0:
            return np.zeros((0, 0), dtype=np.int32), np.zeros((0, 0), dtype=np.float32)
        if w > self._max_rec_w():
            return self._infer_argmax_windows(img)
        idx_chunks: List[np.ndarray] = []
        prob_chunks: List[np.ndarray] = []
        pos = 0
        while pos < n:
            rem = n - pos
            bb, bw = self._pick_rec_bucket(rem, w)
            take = min(rem, bb)
            x = np.zeros((bb, 3, 48, bw), dtype=np.float16)
            x[:take, :, :, :w] = img[pos : pos + take].astype(np.float16, copy=False)
            pred = self._models[(bb, bw)].predict({"x": x})
            idx = np.asarray(pred["argmax_idx"][:take], dtype=np.int32)
            prob = np.asarray(pred["max_prob"][:take], dtype=np.float32)
            # The bucket is wider than the input; keep only the time steps that cover the
            # real input width so the result has the length RapidOCR expects for width w.
            t_valid = max(1, int(round(idx.shape[1] * w / bw)))
            idx_chunks.append(idx[:, :t_valid])
            prob_chunks.append(prob[:, :t_valid])
            pos += take

        return np.concatenate(idx_chunks, axis=0), np.concatenate(prob_chunks, axis=0)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.task == "det":
            return self._run_det(img)
        # For callers expecting (N, T, C) logits instead of infer_argmax, raise a clear hint.
        raise NotImplementedError(
            "CoreML static rec buckets fuse softmax+argmax+max in-graph for 3500x lower memory bandwidth. "
            "Call `infer_argmax(img) -> (argmax_idx, max_prob)` (RapidOCR's argmax interface)."
        )


if __name__ == "__main__":
    import os
    from silicon_ocr._native import resolve_model_paths

    coreml_d, _, _, _, dict2 = resolve_model_paths(os.environ.get("SILICON_OCR_MODELS"))
    det_sess = CoreMLInferSession(Path(coreml_d).parent, task="det")
    det_out = det_sess(np.zeros((1, 3, 544, 896), dtype=np.float32))
    assert det_out.shape == (1, 1, 544, 896), det_out.shape
    det_big = det_sess(np.zeros((1, 3, 1600, 2000), dtype=np.float32))
    assert det_big.shape == (1, 1, 1600, 2000), det_big.shape

    rec_sess = CoreMLInferSession(Path(coreml_d).parent, task="rec", rec_variant="small", dict_path=dict2)
    assert rec_sess.have_key("character") and len(rec_sess.get_character_list()) > 10000
    idx, prob = rec_sess.infer_argmax(np.zeros((3, 3, 48, 280), dtype=np.float32))
    assert idx.shape == (3, 35) and prob.shape == idx.shape, idx.shape  # 280 px / stride 8
    e_idx, e_prob = rec_sess.infer_argmax(np.zeros((0, 3, 48, 280), dtype=np.float32))
    assert e_idx.shape[0] == 0 and e_prob.shape[0] == 0
    w_idx, w_prob = rec_sess.infer_argmax(np.zeros((2, 3, 48, 2001), dtype=np.float32))  # wider than 1280
    assert w_idx.shape == (2, 250) and w_prob.shape == w_idx.shape, w_idx.shape

    class _Task:  # stands in for RapidOCR's TaskType enum
        value = "rec"

    from collections import UserDict  # a Mapping that is not a dict, like OmegaConf DictConfig
    cfg_sess = CoreMLInferSession(UserDict({"model_dir": str(Path(coreml_d).parent), "task_type": _Task(),
                                            "rec_variant": "small", "rec_keys_path": str(dict2)}))
    assert cfg_sess.task == "rec" and cfg_sess.have_key()
    print(f"CoreMLInferSession self-test PASS: det={det_out.shape}, rec_idx={idx.shape}, dict={len(rec_sess.get_character_list())}")
