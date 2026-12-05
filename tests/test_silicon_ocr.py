"""Pytest suite for silicon-ocr (model-independent unit tests + synthetic-image integration tests)."""
from __future__ import annotations

import io
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import warnings
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont, ImageOps

from silicon_ocr import NativeEngine, PaddleOCR, PaddleV3Result, RapidOCR
from silicon_ocr._constants import EXPECTED_ABI_VERSION
from silicon_ocr._native import _get_lib, _prepare_ndarray, resolve_model_paths
from silicon_ocr.models import download_bundle, install_bundle_archive, safe_extract_tar_gz, sha256_file


# --------------------------------------------------------------------------- Helpers
def _find_font(size: int = 28) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_text_image(lines: List[str], width: int = 720, line_h: int = 56, margin: int = 28) -> Image.Image:
    height = margin * 2 + line_h * len(lines)
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _find_font(size=28)
    for idx, txt in enumerate(lines):
        draw.text((margin, margin + idx * line_h), txt, fill=(10, 10, 10), font=font)
    return img


def _has_models() -> bool:
    try:
        resolve_model_paths()
        return True
    except FileNotFoundError:
        if os.environ.get("SILICON_OCR_REQUIRE_MODELS") == "1":
            raise AssertionError("SILICON_OCR_REQUIRE_MODELS=1 but no models were found!")
        return False


REQUIRES_MODELS = pytest.mark.skipif(not _has_models(), reason="Model bundle not installed")


@pytest.fixture(scope="module")
def cascade_ocr():
    if not _has_models():
        pytest.skip("Model bundle not installed")
    eng = RapidOCR(mode="cascade")
    yield eng
    eng.close()


# --------------------------------------------------------------------------- Unit tests (always run in CI)
def test_native_abi_version():
    lib = _get_lib()
    assert lib.fastocr_abi_version() == EXPECTED_ABI_VERSION


def test_prepare_ndarray_alpha_and_gray():
    gray = np.full((32, 64), 200, dtype=np.uint8)
    out, is_rgb = _prepare_ndarray(gray)
    assert out.shape == (32, 64, 3) and not is_rgb and int(out[0, 0, 0]) == 200

    # Black text (alpha=255) on transparent background (alpha=0) -> composites onto white (255)
    rgba = np.zeros((32, 64, 4), dtype=np.uint8)
    rgba[10:20, 10:20, 3] = 255  # opaque black
    out4, _ = _prepare_ndarray(rgba, is_rgb=True)
    assert out4.shape == (32, 64, 3)
    assert int(out4[0, 0, 0]) == 255  # transparent -> white
    assert int(out4[15, 15, 0]) == 0  # opaque black -> black

    # LA grayscale + alpha
    la = np.zeros((16, 16, 2), dtype=np.uint8)
    la[4:8, 4:8, 1] = 255
    out2, _ = _prepare_ndarray(la)
    assert out2.shape == (16, 16, 3)
    assert int(out2[0, 0, 0]) == 255 and int(out2[5, 5, 0]) == 0


def test_downloader_rejects_bad_sha256_and_path_traversal(tmp_path: Path):
    # 1. Valid archive, wrong sha256 -> rejected
    good_tar = tmp_path / "good.tar.gz"
    sample = tmp_path / "hello.txt"
    sample.write_text("ok", encoding="utf-8")
    with tarfile.open(good_tar, "w:gz") as tf:
        tf.add(sample, arcname="hello.txt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        install_bundle_archive(good_tar, expected_sha256="0" * 64, dest_root=tmp_path / "cache")

    # 2. Path traversal archive (../escape.txt) -> rejected
    bad_tar = tmp_path / "traversal.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        data = b"pwn"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    bad_sha = sha256_file(bad_tar)
    with pytest.raises(ValueError, match="traversal|Unsafe"):
        install_bundle_archive(bad_tar, expected_sha256=bad_sha, dest_root=tmp_path / "cache2")

    # 3. Symlink archive -> rejected
    sym_tar = tmp_path / "symlink.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="evil_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValueError, match="link|Unsafe"):
        safe_extract_tar_gz(sym_tar, tmp_path / "cache3")

    # 4. Non-HTTPS URL -> rejected
    with pytest.raises(ValueError, match="https://"):
        download_bundle("http://example.com/bundle.tar.gz", dest_root=tmp_path, expected_sha256="a" * 64)


def test_resolve_model_paths_no_cwd_fallback_and_no_network(tmp_path: Path, monkeypatch):
    # Fake a model directory in cwd; resolve_model_paths must NOT pick it up!
    (tmp_path / "models_coreml" / "det_1280x896.mlpackage").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SILICON_OCR_MODELS", raising=False)
    monkeypatch.setattr("silicon_ocr._native.DEFAULT_CACHE_ROOT", tmp_path / "empty_cache")

    def _forbid_network(*args, **kwargs):
        raise AssertionError("Network must not be accessed when auto_download=False")

    # Block every way the package could reach the network (it downloads via _https_download).
    monkeypatch.setattr("silicon_ocr.models._https_download", _forbid_network)
    monkeypatch.setattr("urllib.request.urlopen", _forbid_network)
    monkeypatch.setattr("urllib.request.OpenerDirector.open", _forbid_network)
    with pytest.raises(FileNotFoundError):
        resolve_model_paths()


def test_explicit_model_dir_no_silent_fallback_and_non_uint8(tmp_path: Path, monkeypatch):
    # M4: Explicit missing model_dir / SILICON_OCR_MODELS must NOT silently fall back to cache
    missing = tmp_path / "definitely_missing_models"
    with pytest.raises(FileNotFoundError):
        resolve_model_paths(model_dir=str(missing))

    monkeypatch.setenv("SILICON_OCR_MODELS", str(missing))
    with pytest.raises(FileNotFoundError):
        resolve_model_paths()
    monkeypatch.delenv("SILICON_OCR_MODELS", raising=False)

    # Non-uint8 float32 image must raise TypeError rather than silently turning black
    with pytest.raises(TypeError, match="uint8"):
        _prepare_ndarray(np.ones((64, 64, 3), dtype=np.float32))


# --------------------------------------------------------------------------- Integration tests (require models)
@REQUIRES_MODELS
def test_synthetic_ocr_and_exif_and_alpha(cascade_ocr: RapidOCR, tmp_path: Path):
    gold_lines = [
        "Apple Silicon ANE 2026",
        "Fast OCR Pipeline Test",
        "Open Source Verification",
    ]
    im = _make_text_image(gold_lines)
    p_png = tmp_path / "synth.png"
    im.save(p_png)

    res = cascade_ocr(str(p_png))
    joined = " ".join(res.txts)
    for token in ("Apple", "Silicon", "2026", "Pipeline", "Verification"):
        assert token in joined, f"Missing {token!r} in {res.txts}"

    # All 8 EXIF orientations (file + bytes) match upright PIL.ImageOps.exif_transpose
    transforms = {
        2: lambda x: x.transpose(Image.FLIP_LEFT_RIGHT),
        3: lambda x: x.rotate(180),
        4: lambda x: x.transpose(Image.FLIP_TOP_BOTTOM),
        5: lambda x: x.transpose(Image.TRANSPOSE),
        6: lambda x: x.rotate(90, expand=True),
        7: lambda x: x.transpose(Image.TRANSVERSE),
        8: lambda x: x.rotate(270, expand=True),
    }
    for orient, fn in transforms.items():
        ep = tmp_path / f"exif_{orient}.jpg"
        ex = Image.Exif()
        ex[0x0112] = orient
        fn(im).save(ep, quality=95, exif=ex)
        r_file = cascade_ocr(str(ep))
        r_bytes = cascade_ocr(ep.read_bytes())
        r_pil = cascade_ocr(Image.open(ep))
        assert r_file.txts == r_bytes.txts == r_pil.txts
        assert "Apple" in " ".join(r_file.txts) and "Verification" in " ".join(r_file.txts)

    # Transparent PNG & RGBA ndarray
    gray = np.asarray(im.convert("L"))
    rgba = np.zeros((*gray.shape, 4), dtype=np.uint8)
    rgba[..., 3] = 255 - gray
    tp = tmp_path / "transparent.png"
    Image.fromarray(rgba, "RGBA").save(tp)
    assert len(cascade_ocr(str(tp))) >= len(gold_lines)
    assert len(cascade_ocr(rgba, is_rgb=True)) >= len(gold_lines)


@REQUIRES_MODELS
def test_tiling_tall_and_wide(cascade_ocr: RapidOCR):
    base_im = _make_text_image([f"Line {i:02d} Sample Text 2026" for i in range(6)], width=800)
    bgr = np.asarray(base_im)[:, :, ::-1].copy()

    tall = np.vstack([bgr] * 10)  # 800 x ~3920
    rt = cascade_ocr(tall)
    # Exactly one box per line: a lower bound would hide lines merged or duplicated at tile cuts.
    assert len(rt) == 60, f"Expected 60 lines on tall image, got {len(rt)}"

    gap = np.full((bgr.shape[0], 100, 3), 255, dtype=np.uint8)
    wide = np.hstack(sum([[bgr, gap] for _ in range(6)], [])[:-1])  # ~5300 x 392
    rw = cascade_ocr(wide)
    assert len(rw) == 36, f"Expected 36 lines on wide image, got {len(rw)}"


@REQUIRES_MODELS
def test_params_and_compat_modes(cascade_ocr: RapidOCR):
    # Tight text-line crop (height=48) matching RapidOCR rec-only input expectations
    im = Image.new("RGB", (340, 48), (255, 255, 255))
    ImageDraw.Draw(im).text((8, 6), "Hello World 12345", fill=(10, 10, 10), font=_find_font(size=30))
    bgr = np.asarray(im)[:, :, ::-1].copy()

    # rec-only (use_det=False)
    r_rec = cascade_ocr(bgr, use_det=False)
    assert r_rec.boxes is None
    assert len(r_rec.txts) == 1 and "Hello" in r_rec.txts[0] and "12345" in r_rec.txts[0]

    # det-only (use_rec=False)
    det_im = _make_text_image(["Hello World 12345"], width=480, line_h=48, margin=16)
    r_det = cascade_ocr(np.asarray(det_im)[:, :, ::-1].copy(), use_rec=False)
    assert r_det.boxes is not None and len(r_det.boxes) >= 1
    assert r_det.txts is None

    # Unsupported kwargs + use_cls=True emit UserWarning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tmp = RapidOCR(mode="cascade", use_cls=True, lang="en", params={"a": 1})
        tmp.close()
        msgs = [str(x.message) for x in w]
        assert any("cls" in m for m in msgs)
        assert any("lang" in m and "params" in m for m in msgs)

    # PaddleOCR 2.x & 3.x shapes
    pocr = PaddleOCR(mode="cascade")
    try:
        blank = np.full((128, 128, 3), 255, dtype=np.uint8)
        assert pocr.ocr(blank) == [None]
        v3 = pocr.predict(bgr)[0]
        assert isinstance(v3, PaddleV3Result)
        assert "rec_polys" in v3 and "rec_boxes" in v3 and "input_path" in v3 and "page_index" in v3
        assert v3["rec_boxes"].dtype == np.int16
        assert isinstance(v3.json, dict) and "res" in v3.json
    finally:
        pocr.close()


@REQUIRES_MODELS
def test_error_handling_and_oversized_guard(cascade_ocr: RapidOCR, tmp_path: Path):
    good = tmp_path / "ok.png"
    _make_text_image(["Test OK"]).save(good)
    missing = tmp_path / "does_not_exist.jpg"

    with pytest.raises(RuntimeError):
        cascade_ocr.batch([str(good), str(missing)], on_error="raise")

    pages, _ = cascade_ocr.batch([str(good), str(missing)], on_error="skip")
    assert len(pages) == 2 and len(pages[0]) >= 1 and len(pages[1]) == 0

    # Oversized image guard (40000 x 40000 -> exceeds the 32768 side / 100 MP limits) raises cleanly.
    # Pass the huge dimensions straight to the C ABI with a tiny buffer: the size check must run
    # before any pixel is read, and no 4.8 GB array is ever allocated.
    lib = _get_lib()
    dummy = np.zeros((4, 4, 3), dtype=np.uint8)
    ptr = lib.fastocr_run_bgr_opts(
        cascade_ocr._engine._handle,
        dummy.ctypes.data_as(__import__("ctypes").POINTER(__import__("ctypes").c_uint8)),
        40000,
        40000,
        40000 * 3,
        0,
        1,
        1,
    )
    assert not ptr
    assert "exceeds" in lib.fastocr_last_error().decode("utf-8")


@REQUIRES_MODELS
def test_readonly_model_dir_and_clean_stdout(tmp_path: Path):
    coreml_d, tiny_mnn, small_mnn, dict1, dict2 = resolve_model_paths()
    ro_root = tmp_path / "ro_models"
    ro_cm = ro_root / "models_coreml"
    ro_mnn = ro_root / "models_mnn"
    ro_cm.mkdir(parents=True)
    ro_mnn.mkdir(parents=True)
    # Copy minimal cascade models into read-only tree
    for p in Path(coreml_d).glob("det_*.mlpackage"):
        shutil.copytree(p, ro_cm / p.name)
    for p in Path(coreml_d).glob("rec_*.mlpackage"):
        shutil.copytree(p, ro_cm / p.name)
    for f in (tiny_mnn, small_mnn, dict1, dict2):
        shutil.copy2(f, ro_mnn / Path(f).name)

    # Make entire model tree read-only
    for root, dirs, files in os.walk(ro_root, topdown=False):
        for fn in files:
            os.chmod(os.path.join(root, fn), stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(root, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)

    try:
        cache_dir = tmp_path / "custom_cache"
        env = os.environ.copy()
        env["SILICON_OCR_CACHE_DIR"] = str(cache_dir)
        img_p = tmp_path / "cli_test.png"
        _make_text_image(["Clean Stdout Check 2026"]).save(img_p)
        proc = subprocess.run(
            [sys.executable, "-m", "silicon_ocr.cli", "ocr", "--model-dir", str(ro_root), str(img_p)],
            capture_output=True,
            text=True,
            env=env,
        )
        assert proc.returncode == 0, proc.stderr
        first_line = proc.stdout.splitlines()[0] if proc.stdout.splitlines() else ""
        assert "The device supports" not in proc.stdout
        assert "Clean" in first_line or "2026" in first_line
    finally:
        for root, dirs, files in os.walk(ro_root):
            os.chmod(root, 0o755)
            for fn in files:
                os.chmod(os.path.join(root, fn), 0o644)


@REQUIRES_MODELS
def test_deterministic_both_engine_and_iter_batch(tmp_path: Path):
    imgs = [_make_text_image([f"Page {i} Determinism Check {j}" for j in range(4)]) for i in range(4)]
    bgrs = [np.asarray(im)[:, :, ::-1].copy() for im in imgs]

    eng = RapidOCR(mode="cascade", rec_engine="both")
    try:
        p1, _ = eng.batch(bgrs)
        p2, _ = eng.batch(bgrs)
        assert [r.txts for r in p1] == [r.txts for r in p2]

        streamed = list(eng.iter_batch(bgrs, chunk_size=2))
        assert [r.txts for r in streamed] == [r.txts for r in p1]
    finally:
        eng.close()


@REQUIRES_MODELS
def test_http_server_security_guards(tmp_path: Path):
    import json
    import socket
    import time
    import urllib.error
    import urllib.request

    # Pick an unused ephemeral localhost port
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    img_p = tmp_path / "srv.png"
    _make_text_image(["HTTP Security Check"]).save(img_p)

    proc = subprocess.Popen(
        [
            sys.executable, "-m", "silicon_ocr.cli", "serve",
            "--host", "127.0.0.1", "--port", str(port), "--max-body-mb", "1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait for /health
        base = f"http://127.0.0.1:{port}"
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.25)

        # 1. image_path must be rejected (403) when --allow-path is not configured
        req = urllib.request.Request(
            f"{base}/ocr",
            data=json.dumps({"image_path": str(img_p)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=5)
        assert ei.value.code == 403

        # 2. Declared body size above --max-body-mb (1 MB) must return 413 before the body is read.
        # Send headers only, so the check does not race the client still uploading a large body.
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/ocr")
        conn.putheader("Content-Type", "application/octet-stream")
        conn.putheader("Content-Length", str(2_000_000))
        conn.endheaders()
        assert conn.getresponse().status == 413
        conn.close()

        # 3. DNS-rebinding Host header must return 403
        req3 = urllib.request.Request(
            f"{base}/health",
            headers={"Host": "evil.example.com"},
            method="GET",
        )
        with pytest.raises(urllib.error.HTTPError) as ei3:
            urllib.request.urlopen(req3, timeout=5)
        assert ei3.value.code == 403

        # 4a. Non-JSON Content-Types (curl's default form type, none, octet-stream) carry raw image bytes
        img_bytes = Path(img_p).read_bytes()
        for ctype in ("application/x-www-form-urlencoded", None, "application/octet-stream"):
            hdrs = {"Content-Type": ctype} if ctype else {}
            req4 = urllib.request.Request(f"{base}/ocr", data=img_bytes, headers=hdrs, method="POST")
            if ctype is None:
                req4.remove_header("Content-type")
            with urllib.request.urlopen(req4, timeout=30) as resp4:
                assert resp4.status == 200, f"raw image with Content-Type {ctype!r} should succeed"

        # 4b. A cross-site `text/plain` body containing JSON must never be parsed as JSON (no image_path)
        req4b = urllib.request.Request(
            f"{base}/ocr",
            data=json.dumps({"image_path": str(img_p)}).encode("utf-8"),
            headers={"Content-Type": "text/plain; application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei4b:
            urllib.request.urlopen(req4b, timeout=5)
        assert ei4b.value.code == 400

        # 5. Malformed JSON & corrupt raw image bytes must return 400 (not 500)
        for ctype, payload in [
            ("application/json", b"{not valid json"),
            ("application/json", json.dumps({"image_base64": "!!!not-base64!!!"}).encode("utf-8")),
            ("image/jpeg", b"\xff\xd8\x00\x01corrupt"),
        ]:
            req5 = urllib.request.Request(
                f"{base}/ocr",
                data=payload,
                headers={"Content-Type": ctype},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as ei5:
                urllib.request.urlopen(req5, timeout=5)
            assert ei5.value.code == 400, f"Expected 400 for {ctype}, got {ei5.value.code}"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@REQUIRES_MODELS
def test_ultra_wide_single_line_across_4_tiles(cascade_ocr: RapidOCR):
    # Single continuous ~4500px-wide line spanning 4 horizontal tiles (1280px each, 160px overlap)
    tokens = [f"WORD{i:02d}" for i in range(1, 31)]
    text = " ".join(tokens)
    font = _find_font(size=32)
    im = Image.new("RGB", (4600, 140), (255, 255, 255))
    ImageDraw.Draw(im).text((30, 50), text, fill=(10, 10, 10), font=font)
    bgr = np.asarray(im)[:, :, ::-1].copy()

    res = cascade_ocr(bgr)
    assert len(res) == 1, f"Expected 1 merged wide line, got {len(res)}: {res.txts}"
    joined = res.txts[0]
    # Verify tokens appear in strictly increasing left-to-right order with no overlap duplication
    positions = [joined.find(tok) for tok in tokens]
    found = [(tok, pos) for tok, pos in zip(tokens, positions) if pos >= 0]
    assert len(found) >= 27, f"Too few tokens recognized ({len(found)}/30): {joined!r}"
    assert [p for _, p in found] == sorted(p for _, p in found), f"Out-of-order tokens in: {joined!r}"
    for tok in tokens:
        assert joined.count(tok) <= 1, f"Duplicated overlap token {tok!r} in: {joined!r}"


@REQUIRES_MODELS
def test_single_vs_batch_consistency():
    im1 = _make_text_image([f"Consistency Check Line {i} 苹果芯片" for i in range(6)])
    im2 = _make_text_image([f"Second Page Line {i} 神经网络引擎" for i in range(6)])
    b1 = np.asarray(im1)[:, :, ::-1].copy()
    b2 = np.asarray(im2)[:, :, ::-1].copy()

    for rec_eng in ("ane", "gpu", "both"):
        ocr = RapidOCR(mode="cascade", rec_engine=rec_eng)
        try:
            s1 = ocr(b1).txts
            pages, _ = ocr.batch([b1, b2])
            assert pages[0].txts == s1, f"single != batch for rec_engine={rec_eng}: {s1} vs {pages[0].txts}"
        finally:
            ocr.close()


@REQUIRES_MODELS
def test_concurrent_close_no_crash():
    im = _make_text_image(["Concurrent Close Safety Test 2026"])
    bgr = np.asarray(im)[:, :, ::-1].copy()
    ocr = RapidOCR(mode="cascade")
    errors = []

    def worker():
        for _ in range(10):
            try:
                ocr(bgr)
            except RuntimeError as e:
                if "closed" not in str(e).lower():
                    errors.append(str(e))
                break
            except Exception as e:
                errors.append(f"{type(e).__name__}: {e}")
                break

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    ocr.close()
    for t in threads:
        t.join(timeout=15)
    assert not errors, f"Unexpected errors during concurrent close(): {errors}"


@REQUIRES_MODELS
def test_decode_half_preserves_full_box_coordinates(tmp_path: Path):
    # H1: 2688x1600 JPEG with text positioned near x=2000..2550
    im = Image.new("RGB", (2688, 1600), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    font = _find_font(size=52)
    draw.text((1950, 120), "RIGHT SIDE 2026", fill=(10, 10, 10), font=font)
    draw.text((120, 1400), "BOTTOM LEFT OK", fill=(10, 10, 10), font=font)
    jpg = tmp_path / "wide_2688.jpg"
    im.save(jpg, quality=95)

    full_ocr = RapidOCR(mode="cascade", decode_half=False)
    half_ocr = RapidOCR(mode="cascade", decode_half=True)
    try:
        rf = full_ocr(str(jpg))
        rh = half_ocr(str(jpg))
        rh_batch, _ = half_ocr.batch([str(jpg)])
        assert rf.boxes is not None and rh.boxes is not None and rh_batch[0].boxes is not None
        max_x_full = float(rf.boxes[:, :, 0].max())
        max_x_half = float(rh.boxes[:, :, 0].max())
        max_x_batch = float(rh_batch[0].boxes[:, :, 0].max())
        max_y_full = float(rf.boxes[:, :, 1].max())
        max_y_half = float(rh.boxes[:, :, 1].max())
        assert abs(max_x_half - max_x_full) < 40, f"decode_half x halved: full={max_x_full}, half={max_x_half}"
        assert abs(max_x_batch - max_x_full) < 40, f"batch decode_half x wrong: full={max_x_full}, batch={max_x_batch}"
        assert abs(max_y_half - max_y_full) < 40, f"decode_half y halved: full={max_y_full}, half={max_y_half}"
    finally:
        full_ocr.close()
        half_ocr.close()


@REQUIRES_MODELS
def test_blank_pages_return_zero_boxes_and_texts(cascade_ocr: RapidOCR):
    # H3: 4 sizes of blank white pages + blank black page must emit 0 boxes & 0 texts even at thresh=0.0
    pocr = PaddleOCR(mode="cascade", text_rec_score_thresh=0.0)
    try:
        for w, h, val in [(640, 480, 255), (1000, 1400, 255), (1654, 2339, 255), (2480, 3508, 255), (1000, 1400, 0)]:
            blank = np.full((h, w, 3), val, dtype=np.uint8)
            r_det = cascade_ocr(blank, use_rec=False)
            assert r_det.boxes is None, f"Phantom det box on {w}x{h} (val={val}): {r_det.boxes}"
            r_full = cascade_ocr(blank, text_score=0.0)
            assert not r_full.txts, f"Phantom text on {w}x{h} (val={val}): {r_full.txts}"
            v3 = pocr.predict(blank)[0]
            assert v3["rec_texts"] == [] and len(v3["dt_polys"]) == 0, f"PaddleV3 phantom on {w}x{h}: {v3}"
    finally:
        pocr.close()


@REQUIRES_MODELS
def test_white_text_on_transparent_png_file_and_pil(cascade_ocr: RapidOCR, tmp_path: Path):
    # M3: White text on transparent PNG must recognize identically via file path, bytes, and PIL
    im = _make_text_image(["White Text Alpha 2026", "Transparent Background Test"])
    gray = np.asarray(im.convert("L"))
    rgba = np.full((*gray.shape, 4), 255, dtype=np.uint8)
    rgba[..., 3] = 255 - gray  # opaque white text where dark strokes were; transparent elsewhere
    p = tmp_path / "white_alpha.png"
    Image.fromarray(rgba, "RGBA").save(p)

    r_file = cascade_ocr(str(p))
    r_bytes = cascade_ocr(p.read_bytes())
    r_pil = cascade_ocr(Image.open(p))
    for label, r in [("file", r_file), ("bytes", r_bytes), ("pil", r_pil)]:
        joined = " ".join(r.txts)
        assert "White" in joined and "2026" in joined, f"white-alpha failed on {label}: {r.txts}"


@REQUIRES_MODELS
def test_skewed_text_and_vertical_column_tiling():
    # M1: Tilted lines crossing 2D tile cut (det_limit_side_len=2000) must stay readable without mangling
    im = Image.new("RGB", (1800, 1100), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    font = _find_font(size=36)
    for i in range(4):
        draw.text((200, 260 + i * 110), f"SKEWED LINE {i + 1} ACROSS TILE BOUNDARY 2026", fill=(10, 10, 10), font=font)
    tilted = im.rotate(-8, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    bgr = np.asarray(tilted)[:, :, ::-1].copy()

    ocr_tile = RapidOCR(mode="cascade", det_limit_side_len=2000)
    try:
        res = ocr_tile(bgr)
        joined = " ".join(res.txts)
        for i in range(1, 5):
            assert f"LINE {i}" in joined or f"LINE{i}" in joined, f"Missing tilted line {i} in {res.txts}"
        assert "BOUNDARY" in joined, f"Tilted line mangled across cut: {res.txts}"
    finally:
        ocr_tile.close()

    # M2: Vertical text column spanning across horizontal tile cut in a tall 800x2600 image
    tall = Image.new("RGB", (800, 2600), (255, 255, 255))
    tdraw = ImageDraw.Draw(tall)
    vfont = _find_font(size=36)
    vchars = list("人工智能芯片神经网络推理引擎加速测试")
    # Span y = 920 .. 1640 directly across the y=1120..1280 tile cut
    for idx, ch in enumerate(vchars):
        tdraw.text((380, 920 + idx * 44), ch, fill=(10, 10, 10), font=vfont)
    tbgr = np.asarray(tall)[:, :, ::-1].copy()

    ocr_std = RapidOCR(mode="cascade")
    try:
        vres = ocr_std(tbgr)
        assert len(vres) == 1, f"Expected vertical column merged into 1 box, got {len(vres)}: {vres.txts}"
    finally:
        ocr_std.close()





# --------------------------------------------------------------------------- Tiling regression tests
# Tall/wide images (aspect > 2 and long side > 1280) and det_limit_side_len > 1280 are tiled with
# overlapping tiles; these tests pin down merge/de-dup behaviour at the cuts.


@REQUIRES_MODELS
def test_tall_receipt_single_char_column_not_merged(cascade_ocr: RapidOCR):
    # A column of single digits (taller than wide) must not be chain-merged across rows into a
    # fake vertical line when the tall image is tiled.
    font = _find_font(size=24)
    im = Image.new("RGB", (640, 2600), (255, 255, 255))
    d = ImageDraw.Draw(im)
    gt: List[str] = []
    y, k, pitch = 20, 0, 42
    while y < 2550:
        name, qty, price = f"ITEM{k:02d}", str(k % 9 + 1), f"{(k * 7) % 90 + 1}.{(k * 13) % 100:02d}"
        d.text((24, y), name, fill=(10, 10, 10), font=font)
        d.text((380, y), qty, fill=(10, 10, 10), font=font)
        d.text((500, y), price, fill=(10, 10, 10), font=font)
        gt += [name, qty, price]
        y += pitch
        k += 1
    res = cascade_ocr(np.asarray(im)[:, :, ::-1].copy())
    txts = list(res.txts or ())
    boxes = res.boxes if res.boxes is not None else []
    multi_row = [t for t, b in zip(txts, boxes) if np.ptp(np.asarray(b)[:, 1]) > 1.6 * pitch]
    assert not multi_row, f"Boxes spanning several rows (merged column): {multi_row[:5]}"
    exact = sum((Counter(txts) & Counter(gt)).values())
    assert exact >= 0.97 * len(gt), f"Only {exact}/{len(gt)} receipt items read exactly"


@REQUIRES_MODELS
def test_wide_words_straddling_tile_cuts_leave_no_slivers(cascade_ocr: RapidOCR):
    # Words placed a few pixels across each tile cut of a 6000x330 image: every word must be read
    # once, with no extra fragment boxes left at the cuts.
    import random

    font = _find_font(size=26)
    W, H = 6000, 330
    right_edges = [1280, 2400, 3520, 4640, 5760]  # tile ends (1280 px tiles, 160 px overlap)
    left_edges = [1120, 2240, 3360, 4480, 4720]   # tile starts
    rnd = random.Random(7)
    letters = "ABCDEFGHJKMNPRSTUVWXYZ"
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    gt: List[str] = []
    for r, off in enumerate((2, 6, 12, 20, 35, 45)):
        y = 20 + r * 50
        used: List[Tuple[float, float]] = []
        for c in right_edges:
            t = "".join(rnd.choice(letters) for _ in range(3)) + str(rnd.randint(10, 99))
            x = c - off
            d.text((x, y), t, fill=(10, 10, 10), font=font)
            gt.append(t)
            used.append((x, x + d.textlength(t, font=font)))
        for c in left_edges:
            t = "".join(rnd.choice(letters) for _ in range(3)) + str(rnd.randint(10, 99))
            tw = d.textlength(t, font=font)
            x = c + off - tw
            if any(not (x + tw + 50 < a or x > b + 50) for a, b in used):
                continue
            d.text((x, y), t, fill=(10, 10, 10), font=font)
            gt.append(t)
            used.append((x, x + tw))
    res = cascade_ocr(np.asarray(im)[:, :, ::-1].copy())
    txts = list(res.txts or ())
    assert len(txts) == len(gt), f"{len(txts)} outputs for {len(gt)} words (fragments or losses at cuts): {txts}"
    exact = sum((Counter(txts) & Counter(gt)).values())
    assert exact >= 0.9 * len(gt), f"Only {exact}/{len(gt)} words read exactly"


@REQUIRES_MODELS
def test_skewed_long_lines_crossing_2d_tile_cut():
    # det_limit_side_len=2048 on a 3000x2400 page gives 2x2 tiles; 2-degree skewed lines run across
    # the vertical cut. Each line must survive exactly once (not dropped, not duplicated).
    font = _find_font(size=40)
    im = Image.new("RGB", (3000, 2400), (255, 255, 255))
    d = ImageDraw.Draw(im)
    words = "ALPHA BRAVO CHARLIE DELTA ECHO FOXTROT GOLF HOTEL INDIA JULIET KILO LIMA MIKE NOVEMBER"
    n_lines = 10
    tags = ["BB", "CC", "DD", "FF", "GG", "HH", "JJ", "KK", "MM", "NN"]  # no 0/O, 1/I look-alikes
    for i in range(n_lines):
        d.text((150, 200 + i * 190), f"BEGIN{tags[i]} {words} FINISH{tags[i]}", fill=(10, 10, 10), font=font)
    bgr = np.asarray(im.rotate(2, resample=Image.BICUBIC, fillcolor=(255, 255, 255)))[:, :, ::-1].copy()
    ocr = RapidOCR(mode="cascade", det_limit_side_len=2048)
    try:
        joined = "\n".join(ocr(bgr).txts or ())
    finally:
        ocr.close()
    for tag in tags:
        for marker in (f"BEGIN{tag}", f"FINISH{tag}"):
            assert joined.count(marker) == 1, f"{marker} found {joined.count(marker)}x:\n{joined}"


def _line_crop_bgr(text: str = "Hello World 12345") -> np.ndarray:
    im = Image.new("RGB", (340, 48), (255, 255, 255))
    ImageDraw.Draw(im).text((8, 6), text, fill=(10, 10, 10), font=_find_font(size=30))
    return np.asarray(im)[:, :, ::-1].copy()


@REQUIRES_MODELS
def test_v1_tuple_shapes_positional_args_and_text_score(cascade_ocr: RapidOCR):
    page_bgr = np.asarray(_make_text_image(["Alpha Beta 2026", "Gamma Delta 42"], width=520))[:, :, ::-1].copy()
    line_bgr = _line_crop_bgr()

    # det + rec: ([[box, text, score], ...], [det_s, cls_s, rec_s]); indexing gives the same list
    out = cascade_ocr(page_bgr)
    result, elapse = out
    assert len(result) == len(out) == 2
    box, txt, score = result[0]
    assert np.asarray(box).shape == (4, 2) and isinstance(txt, str) and 0.0 <= score <= 1.0
    assert len(elapse) == 3 and out[0][0][1] == txt

    # Nothing found: (None, None), and the v3 attributes are None
    blank = cascade_ocr(np.full((128, 128, 3), 255, dtype=np.uint8))
    assert tuple(blank) == (None, None)
    assert blank.boxes is None and blank.txts is None and blank.scores is None

    # rec-only: ([[text, score]], [rec_s]); det-only: ([box, ...], [det_s])
    rec_res, rec_el = cascade_ocr(line_bgr, use_det=False)
    assert len(rec_res) == 1 and len(rec_res[0]) == 2 and "Hello" in rec_res[0][0] and len(rec_el) == 1
    det_res, det_el = cascade_ocr(page_bgr, use_rec=False)
    assert len(det_res) == 2 and np.asarray(det_res[0]).shape == (4, 2) and len(det_el) == 1

    # use_det / use_cls / use_rec are positional in RapidOCR
    pos = cascade_ocr(line_bgr, False)
    assert pos.boxes is None and pos.txts == cascade_ocr(line_bgr, use_det=False).txts

    # text_score filters only when detection runs
    assert tuple(cascade_ocr(page_bgr, text_score=1.01)) == (None, None)
    assert cascade_ocr(line_bgr, use_det=False, text_score=1.01).txts is not None

    # Per-call DB parameters are not applied, so they must warn instead of being dropped silently
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cascade_ocr(page_bgr, box_thresh=0.9, unclip_ratio=2.0)
    assert any("box_thresh" in str(x.message) and "unclip_ratio" in str(x.message) for x in w)

    # URLs are rejected rather than treated as file paths (and nothing is downloaded)
    for url in ("https://example.com/a.png", "http://example.com/a.png"):
        with pytest.raises(ValueError):
            cascade_ocr(url)

    v1 = RapidOCR(mode="cascade", return_v1_tuple=True)
    try:
        r = v1(page_bgr)
        assert isinstance(r, tuple) and len(r) == 2 and r[0][0][1] == txt
        assert v1(np.full((128, 128, 3), 255, dtype=np.uint8)) == (None, None)
    finally:
        v1.close()


@REQUIRES_MODELS
def test_batch_and_iter_batch_honour_constructor_use_det_use_rec():
    page_bgr = np.asarray(_make_text_image(["Alpha Beta 2026", "Gamma Delta 42"], width=520))[:, :, ::-1].copy()
    det_only = RapidOCR(mode="cascade", use_rec=False)
    try:
        pages, _ = det_only.batch([page_bgr, page_bgr])
        assert all(p.txts is None and p.boxes is not None and len(p.boxes) == 2 for p in pages)
        it = list(det_only.iter_batch(iter([page_bgr]), chunk_size=1))
        assert len(it) == 1 and it[0].txts is None and len(it[0].boxes) == 2
    finally:
        det_only.close()

    rec_only = RapidOCR(mode="cascade", use_det=False)
    try:
        pages, _ = rec_only.batch([_line_crop_bgr()])
        assert pages[0].boxes is None and pages[0].txts and "Hello" in pages[0].txts[0]
    finally:
        rec_only.close()


@REQUIRES_MODELS
def test_paddleocr_shapes_score_thresholds_and_save_to_json(tmp_path: Path):
    import json

    img_p = tmp_path / "page.png"
    _make_text_image(["Alpha Beta 2026", "Gamma Delta 42"], width=520).save(img_p)
    line_bgr = _line_crop_bgr()

    pocr = PaddleOCR(mode="cascade")
    try:
        # 2.x: [[[box, (text, score)], ...]]
        res2 = pocr.ocr(str(img_p))
        assert len(res2) == 1 and len(res2[0]) == 2
        box, (txt, score) = res2[0][0]
        assert np.asarray(box).shape == (4, 2) and isinstance(txt, str) and isinstance(score, float)
        assert pocr.ocr(line_bgr, det=False)[0][0][0].startswith("Hello")

        # 3.x: dt_polys are unfiltered, rec_* are filtered by text_rec_score_thresh
        v3 = pocr.predict(str(img_p), text_rec_score_thresh=1.01)[0]
        assert len(v3["dt_polys"]) == 2 and len(v3["rec_texts"]) == 0
        assert v3["page_index"] is None and v3["input_path"] == str(img_p)

        v3 = pocr.predict(str(img_p))[0]
        assert len(v3["rec_texts"]) == 2
        nested = v3.save_to_json(tmp_path / "new" / "nested" / "r.json")  # parents are created
        assert json.loads(Path(nested).read_text(encoding="utf-8"))["res"]["rec_texts"] == list(v3["rec_texts"])
        in_dir = v3.save_to_json(tmp_path / "outdir")
        assert Path(in_dir) == tmp_path / "outdir" / "page_res.json" and Path(in_dir).is_file()
        with pytest.raises(NotImplementedError):
            v3.save_to_img(tmp_path)
    finally:
        pocr.close()

    # 2.x drop_score applies when det runs; rec-only results stay unfiltered
    strict = PaddleOCR(mode="cascade", drop_score=1.01)
    try:
        assert strict.ocr(str(img_p)) == [None]
        assert strict.ocr(line_bgr, det=False)[0] is not None
    finally:
        strict.close()


@REQUIRES_MODELS
def test_http_allow_path_timeout_and_raw_body_without_content_type(tmp_path: Path):
    import http.client
    import json
    import socket
    import time
    import urllib.error
    import urllib.request

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    inside = allowed / "inside.png"
    _make_text_image(["Inside File 7"]).save(inside)
    outside = tmp_path / "outside.png"
    _make_text_image(["Outside File"]).save(outside)
    (allowed / "link.png").symlink_to(outside)  # escapes the allowed directory
    (allowed / "subdir").mkdir()
    os.mkfifo(allowed / "pipe.png")  # opening it would block forever
    big = allowed / "big.png"
    with open(big, "wb") as f:
        f.truncate(2_000_000)  # sparse file larger than --max-body-mb 1

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "silicon_ocr.cli", "serve", "--host", "127.0.0.1", "--port", str(port),
            "--max-body-mb", "1", "--timeout", "1", "--allow-path", str(allowed),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.25)

        def post_path(path: Path) -> Tuple[int, str]:
            req = urllib.request.Request(
                f"{base}/ocr",
                data=json.dumps({"image_path": str(path)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return resp.status, resp.read().decode("utf-8")
            except urllib.error.HTTPError as e:
                return e.code, e.read().decode("utf-8")

        code, body = post_path(inside)
        assert code == 200 and "Inside" in json.dumps(json.loads(body), ensure_ascii=False)
        assert post_path(allowed / "link.png")[0] == 403
        assert post_path(allowed / "subdir")[0] == 400
        assert post_path(allowed / "pipe.png")[0] == 400
        assert post_path(allowed / "missing.png")[0] == 400
        assert post_path(big)[0] == 413

        # Raw image bytes with no Content-Type header at all (urllib always adds one, so use http.client)
        raw = inside.read_bytes()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.putrequest("POST", "/ocr")
        conn.putheader("Content-Length", str(len(raw)))
        conn.endheaders()
        conn.send(raw)
        assert conn.getresponse().status == 200
        conn.close()

        # --timeout 1: a client that stops halfway through its headers is disconnected
        with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
            c.sendall(b"POST /ocr HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            t0 = time.monotonic()
            data = c.recv(4096)
            waited = time.monotonic() - t0
        assert waited < 5, f"half-open connection kept for {waited:.1f}s"
        assert data == b"" or b" 408 " in data.split(b"\r\n", 1)[0]

        # The server still answers after the timeout
        with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
            assert resp.status == 200
    finally:
        proc.terminate()
        proc.wait(timeout=5)


# --- Tile merge / de-duplication regressions (round 8) ---------------------------------------
# Wide images (W=3000) are tiled at x = [0,1280) [1120,2400) [1720,3000); tall images (H=3000) at
# the same y ranges. Each case compares the tiled result with an untiled crop of the same pixels.


def _texts(r) -> List[str]:
    return sorted(t.replace(" ", "") for t in (r.txts or ()))


@REQUIRES_MODELS
def test_tiling_keeps_the_longer_copy_of_a_line_in_the_overlap_band(cascade_ocr: RapidOCR):
    # A row of words inside the y overlap band: one tile joins some words into a longer box, the
    # other tile reports them one by one. De-duplication must not drop the longer box (it used
    # to, losing "参保人员类别" and "居民" at y=1112).
    words = ["参保人员类别", "居民", "医疗参保", "职工类别", "2020年"]
    font = _find_font(size=22)
    for y in (1100, 1112, 1136, 1160, 1196, 1232):
        im = Image.new("RGB", (900, 3000), (255, 255, 255))
        d = ImageDraw.Draw(im)
        x = 60
        for w in words:
            d.text((x, y), w, font=font, fill=(0, 0, 0))
            x += int(d.textlength(w, font=font)) + 45
        for k in range(8):
            d.text((60, 200 + k * 120), f"填充行 {k} 普通文本内容", font=font, fill=(0, 0, 0))
        r = cascade_ocr(np.asarray(im)[:, :, ::-1].copy())
        row = "".join(t for t, b in zip(r.txts, r.boxes) if abs(float(np.asarray(b)[:, 1].mean()) - (y + 13)) < 25)
        lost = [w for w in words if w not in row.replace(" ", "")]
        assert not lost, f"y={y}: lost {lost}; row text {row!r}"


@REQUIRES_MODELS
def test_tiling_stacked_digit_column_matches_untiled(cascade_ocr: RapidOCR):
    # Single digits are near-square boxes: their main axis flips between 0 and 90 degrees from one
    # tile to the other, which used to keep both copies ("7" twice) or join neighbours ("35").
    font = _find_font(size=34)
    digits = "3517294863"
    for off in range(0, 44, 3):
        im = Image.new("RGB", (500, 3000), (255, 255, 255))
        d = ImageDraw.Draw(im)
        y0 = 1280 - 5 * 44 + off
        for k, c in enumerate(digits):
            d.text((60, y0 + k * 44), c, font=font, fill=(0, 0, 0))
            d.text((300, y0 + k * 44), "商品" + c, font=font, fill=(0, 0, 0))
        tiled = _texts(cascade_ocr(np.asarray(im)[:, :, ::-1].copy()))
        ctrl = _texts(cascade_ocr(np.asarray(im.crop((0, 680, 500, 1880)))[:, :, ::-1].copy()))
        assert tiled == ctrl, f"offset {off}: tiled {tiled} vs untiled {ctrl}"


@REQUIRES_MODELS
def test_tiling_does_not_chain_merge_neighbouring_words_or_columns(cascade_ocr: RapidOCR):
    # Repeated words across the x overlap band (used to give "TotalTotal"). Pinned to Hiragino with
    # 72 px spacing: with some fonts or tighter spacing (<=60 px on macOS 15 CPU CoreML), the detector
    # itself joins these words or fires a weak false positive on the whitespace gap.
    hiragino = "/System/Library/Fonts/Hiragino Sans GB.ttc"
    font = ImageFont.truetype(hiragino, 26) if os.path.exists(hiragino) else _find_font(size=26)
    for off in range(0, 60, 12):
        im = Image.new("RGB", (3000, 200), (255, 255, 255))
        d = ImageDraw.Draw(im)
        x = 1060 + off
        for _ in range(4):
            d.text((x, 80), "Total", font=font, fill=(0, 0, 0))
            x += int(font.getlength("Total")) + 72
        res_tiled = cascade_ocr(np.asarray(im)[:, :, ::-1].copy())
        tiled = _texts(res_tiled)
        ctrl = _texts(cascade_ocr(np.asarray(im.crop((700, 0, 1800, 200)))[:, :, ::-1].copy()))
        assert tiled == ctrl == ["Total"] * 4, (
            f"offset {off}: tiled {tiled} boxes={None if res_tiled.boxes is None else res_tiled.boxes.tolist()} "
            f"scores={res_tiled.scores} vs untiled {ctrl}"
        )

    # Two text columns a few px apart, the left one crossing the x cuts at 1120 / 1280: lines of
    # the left column must not be glued to the right column (seen on side-by-side form pages).
    small = _find_font(size=20)
    left = [f"左栏第{i}行内容说明{i}" for i in range(6)]
    right = [f"右栏{i}项目" for i in range(6)]
    for x_left in (1000, 1060):
        im = Image.new("RGB", (3000, 400), (255, 255, 255))
        d = ImageDraw.Draw(im)
        for i, (a, b) in enumerate(zip(left, right)):
            d.text((x_left, 60 + i * 40), a, font=small, fill=(0, 0, 0))
            d.text((x_left + int(small.getlength(a)) + 8, 60 + i * 40), b, font=small, fill=(0, 0, 0))
        tiled = _texts(cascade_ocr(np.asarray(im)[:, :, ::-1].copy()))
        ctrl = _texts(cascade_ocr(np.asarray(im.crop((800, 0, 1800, 400)))[:, :, ::-1].copy()))
        assert tiled == ctrl, f"x_left {x_left}: tiled {tiled} vs untiled {ctrl}"


# --- Round 8: unit tests that need no models -------------------------------------------------


def test_host_header_parsing_and_https_only_redirects():
    from silicon_ocr.cli import LOOPBACK_HOSTS, _extract_host_name
    from silicon_ocr.models import _HttpsOnlyRedirectHandler
    import urllib.error
    import urllib.request

    assert _extract_host_name("[::1]:8123") == "::1"
    assert _extract_host_name("LOCALHOST:8123") == "localhost"
    for evil in ("evil.example.com:8123", "localhost.evil.com", "evil.localhost", "127.0.0.1.nip.io:80"):
        assert _extract_host_name(evil) not in LOOPBACK_HOSTS, evil

    h = _HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://example.com/a.tar.gz")
    with pytest.raises(urllib.error.HTTPError):
        h.redirect_request(req, None, 302, "Found", {}, "http://example.com/a.tar.gz")
    assert h.redirect_request(req, None, 302, "Found", {}, "https://mirror.example.com/a.tar.gz") is not None


def test_installer_rejects_hardlinks_normalises_modes_and_uses_registry(tmp_path: Path, monkeypatch):
    import silicon_ocr.models as models

    hard = tmp_path / "hard.tar.gz"
    with tarfile.open(hard, "w:gz") as tf:
        ti = tarfile.TarInfo("evil_hardlink")
        ti.type = tarfile.LNKTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ValueError, match="link|Unsafe"):
        safe_extract_tar_gz(hard, tmp_path / "x")

    # A hash-matching archive with setuid / world-writable modes installs as 0755 dirs, 0644 files.
    arc = tmp_path / "modes.tar.gz"
    with tarfile.open(arc, "w:gz") as tf:
        d = tarfile.TarInfo("models_coreml")
        d.type, d.mode = tarfile.DIRTYPE, 0o777
        tf.addfile(d)
        f = tarfile.TarInfo("models_coreml/det.bin")
        f.size, f.mode = 3, 0o4777
        tf.addfile(f, io.BytesIO(b"abc"))
    sha = sha256_file(arc)
    # No expected_sha256: the checksum registered for the version is used.
    monkeypatch.setitem(models.BUNDLE_REGISTRY, "vT", {"sha256": sha, "mirrors": {}})
    out = install_bundle_archive(arc, dest_root=tmp_path / "cache", version="vT")
    assert stat.S_IMODE(os.stat(out / "models_coreml").st_mode) == 0o755
    assert stat.S_IMODE(os.stat(out / "models_coreml" / "det.bin").st_mode) == 0o644
    monkeypatch.setitem(models.BUNDLE_REGISTRY, "vT", {"sha256": "0" * 64, "mirrors": {}})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        install_bundle_archive(arc, dest_root=tmp_path / "cache", version="vT")


def test_concurrent_installs_swap_atomically(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    archives = []
    for tag in ("A", "B"):
        arc = tmp_path / f"{tag}.tar.gz"
        with tarfile.open(arc, "w:gz") as tf:
            for i in range(3):
                data = (tag * 4096).encode()
                ti = tarfile.TarInfo(f"models_coreml/f{i}.bin")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        archives.append((arc, sha256_file(arc)))
    root = tmp_path / "cache"
    install_bundle_archive(archives[0][0], expected_sha256=archives[0][1], dest_root=root, version="vX")
    stop = threading.Event()
    missing = []

    def reader():
        while not stop.is_set():
            d = root / "vX" / "models_coreml"
            if not all((d / f"f{i}.bin").is_file() for i in range(3)):
                missing.append(1)

    t = threading.Thread(target=reader)
    t.start()
    try:
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda a: install_bundle_archive(a[0], expected_sha256=a[1], dest_root=root, version="vX"),
                        archives * 20))
    finally:
        stop.set()
        t.join()
    assert not missing, f"models were missing {len(missing)} times during installs"
    assert sorted(x.name for x in root.iterdir()) == [".install-vX.lock", "vX"]

    # A target path that is a file or a symlink is left alone, and nothing is left behind.
    for name, make in (("vF", lambda t: t.write_text("not a dir")), ("vL", lambda t: t.symlink_to(tmp_path))):
        target = root / name
        make(target)
        with pytest.raises(FileExistsError):
            install_bundle_archive(archives[0][0], expected_sha256=archives[0][1], dest_root=root, version=name)
        assert target.is_symlink() if name == "vL" else target.read_text() == "not a dir"
    assert not [x.name for x in root.iterdir() if x.name.startswith(".stage")]


def test_prepare_ndarray_views_strides_and_alpha_rule():
    from silicon_ocr._native import _composite_alpha

    img = np.random.default_rng(0).integers(0, 255, (5, 7, 3), dtype=np.uint8)
    for view in (img[..., ::-1], img[:, ::-1], img[::-1], img[:, ::2], img[:1][::-1]):
        arr, _ = _prepare_ndarray(view)
        assert arr.flags["C_CONTIGUOUS"] and arr.strides[0] == arr.shape[1] * 3
        assert np.array_equal(arr, np.ascontiguousarray(view))

    # Anti-aliased light edges -> light text -> black background; dark edges -> white background.
    a = np.zeros((4, 4), np.uint8)
    a[1:3, 1:3] = 255
    a[0, :] = 128  # partly transparent edge pixels
    white = np.full((4, 4, 3), 255, np.uint8)
    black = np.zeros((4, 4, 3), np.uint8)
    assert _composite_alpha(white, a)[3, 3].max() == 0     # fully transparent pixel -> black bg
    assert _composite_alpha(black, a)[3, 3].min() == 255   # fully transparent pixel -> white bg
    # A large opaque white card must not decide: the dark anti-aliased glyph edges do (white bg).
    card = np.full((10, 10, 3), 255, np.uint8)
    ca = np.zeros((10, 10), np.uint8)
    ca[:8, :] = 255          # opaque white card
    card[8, :] = 0
    ca[8, :] = 128           # dark, partly transparent text edges outside the card
    assert _composite_alpha(card, ca)[9, 0].min() == 255



# --- Round 8: behaviour that needs models -----------------------------------------------------


def _two_line_page() -> np.ndarray:
    return np.asarray(_make_text_image(["Alpha Beta 2026", "Gamma Delta 42"], width=520))[:, :, ::-1].copy()


@REQUIRES_MODELS
def test_v1_elapse_score_boundary_views_and_batch_flags(cascade_ocr: RapidOCR):
    page = _two_line_page()
    out = cascade_ocr(page)
    result, elapse = out
    # [det_s, cls_s, rec_s] in seconds, in that order
    assert elapse == [out._page.det_ms / 1000.0, 0.0, out._page.rec_ms / 1000.0]
    assert all(0.0 <= e < 60.0 for e in elapse)
    assert out.elapse == out._page.total_ms / 1000.0 and 0.0 < out.elapse < 60.0  # v3: seconds
    rec_res, _ = cascade_ocr(_line_crop_bgr(), use_det=False)
    assert isinstance(rec_res, list) and isinstance(rec_res[0], list)
    assert tuple(cascade_ocr(np.full((128, 128, 3), 255, np.uint8), use_rec=False)) == (None, None)

    # text_score keeps a line whose score equals the threshold (>=, as upstream)
    thr = out.scores[0]
    assert out.txts[0] in cascade_ocr(page, text_score=thr).txts

    # Non-contiguous views read the same pixels as a contiguous copy
    assert cascade_ocr(page[..., ::-1], is_rgb=True).txts == out.txts
    assert cascade_ocr(np.ascontiguousarray(page[:, ::-1])[:, ::-1]).txts == out.txts

    # URLs are rejected in batches too, whatever their case
    with pytest.raises(ValueError):
        cascade_ocr.batch([page, "HTTPS://example.com/a.png"])

    # on_error="skip" also covers inputs that fail preparation
    pages, _ = cascade_ocr.batch([page, page.astype(np.float32)], on_error="skip")
    assert pages[0].txts == out.txts and pages[1]._page.status != 0

    rec_only = RapidOCR(mode="cascade", use_det=False)
    det_only = RapidOCR(mode="cascade", use_rec=False)
    try:
        p, _ = rec_only.batch([page])
        assert len(p[0]) == 1, "rec-only must read the whole page as one line, not run detection"
        p, _ = det_only.batch([page])
        assert p[0].txts is None and p[0].elapse_list[2] == 0.0, "det-only must not run recognition"
    finally:
        rec_only.close()
        det_only.close()


@REQUIRES_MODELS
def test_paddleocr_positional_crops_unique_json_names_and_quiet_defaults(tmp_path: Path):
    import json

    page = _two_line_page()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pocr = PaddleOCR(mode="cascade", use_doc_orientation_classify=False, use_doc_unwarping=False,
                         use_textline_orientation=False, lang="ch")
    try:
        assert not [x for x in w if "ignores unsupported" in str(x.message)], [str(x.message) for x in w]
        assert pocr.ocr(np.full((128, 128, 3), 255, np.uint8), True, False) == [None]  # det-only, empty
        det = pocr.ocr(page, True, False)[0]
        assert len(det) == 2 and np.asarray(det[0]).shape == (4, 2)
        crops = pocr.ocr([_line_crop_bgr("Hello World 12345"), _line_crop_bgr("Second 678")], det=False)
        assert len(crops) == 1 and len(crops[0]) == 2 and crops[0][0][0].startswith("Hello")
        with pytest.raises(ValueError):
            pocr.ocr([page, page])  # a list needs det=False, as upstream

        r1, r2 = pocr.predict([page, page])
        f1, f2 = r1.save_to_json(tmp_path), r2.save_to_json(tmp_path, indent=2)
        assert f1 != f2 and Path(f1).is_file() and Path(f2).is_file()
        assert r1.save_to_json(tmp_path) == f1  # a result keeps its name
        assert json.loads(Path(f2).read_text(encoding="utf-8"))["res"]["rec_texts"] == list(r2["rec_texts"])
        r1.print(json_format=False)
        r1.print(indent=2, ensure_ascii=True)
    finally:
        pocr.close()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        PaddleOCR(mode="cascade", use_doc_unwarping=True).close()
    assert any("use_doc_unwarping" in str(x.message) for x in w)


@REQUIRES_MODELS
def test_rapidocr_img_content_keyword(cascade_ocr: RapidOCR):
    page = _two_line_page()
    assert cascade_ocr(img_content=page).txts == cascade_ocr(page).txts
    assert cascade_ocr(img=page).txts == cascade_ocr(page).txts
    with pytest.raises(TypeError):
        cascade_ocr()


@REQUIRES_MODELS
def test_jpeg_decompression_bombs_are_rejected_before_allocation(cascade_ocr: RapidOCR):
    import resource
    import struct

    bio = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(bio, "JPEG", quality=50)
    base = bytearray(bio.getvalue())
    sof = base.find(b"\xff\xc0")
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for (h, w), msg in (((6103, 32768), "exceeds"), ((9000, 9000), "Truncated JPEG")):
        b = bytearray(base)
        struct.pack_into(">HH", b, sof + 5, h, w)
        with pytest.raises(RuntimeError, match=msg):
            cascade_ocr(bytes(b))
    grew_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / 1e6
    assert grew_mb < 100, f"peak RSS grew {grew_mb:.0f} MB for a 691-byte file"


@REQUIRES_MODELS
def test_http_limits_deadline_connections_and_strict_headers(tmp_path: Path):
    import http.client
    import json
    import socket
    import time
    import urllib.request

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (tmp_path / "allowed2").mkdir()
    _make_text_image(["Inside Seven"]).save(allowed / "in.png")
    _make_text_image(["Sibling Secret"]).save(tmp_path / "allowed2" / "s.png")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "silicon_ocr.cli", "serve", "--host", "127.0.0.1", "--port", str(port),
         "--max-body-mb", "1", "--timeout", "2", "--max-connections", "3", "--allow-path", str(allowed)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def post(body: bytes, headers: dict) -> int:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            c.request("POST", "/ocr", body=body, headers=headers)
            return c.getresponse().status
        finally:
            c.close()

    def raw_status(data: bytes) -> bytes:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as k:
            k.sendall(data)
            return k.recv(64).split(b"\r\n", 1)[0]

    js = {"Content-Type": "application/json"}
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        assert post(json.dumps({"image_path": "in.png"}).encode(), js) == 200  # relative to --allow-path
        assert post(json.dumps({"image_path": str(tmp_path / "allowed2" / "s.png")}).encode(), js) == 403
        assert post(json.dumps({"image_path": "a\u0000b"}).encode(), js) == 400
        assert post(json.dumps(["not", "an", "object"]).encode(), js) == 400
        assert post(json.dumps("image_base64").encode(), js) == 400  # a JSON string is not an object
        assert post(b"[" * 100000 + b"]" * 100000, js) == 400
        assert post(os.urandom(1_500_000), {"Content-Type": "application/octet-stream"}) == 413
        for hdr in (b"Content-Length: -1\r\n", b"Content-Length: 5_0\r\n", b"Transfer-Encoding: chunked\r\n"):
            assert b" 400 " in raw_status(b"POST /ocr HTTP/1.1\r\nHost: 127.0.0.1\r\n" + hdr + b"\r\n12345"), hdr
        for host in (f"evil.example.com:{port}", "evil.localhost", "attacker127.0.0.1", "localhost.evil.com"):
            assert b" 403 " in raw_status(f"GET /health HTTP/1.1\r\nHost: {host}\r\n\r\n".encode()), host

        # A client trickling its request is cut off after --timeout (2 s), not kept forever.
        with socket.create_connection(("127.0.0.1", port), timeout=10) as k:
            t0 = time.monotonic()
            closed = False
            for ch in b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: aaaaaaaaaaaaaaaa\r\n\r\n":
                try:
                    k.sendall(bytes([ch]))
                    time.sleep(0.3)
                except OSError:
                    closed = True
                    break
                if time.monotonic() - t0 > 8:
                    break
            assert closed or k.recv(64) in (b"",), "slow client was not disconnected"
            assert time.monotonic() - t0 < 6

        # Connections beyond --max-connections get 503; the server recovers afterwards.
        held = [socket.create_connection(("127.0.0.1", port), timeout=10) for _ in range(3)]
        time.sleep(0.3)
        assert b" 503 " in raw_status(b"GET /health HTTP/1.0\r\n\r\n")
        for h in held:
            h.close()
        time.sleep(2.5)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert r.status == 200
    finally:
        proc.terminate()
        _, err = proc.communicate(timeout=10)
    assert "Traceback" not in err, err[-2000:]


@REQUIRES_MODELS
def test_cli_errors_are_one_line_and_duplicates_are_reported(tmp_path: Path):
    img = tmp_path / "p.png"
    _make_text_image(["Hello CLI"]).save(img)
    r = subprocess.run([sys.executable, "-m", "silicon_ocr.cli", "ocr", str(img), str(img), str(tmp_path / "missing.png")],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 1
    assert "duplicate path" in r.stderr
    assert "Traceback" not in r.stderr and "error:" in r.stderr
    assert r.stdout == ""


def _make_symlink_model_dir(dst: Path, corrupt_names: tuple[str, ...]) -> Path:
    coreml_d, tiny_mnn, small_mnn, dict1, dict2 = resolve_model_paths()
    cm_dst = dst / "models_coreml"
    mnn_dst = dst / "models_mnn"
    cm_dst.mkdir(parents=True, exist_ok=True)
    mnn_dst.mkdir(parents=True, exist_ok=True)
    for item in Path(coreml_d).iterdir():
        target = cm_dst / item.name
        if item.name in corrupt_names:
            target.mkdir(parents=True, exist_ok=True)
            (target / "Data").write_bytes(b"not a valid coreml model")
        else:
            target.symlink_to(item)
    for f in (tiny_mnn, small_mnn, dict1, dict2):
        p = Path(f)
        if p.exists() and not (mnn_dst / p.name).exists():
            (mnn_dst / p.name).symlink_to(p)
    return dst


@REQUIRES_MODELS
def test_corrupt_srec_batch_cascade_no_race_and_graceful_fallback(tmp_path: Path):
    # Reproduces the batch cascade race where s2_gpu_th fails to load corrupt srec_*
    # while cpu_th concurrently processes >1280px overflow lines on small_nets.
    mdir = _make_symlink_model_dir(
        tmp_path / "models_corrupt_srec",
        ("srec_4x320.mlpackage", "srec_4x640.mlpackage", "srec_2x1280.mlpackage"),
    )
    normal_bgr = np.asarray(
        _make_text_image(["Cascade Fallback 101", "Second Line 202"], width=520)
    )[:, :, ::-1].copy()
    # Wide single line (>1280px at 48px rec height -> ratio > 26.7) to exercise overflow cpu_th concurrently
    im_wide = Image.new("RGB", (1800, 120), (255, 255, 255))
    draw = ImageDraw.Draw(im_wide)
    draw.text((20, 38), "OVERFLOW " * 14 + "END", fill=(10, 10, 10), font=_find_font(size=24))
    wide_bgr = np.asarray(im_wide)[:, :, ::-1].copy()

    # Run batch FIRST on a fresh engine so s2_gpu_th itself hits ensure_srec_s2_loaded failure
    # concurrently with cpu_th processing overflow lines (cascade_thr=1.01 forces all lines to stage-2).
    batch_imgs = [wide_bgr, normal_bgr, wide_bgr, normal_bgr, wide_bgr, normal_bgr]
    ocr_batch = RapidOCR(mode="cascade", model_dir=str(mdir), cascade_thr=1.01, cpu_workers=2)
    try:
        for _ in range(2):
            pages, _ = ocr_batch.batch(batch_imgs, on_error="raise")
            assert len(pages) == len(batch_imgs)
            for idx in (1, 3, 5):
                assert pages[idx].txts and any("Cascade" in t for t in pages[idx].txts), pages[idx].txts
            for idx in (0, 2, 4):
                assert pages[idx].txts and any("OVERFLOW" in t for t in pages[idx].txts), pages[idx].txts
    finally:
        ocr_batch.close()

    # Fresh engine for single-image fallback too
    ocr_single = RapidOCR(mode="cascade", model_dir=str(mdir), cascade_thr=1.01, cpu_workers=2)
    try:
        for _ in range(2):
            r_single = ocr_single(normal_bgr)
            assert r_single.txts and any("Cascade" in t for t in r_single.txts), r_single.txts
    finally:
        ocr_single.close()


@REQUIRES_MODELS
def test_corrupt_det_and_rec_buckets_gracefully_degrade(tmp_path: Path):
    page_bgr = np.asarray(
        _make_text_image(["Degrade Test 2026", "Bucket Fallback 88"], width=520)
    )[:, :, ::-1].copy()

    # 1. Corrupt smaller det buckets -> fresh engine must degrade in batch (run_det_from_pre) AND single-image
    mdir_det = _make_symlink_model_dir(
        tmp_path / "models_corrupt_det",
        ("det_640x640.mlpackage", "det_640x960.mlpackage", "det_960x640.mlpackage"),
    )
    ocr_det_b = RapidOCR(mode="cascade", model_dir=str(mdir_det))
    try:
        for _ in range(2):
            pages, _ = ocr_det_b.batch([page_bgr, page_bgr], on_error="raise")
            assert all(p.txts and any("Degrade" in t for t in p.txts) for p in pages)
    finally:
        ocr_det_b.close()

    ocr_det_s = RapidOCR(mode="cascade", model_dir=str(mdir_det))
    try:
        for _ in range(2):
            r = ocr_det_s(page_bgr)
            assert r.txts and any("Degrade" in t for t in r.txts), r.txts
    finally:
        ocr_det_s.close()

    # 2. Corrupt CoreML rec buckets -> fresh engine must degrade to MNN in batch AND single-image
    mdir_rec = _make_symlink_model_dir(
        tmp_path / "models_corrupt_rec",
        ("rec_16x320.mlpackage", "rec_4x320.mlpackage", "srec_16x320.mlpackage", "srec_4x320.mlpackage"),
    )
    for mode in ("cascade", "accurate"):
        ocr_rec_b = RapidOCR(mode=mode, model_dir=str(mdir_rec))
        try:
            for _ in range(2):
                pages, _ = ocr_rec_b.batch([page_bgr, page_bgr], on_error="raise")
                assert all(p.txts and any("Degrade" in t for t in p.txts) for p in pages), mode
        finally:
            ocr_rec_b.close()

        ocr_rec_s = RapidOCR(mode=mode, model_dir=str(mdir_rec))
        try:
            for _ in range(2):
                r = ocr_rec_s(page_bgr)
                assert r.txts and any("Degrade" in t for t in r.txts), (mode, r.txts)
        finally:
            ocr_rec_s.close()
