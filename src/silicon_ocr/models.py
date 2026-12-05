"""Model manifest, cache inspection, and verified bundle download/extraction."""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ._constants import (
    DEFAULT_BUNDLE_VERSION,
    DEFAULT_CACHE_ROOT,
    DEFAULT_MLMODELC_CACHE_ROOT,
    ENV_CACHE_DIR,
    PACKAGE_NAME,
)

DEFAULT_CACHE_DIR = DEFAULT_CACHE_ROOT

MODEL_MANIFEST: Dict[str, List[str]] = {
    "det_coreml": [
        "det_640x640.mlpackage",
        "det_640x960.mlpackage",
        "det_960x640.mlpackage",
        "det_1280x896.mlpackage",
        "det_896x1280.mlpackage",
        "det_1280x1280.mlpackage",
    ],
    "tiny_rec_coreml": [
        "rec_16x320.mlpackage",
        "rec_16x640.mlpackage",
        "rec_8x1280.mlpackage",
        "rec_4x320.mlpackage",
        "rec_4x640.mlpackage",
        "rec_2x1280.mlpackage",
    ],
    "small_rec_coreml": [
        "srec_16x320.mlpackage",
        "srec_16x640.mlpackage",
        "srec_8x1280.mlpackage",
        "srec_4x320.mlpackage",
        "srec_4x640.mlpackage",
        "srec_2x1280.mlpackage",
    ],
    "mnn_and_dicts": [
        "PP-OCRv6_tiny_rec_fp16.mnn",
        "PP-OCRv6_small_rec_fp16.mnn",
        "PP-OCRv6_tiny_rec.dict.txt",
        "PP-OCRv6_small_rec.dict.txt",
    ],
}

# Hardcoded bundle metadata (sha256 verified before extraction).
BUNDLE_REGISTRY: Dict[str, Dict[str, object]] = {
    "v0.1.0": {
        "sha256": "2a9fc22c9b122825862c722e4a01e8fc218794a5403d02617ab010c3a911c6e4",
        "mirrors": {
            "github": "https://github.com/mattheliu/silicon-ocr/releases/download/v0.1.0/silicon-ocr-models-v0.1.0.tar.gz",
            "huggingface": "",
            "modelscope": "",
        },
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_tar_members(tf: tarfile.TarFile, dest: Path) -> None:
    dest_resolved = dest.resolve()
    for m in tf.getmembers():
        if m.issym() or m.islnk() or m.isdev() or m.ischr() or m.isblk() or m.isfifo():
            raise ValueError(f"Unsafe tar entry type (link/device) rejected: {m.name!r}")
        if not (m.isfile() or m.isdir()):
            raise ValueError(f"Unsupported tar entry type rejected: {m.name!r}")
        raw_path = Path(m.name)
        if raw_path.is_absolute() or ".." in raw_path.parts:
            raise ValueError(f"Unsafe tar path traversal entry rejected: {m.name!r}")
        target = (dest_resolved / raw_path).resolve()
        try:
            target.relative_to(dest_resolved)
        except ValueError as exc:
            raise ValueError(f"Tar entry escapes destination directory: {m.name!r}") from exc


def _normalize_modes(root: Path) -> None:
    """Directories 0755, files 0644: a model bundle has no executables, setuid bits or shared-write files."""
    for d, dirnames, filenames in os.walk(root):
        os.chmod(d, 0o755)
        for fn in filenames:
            os.chmod(os.path.join(d, fn), 0o644)


def safe_extract_tar_gz(archive: Path, dest: Path) -> None:
    """Safely extract a .tar.gz archive into `dest`, blocking path traversal, links and odd modes."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        _validate_tar_members(tf, dest)
        # The "data" filter exists from Python 3.12 and in security releases of 3.9-3.11.
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest, filter="data")
        else:
            tf.extractall(dest)
    _normalize_modes(dest)


_RENAME_SWAP = 0x2  # <sys/stdio.h>: atomically exchange two paths (macOS renamex_np)


def _swap_dirs(a: Path, b: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    fn = libc.renamex_np
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    if fn(os.fsencode(a), os.fsencode(b), _RENAME_SWAP) != 0:
        e = ctypes.get_errno()
        raise OSError(e, f"renamex_np(RENAME_SWAP) failed: {os.strerror(e)}", str(b))


_MARKER = ".bundle-sha256"


def install_bundle_archive(
    archive: Path,
    *,
    expected_sha256: Optional[str] = None,
    dest_root: Path = DEFAULT_CACHE_DIR,
    version: str = DEFAULT_BUNDLE_VERSION,
) -> Path:
    """Verify SHA-256 of a local .tar.gz bundle and atomically install into `<dest_root>/<version>`.

    When `expected_sha256` is omitted, the checksum registered for `version` in BUNDLE_REGISTRY is used.
    """
    if not expected_sha256:
        reg = BUNDLE_REGISTRY.get(version)
        expected_sha256 = str(reg["sha256"]) if reg else ""
        if not expected_sha256:
            raise ValueError(
                f"No SHA-256 registered for bundle version {version!r}; pass expected_sha256 (CLI: --sha256)."
            )
    if len(expected_sha256) != 64:
        raise ValueError("expected_sha256 must be a valid 64-character hex SHA-256 digest.")
    actual = sha256_file(archive)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"Model bundle SHA-256 mismatch for {archive.name}: expected {expected_sha256.lower()}, got {actual.lower()}"
        )

    dest_root.mkdir(parents=True, exist_ok=True)
    target_dir = dest_root / version
    # Serialise installers of the same version (other processes too). The swap below is atomic, so
    # readers never see a missing or half-written model directory.
    lock_fd = os.open(dest_root / f".install-{version}.lock", os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o644)
    stage_dir: Optional[Path] = None
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        marker = target_dir / _MARKER
        if marker.is_file() and marker.read_text(encoding="ascii").strip() == actual.lower():
            return target_dir  # this exact bundle is already installed (e.g. by a concurrent installer)
        if target_dir.is_symlink() or (target_dir.exists() and not target_dir.is_dir()):
            # Swapping would move this file or link aside where it cannot be cleaned up; it is not
            # ours to replace or delete, so stop instead.
            raise FileExistsError(f"{target_dir} exists but is not a directory (or is a symlink); move it away and retry")
        stage_dir = Path(tempfile.mkdtemp(prefix=f".stage-{version}-", dir=str(dest_root)))
        safe_extract_tar_gz(archive, stage_dir)
        (stage_dir / _MARKER).write_text(actual.lower() + "\n", encoding="ascii")
        if target_dir.exists():
            _swap_dirs(stage_dir, target_dir)  # stage_dir now holds the previous install
        else:
            os.replace(stage_dir, target_dir)
            stage_dir = None
        return target_dir
    finally:
        if stage_dir is not None:
            shutil.rmtree(stage_dir, ignore_errors=True)
        os.close(lock_fd)


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to https:// URLs (never downgrade to http)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if urllib.parse.urlparse(newurl).scheme != "https":
            raise urllib.error.HTTPError(newurl, code, f"refusing non-https redirect to {newurl!r}", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _https_download(url: str, dest: Path, *, timeout: float = 60.0, chunk: int = 1 << 20) -> None:
    """Stream `url` to `dest` with a socket timeout, refusing redirects away from https."""
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    with opener.open(url, timeout=timeout) as resp, open(dest, "wb") as f:
        while True:
            block = resp.read(chunk)
            if not block:
                break
            f.write(block)


def download_bundle(
    url: Optional[str] = None,
    dest_root: Path = DEFAULT_CACHE_DIR,
    *,
    version: str = DEFAULT_BUNDLE_VERSION,
    mirror: str = "github",
    expected_sha256: Optional[str] = None,
) -> Path:
    """Download, verify SHA-256, and atomically extract a versioned model bundle (.tar.gz)."""
    reg = BUNDLE_REGISTRY.get(version)
    if url is None:
        if not reg:
            raise ValueError(f"Unknown bundle version: {version!r}")
        mirrors = reg["mirrors"]
        assert isinstance(mirrors, dict)
        url = str(mirrors.get(mirror) or "")
        if not url:
            raise RuntimeError(
                f"No release mirror URL configured yet for {PACKAGE_NAME} {version} ({mirror}). "
                f"Pass --url <https://...> --sha256 <hex> or install a local bundle archive."
            )
    if expected_sha256 is None:
        expected_sha256 = str(reg["sha256"]) if reg else ""
    if not expected_sha256:
        raise ValueError(
            "A 64-char SHA-256 checksum is required to download a model bundle. "
            "Pass expected_sha256=... (or --sha256 on CLI)."
        )

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Only https:// URLs are permitted for model downloads, got: {url!r}")

    dest_root.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".download-", suffix=".tar.gz", dir=str(dest_root))
    os.close(fd)
    tmp_archive = Path(tmp_name)
    try:
        _https_download(url, tmp_archive)
        return install_bundle_archive(
            tmp_archive,
            expected_sha256=expected_sha256,
            dest_root=dest_root,
            version=version,
        )
    finally:
        tmp_archive.unlink(missing_ok=True)


def _mlmodelc_cache_dir() -> Path:
    env = os.environ.get(ENV_CACHE_DIR)
    if env:
        return Path(env) / "mlmodelc"
    return DEFAULT_MLMODELC_CACHE_ROOT


def inspect_models(model_dir: Optional[str] = None) -> Tuple[str, Dict[str, List[Tuple[str, bool, bool]]]]:
    """Return (resolved_root, {group: [(filename, pkg_exists, mlmodelc_cached), ...]})."""
    from ._native import resolve_model_paths

    coreml_d, tiny_mnn, _, _, _ = resolve_model_paths(model_dir)
    cdir = Path(coreml_d)
    mdir = Path(tiny_mnn).parent
    cache_dir = _mlmodelc_cache_dir()
    cached_names = [p.name for p in cache_dir.glob("*.mlmodelc")] if cache_dir.is_dir() else []

    report: Dict[str, List[Tuple[str, bool, bool]]] = {}
    for group, names in MODEL_MANIFEST.items():
        items = []
        for nm in names:
            if nm.endswith(".mlpackage"):
                stem = nm[:-10]
                pkg = (cdir / nm).exists()
                cached = any(cn.startswith(stem + "_") for cn in cached_names) or (cdir / (stem + ".mlmodelc")).exists()
                items.append((nm, pkg, cached))
            else:
                items.append((nm, (mdir / nm).exists(), False))
        report[group] = items
    root = cdir.parent if cdir.name == "models_coreml" else cdir  # flat layout: models sit in one dir
    return str(root), report
