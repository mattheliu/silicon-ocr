"""Centralized package/module/cache naming constants (easy rename before public release)."""
from __future__ import annotations

from pathlib import Path

PACKAGE_NAME = "silicon-ocr"
MODULE_NAME = "silicon_ocr"
CLI_NAME = "silicon-ocr"
VERSION = "0.1.0"

ENV_MODELS_DIR = "SILICON_OCR_MODELS"
ENV_CACHE_DIR = "SILICON_OCR_CACHE_DIR"

DEFAULT_BUNDLE_VERSION = "v0.1.0"
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / PACKAGE_NAME
DEFAULT_MLMODELC_CACHE_ROOT = Path.home() / "Library" / "Caches" / PACKAGE_NAME / "mlmodelc"

EXPECTED_ABI_VERSION = 3
