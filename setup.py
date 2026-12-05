"""Setuptools hook ensuring the ctypes C-ABI wheel includes libfastocr_ane.dylib and is tagged macosx_14_0_arm64."""
from pathlib import Path
from setuptools import Distribution, setup
try:  # setuptools >= 70.1 ships bdist_wheel; `wheel.bdist_wheel` is deprecated in wheel >= 0.45
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover - older setuptools
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


class _MacOSArm64Wheel(_bdist_wheel):
    def get_tag(self):
        return "py3", "none", "macosx_14_0_arm64"

    def run(self):
        dylib = Path(__file__).resolve().parent / "src" / "silicon_ocr" / "libfastocr_ane.dylib"
        if not dylib.is_file():
            raise RuntimeError(
                f"Cannot build macOS arm64 wheel: native library missing at {dylib}.\n"
                "Build static dependencies and libfastocr_ane.dylib first:\n"
                "  ./third_party/build_deps.sh && ./native/build_dylib.sh"
            )
        super().run()


setup(distclass=BinaryDistribution, cmdclass={"bdist_wheel": _MacOSArm64Wheel})
