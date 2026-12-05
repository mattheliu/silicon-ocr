#!/bin/zsh
set -euo pipefail

cd "$(dirname "$0")/.."

MNN_DIR="${MNN_DIR:-third_party/mnn}"
JT_DIR="${JT_DIR:-third_party/jpeg-turbo}"
DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"

if [[ ! -f "$MNN_DIR/libMNN.a" || ! -f "$JT_DIR/libturbojpeg.a" ]]; then
  echo "Static dependencies not found in $MNN_DIR / $JT_DIR." >&2
  echo "Run ./third_party/build_deps.sh first." >&2
  exit 1
fi

# -fobjc-arc-exceptions: release ObjC objects when a C++ exception unwinds through ARC code.
# -Werror=unguarded-availability-new: any API newer than the deployment target must be
#   guarded with @available, so the dylib really runs on macOS ${DEPLOYMENT_TARGET}.
clang++ -O3 -std=c++17 -fobjc-arc -fobjc-arc-exceptions -fPIC -dynamiclib \
  -Wunguarded-availability-new -Werror=unguarded-availability-new \
  -arch arm64 -mcpu=apple-m1 -mmacosx-version-min="${DEPLOYMENT_TARGET}" \
  -fvisibility=hidden -fvisibility-inlines-hidden \
  -install_name @loader_path/libfastocr_ane.dylib \
  -Wl,-exported_symbols_list,native/exports.txt \
  -Wl,-dead_strip \
  -I native \
  -I "$MNN_DIR/include" \
  -I "$JT_DIR/include" \
  native/fastocr_ane.mm \
  -Wl,-force_load,"$MNN_DIR/libMNN.a" \
  "$JT_DIR/libturbojpeg.a" \
  -framework CoreML -framework Metal -framework CoreVideo \
  -framework CoreGraphics -framework ImageIO -framework CoreFoundation -framework Foundation \
  -o src/silicon_ocr/libfastocr_ane.dylib

ls -lh src/silicon_ocr/libfastocr_ane.dylib
otool -L src/silicon_ocr/libfastocr_ane.dylib
echo "Exported symbols:"
nm -gU src/silicon_ocr/libfastocr_ane.dylib
