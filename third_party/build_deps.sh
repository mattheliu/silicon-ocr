#!/bin/zsh
# Reproducible macOS arm64 (minos 14.0) static dependency builder for silicon-ocr.
# Builds:
#   - MNN 3.6.2 (CPU + ARM82 FP16 only, MNN_METAL=OFF, stdout noise patched)
#   - libjpeg-turbo 3.1.0 (static libturbojpeg.a with ARM64 NEON)
#
# Always builds inside /tmp (macOS TCC can stall cmake under ~/Desktop).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
MNN_TAG="${MNN_TAG:-3.6.2}"
JPEGTURBO_TAG="${JPEGTURBO_TAG:-3.1.0}"
# Tags can be moved; the build checks that each tag still resolves to the reviewed commit.
# Override both a *_TAG and its *_COMMIT together to build another version.
MNN_COMMIT="${MNN_COMMIT:-7e3c6fb5225d3ccf22807ee641332669df34650d}"            # MNN 3.6.2
JPEGTURBO_COMMIT="${JPEGTURBO_COMMIT:-20ade4dea9589515a69793e447a6c6220b464535}"  # libjpeg-turbo 3.1.0

verify_commit() {  # <repo dir> <expected commit> <name>
  local got
  got="$(git -C "$1" rev-parse HEAD)"
  if [[ "$got" != "$2" ]]; then
    echo "ERROR: $3 checkout is $got, expected $2 (tag moved?)" >&2
    exit 1
  fi
}
NCPU="$(sysctl -n hw.ncpu)"

# Always create an isolated temporary build directory via mktemp (never rm -rf a caller env path)
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/silicon-ocr-deps-build.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

# Final locations. Outputs are staged under $WORK_DIR and only swapped in after every build step and
# the minos check succeed, so a failed build never destroys a previously working set of libraries.
FINAL_MNN="$SCRIPT_DIR/mnn"
FINAL_JT="$SCRIPT_DIR/jpeg-turbo"
OUT_MNN="$WORK_DIR/out/mnn"
OUT_JT="$WORK_DIR/out/jpeg-turbo"
mkdir -p "$OUT_MNN/include" "$OUT_JT/include"

echo "=== [1/2] Building MNN ${MNN_TAG} (arm64, minos ${DEPLOYMENT_TARGET}) ==="
if [[ -n "${MNN_LOCAL_SRC:-}" && -d "${MNN_LOCAL_SRC}" ]]; then
  echo "Copying MNN source from MNN_LOCAL_SRC=${MNN_LOCAL_SRC}"
  cp -R "${MNN_LOCAL_SRC}" "$WORK_DIR/MNN"
  rm -rf "$WORK_DIR/MNN/build" "$WORK_DIR/MNN/build2"
else
  git clone --depth 1 --branch "${MNN_TAG}" https://github.com/alibaba/MNN.git "$WORK_DIR/MNN"
  verify_commit "$WORK_DIR/MNN" "$MNN_COMMIT" "MNN ${MNN_TAG}"
fi

# Keep MNN off stdout: silence the "The device supports: ..." banner and route MNN_PRINT and
# MNN_ERROR (both plain printf on macOS) to stderr, so CLI text/JSON on stdout stays clean.
python3 - "$WORK_DIR/MNN/source/backend/cpu/CPURuntime.cpp" "$WORK_DIR/MNN/include/MNN/MNNDefine.h" <<'PY'
import pathlib, sys

cpu_rt = pathlib.Path(sys.argv[1])
txt = cpu_rt.read_text(encoding="utf-8")
old = '    MNN_PRINT("The device supports: i8sdot:%d, fp16:%d, i8mm: %d, sve2: %d, sme2: %d, perfCores: %d\\n",'
if old in txt:
    txt = txt.replace(old, '    // Silenced by silicon-ocr build_deps.sh to avoid polluting stdout\n    if (false) MNN_PRINT("The device supports: i8sdot:%d, fp16:%d, i8mm: %d, sve2: %d, sme2: %d, perfCores: %d\\n",')
    cpu_rt.write_text(txt, encoding="utf-8")
    print("Patched CPURuntime.cpp stdout banner")
else:
    print("WARNING: CPURuntime.cpp banner line not found; check MNN version")

mnn_def = pathlib.Path(sys.argv[2])
dtxt = mnn_def.read_text(encoding="utf-8")
old_def = '#define MNN_PRINT(format, ...) printf(format, ##__VA_ARGS__)'
new_def = '#define MNN_PRINT(format, ...) fprintf(stderr, format, ##__VA_ARGS__)'
old_err = '#define MNN_ERROR(format, ...) printf(format, ##__VA_ARGS__)'
new_err = '#define MNN_ERROR(format, ...) fprintf(stderr, format, ##__VA_ARGS__)'
missing = [name for name, old in (("MNN_PRINT", old_def), ("MNN_ERROR", old_err)) if old not in dtxt]
if missing:
    sys.exit(f"ERROR: MNNDefine.h no longer has the expected printf definition(s) for {missing}; update this patch")
dtxt = dtxt.replace(old_def, new_def).replace(old_err, new_err)
mnn_def.write_text(dtxt, encoding="utf-8")
print("Patched MNNDefine.h MNN_PRINT/MNN_ERROR -> stderr")
PY

cmake -S "$WORK_DIR/MNN" \
      -B "$WORK_DIR/build-mnn" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_OSX_ARCHITECTURES=arm64 \
      -DCMAKE_OSX_DEPLOYMENT_TARGET="${DEPLOYMENT_TARGET}" \
      -DCMAKE_C_FLAGS="-fvisibility=hidden" \
      -DCMAKE_CXX_FLAGS="-fvisibility=hidden -fvisibility-inlines-hidden" \
      -DMNN_BUILD_SHARED_LIBS=OFF \
      -DMNN_SEP_BUILD=OFF \
      -DMNN_ARM82=ON \
      -DMNN_METAL=OFF \
      -DMNN_COREML=OFF \
      -DMNN_BUILD_TOOLS=OFF \
      -DMNN_BUILD_TEST=OFF \
      -DMNN_BUILD_BENCHMARK=OFF \
      -DMNN_BUILD_DEMO=OFF \
      -DMNN_BUILD_CONVERTER=OFF \
      -DMNN_SUPPORT_TRANSFORMER_FUSE=OFF

cmake --build "$WORK_DIR/build-mnn" -j"${NCPU}" --target MNN

cp "$WORK_DIR/build-mnn/libMNN.a" "$OUT_MNN/libMNN.a"
cp -R "$WORK_DIR/MNN/include/MNN" "$OUT_MNN/include/"
cp "$WORK_DIR/MNN/LICENSE.txt" "$OUT_MNN/LICENSE.txt"

echo "=== [2/2] Building libjpeg-turbo ${JPEGTURBO_TAG} (arm64, minos ${DEPLOYMENT_TARGET}) ==="
if [[ -n "${JPEGTURBO_LOCAL_SRC:-}" && -d "${JPEGTURBO_LOCAL_SRC}" ]]; then
  cp -R "${JPEGTURBO_LOCAL_SRC}" "$WORK_DIR/libjpeg-turbo"
else
  git clone --depth 1 --branch "${JPEGTURBO_TAG}" https://github.com/libjpeg-turbo/libjpeg-turbo.git "$WORK_DIR/libjpeg-turbo"
  verify_commit "$WORK_DIR/libjpeg-turbo" "$JPEGTURBO_COMMIT" "libjpeg-turbo ${JPEGTURBO_TAG}"
fi

cmake -S "$WORK_DIR/libjpeg-turbo" \
      -B "$WORK_DIR/build-jpegturbo" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_OSX_ARCHITECTURES=arm64 \
      -DCMAKE_OSX_DEPLOYMENT_TARGET="${DEPLOYMENT_TARGET}" \
      -DCMAKE_C_FLAGS="-fvisibility=hidden" \
      -DENABLE_SHARED=OFF \
      -DENABLE_STATIC=ON \
      -DWITH_TURBOJPEG=ON \
      -DWITH_TESTS=OFF

cmake --build "$WORK_DIR/build-jpegturbo" -j"${NCPU}" --target turbojpeg-static

cp "$WORK_DIR/build-jpegturbo/libturbojpeg.a" "$OUT_JT/libturbojpeg.a"
cp "$WORK_DIR/libjpeg-turbo/src/turbojpeg.h" "$OUT_JT/include/turbojpeg.h"
cp "$WORK_DIR/libjpeg-turbo/LICENSE.md" "$OUT_JT/LICENSE.md"

echo "=== Verifying minos <= ${DEPLOYMENT_TARGET} for all object files ==="
for a in "$OUT_MNN/libMNN.a" "$OUT_JT/libturbojpeg.a"; do
  # otool reads every archive member in place. (Extracting with `ar -x` would let members
  # that share a file name overwrite each other, so some objects would never be checked.)
  n_members="$(otool -l "$a" | grep -c '^.*(.*\.o):$')"
  minos_all="$(otool -l "$a" | awk '/minos/{print $2}')"
  n_minos="$(printf '%s\n' "$minos_all" | grep -c .)"
  minos_vals="$(printf '%s\n' "$minos_all" | sort -u)"
  echo "  $(basename "$a"): ${n_members} objects, minos = ${minos_vals//$'\n'/ }"
  if [[ -z "$minos_vals" || "$n_minos" -ne "$n_members" ]]; then
    echo "ERROR: could not read minos for every object in $(basename "$a") (${n_minos}/${n_members})" >&2
    exit 1
  fi
  python3 - "$DEPLOYMENT_TARGET" ${=minos_vals} <<'PY'
import sys

def ver(s):
    parts = [int(x) for x in s.split(".")]
    return tuple(parts + [0] * (3 - len(parts)))  # "14" == "14.0" == "14.0.0"

target = ver(sys.argv[1])
bad = [v for v in sys.argv[2:] if ver(v) > target]
if bad:
    sys.exit(f"ERROR: object files built for macOS {', '.join(sorted(set(bad)))} > deployment target {sys.argv[1]}")
PY
done

# All steps succeeded: swap the staged outputs into third_party/.
rm -rf "$FINAL_MNN" "$FINAL_JT"
mv "$OUT_MNN" "$FINAL_MNN"
mv "$OUT_JT" "$FINAL_JT"
ls -lh "$FINAL_MNN/libMNN.a" "$FINAL_JT/libturbojpeg.a"
