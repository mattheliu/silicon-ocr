#!/bin/zsh
# Package CoreML static buckets, FP16 MNN fallback models, dicts, LICENSE, and NOTICE.md
# into a clean distributable .tar.gz bundle: owner 0:0, modes 0644/0755, no extended
# attributes or AppleDouble files, entries in sorted order with a fixed mtime.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC_ROOT="${1:-${SILICON_OCR_MODELS:-}}"
OUT_TAR="${2:-$ROOT_DIR/dist/silicon-ocr-models-v0.1.0.tar.gz}"

if [[ -z "$SRC_ROOT" || ! -d "$SRC_ROOT/models_coreml" || ! -d "$SRC_ROOT/models_mnn" ]]; then
  echo "Usage: $0 <models_root_dir> [output.tar.gz]" >&2
  echo "  <models_root_dir> must contain models_coreml/ and models_mnn/." >&2
  exit 2
fi

STAGE="$(mktemp -d /tmp/silicon-ocr-bundle.XXXXXX)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/models_coreml" "$STAGE/models_mnn" "$ROOT_DIR/dist"

# Copy 18 static .mlpackage models (never bundle .mlmodelc caches). -X: no extended attributes.
for p in "$SRC_ROOT"/models_coreml/(det|rec|srec)_*.mlpackage; do
  cp -RX "$p" "$STAGE/models_coreml/"
done

# Copy 2 FP16 MNN fallback models + 2 character dicts (made by scripts/export_mnn_and_dicts.py)
for f in PP-OCRv6_tiny_rec_fp16.mnn PP-OCRv6_small_rec_fp16.mnn \
         PP-OCRv6_tiny_rec.dict.txt PP-OCRv6_small_rec.dict.txt; do
  cp -X "$SRC_ROOT/models_mnn/$f" "$STAGE/models_mnn/$f"
done

# Include the Apache-2.0 LICENSE and a NOTICE describing sources and modifications
cp -X "$ROOT_DIR/LICENSE" "$STAGE/LICENSE"
cat > "$STAGE/NOTICE.md" <<'EOF'
# Model Bundle Notice

Copyright (c) PaddlePaddle Authors. All Rights Reserved.

The pre-trained OCR models and character dictionaries in this bundle are derived from the
PaddleOCR PP-OCRv6 models (https://github.com/PaddlePaddle/PaddleOCR), released under the
Apache License, Version 2.0 (see `LICENSE` in this archive).

## Sources

The official ONNX releases on Hugging Face, at these revisions (sha256 of `inference.onnx`):

| Model | Hugging Face repository @ revision | inference.onnx sha256 |
|---|---|---|
| Text detection | `PaddlePaddle/PP-OCRv6_small_det_onnx` @ `28fe5895c24fd108c19eb3e8479f4ab385fbfc62` | `d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e` |
| Fast recognition | `PaddlePaddle/PP-OCRv6_tiny_rec_onnx` @ `2612ab37152ae0a677521bae4e1e3d4fb4cf7c30` | `9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6` |
| Accurate recognition | `PaddlePaddle/PP-OCRv6_small_rec_onnx` @ `b8f84f0b80c529de40b4fbb3544b84fa7233a513` | `5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634` |

## Modifications

1. `models_coreml/`: the three ONNX models converted to CoreML ML Programs (`.mlpackage`, FP16,
   macOS 14 target) with coremltools 9.0, by `scripts/export_models.py`. Each model is exported
   once per fixed input shape: 6 detection buckets, 6 `tiny_rec` buckets (`rec_*`) and 6
   `small_rec` buckets (`srec_*`). With all shapes static, Core ML schedules 95–99% of the
   operators on the Apple Neural Engine when a model is loaded for it.
2. The recognition graphs end in a softmax; the exported CoreML graphs append `reduce_argmax`
   and `reduce_max` over the character axis, so they output the per-time-step character index
   (`argmax_idx`) and its probability (`max_prob`) instead of the full `(B, T, C)` probability
   tensor.
3. `models_mnn/PP-OCRv6_{tiny,small}_rec_fp16.mnn`: the recognition ONNX models converted to
   FP16 MNN with pymnn 3.6.2 (`mnnconvert -f ONNX --fp16 --bizCode ocr`), used on the CPU for text
   lines wider than the largest CoreML bucket and for the cascade's second pass.
4. `models_mnn/PP-OCRv6_{tiny,small}_rec.dict.txt`: `PostProcess.character_dict` from each
   model's `inference.yml`, one entry per line, plus a trailing single-space entry (PaddleOCR's
   `use_space_char` convention): 6,904 + 1 and 18,708 + 1 entries.

Items 3 and 4 are produced by `scripts/export_mnn_and_dicts.py`. Re-running the export scripts
reproduces the same programs, weights and dictionaries (identical outputs), but not the same
bytes: the CoreML `Manifest.json` holds random item UUIDs, each `model.mlmodel` stores the
conversion date and is serialised in a varying field order, and each `.mnn` file stores a random
model UUID.
EOF

# Normalise metadata: no extended attributes, modes 0644/0755, a fixed mtime.
xattr -cr "$STAGE" 2>/dev/null || true
find "$STAGE" -type d -exec chmod 0755 {} +
find "$STAGE" -type f -exec chmod 0644 {} +
find "$STAGE" -exec touch -h -t 202601010000 {} +

# Sorted entry list; -n: do not recurse (the list already holds every entry). --no-xattrs and
# --no-mac-metadata keep com.apple.provenance and other attributes out of the pax headers.
(cd "$STAGE" && find LICENSE NOTICE.md models_coreml models_mnn | LC_ALL=C sort) > "$STAGE.list"
COPYFILE_DISABLE=1 tar -C "$STAGE" \
  --no-xattrs --no-mac-metadata --no-acls --no-fflags \
  --uid 0 --gid 0 --uname "" --gname "" \
  -n -czf "$OUT_TAR" -T "$STAGE.list"
rm -f "$STAGE.list"

ls -lh "$OUT_TAR"
shasum -a 256 "$OUT_TAR"
