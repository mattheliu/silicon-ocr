"""Export the CPU (MNN) recognition models and the character dictionaries of the model bundle.

Inputs are the official PaddleOCR ONNX releases on Hugging Face, as downloaded by PaddleX into
~/.paddlex/official_models/ (pinned revisions are listed in scripts/package_models.sh's NOTICE):

  - PP-OCRv6_tiny_rec_onnx/{inference.onnx, inference.yml}
  - PP-OCRv6_small_rec_onnx/{inference.onnx, inference.yml}

Outputs, in --out-dir:

  - PP-OCRv6_{tiny,small}_rec_fp16.mnn: `mnnconvert -f ONNX --fp16 --bizCode ocr` (pymnn 3.6.2)
  - PP-OCRv6_{tiny,small}_rec.dict.txt: PostProcess.character_dict from inference.yml, one entry per
    line, plus a trailing " " entry (PaddleOCR's use_space_char convention). The engine adds the
    CTC blank at index 0 itself.

Usage: python scripts/export_mnn_and_dicts.py --out-dir /tmp/models_mnn
"""
import argparse
import os
import shutil
import subprocess
import sys

import yaml  # PyYAML

MODELS = ("tiny", "small")


def find_mnnconvert() -> str:
    exe = shutil.which("mnnconvert") or os.path.join(os.path.dirname(sys.executable), "mnnconvert")
    if not os.path.exists(exe):
        raise SystemExit("mnnconvert not found: pip install MNN==3.6.2")
    return exe


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=os.path.expanduser("~/.paddlex/official_models"),
                    help="Directory holding PP-OCRv6_{tiny,small}_rec_onnx/")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    conv = find_mnnconvert()
    for m in MODELS:
        src = os.path.join(args.src, f"PP-OCRv6_{m}_rec_onnx")
        with open(os.path.join(src, "inference.yml"), encoding="utf-8") as fh:
            chars = list(yaml.safe_load(fh)["PostProcess"]["character_dict"])
        dict_path = os.path.join(args.out_dir, f"PP-OCRv6_{m}_rec.dict.txt")
        with open(dict_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(chars + [" "]) + "\n")
        out = os.path.join(args.out_dir, f"PP-OCRv6_{m}_rec_fp16.mnn")
        subprocess.run([conv, "-f", "ONNX", "--modelFile", os.path.join(src, "inference.onnx"),
                        "--MNNModel", out, "--bizCode", "ocr", "--fp16"], check=True, stdout=subprocess.DEVNULL)
        print(f"{m}: {len(chars)} + 1 dictionary entries -> {dict_path}; {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
