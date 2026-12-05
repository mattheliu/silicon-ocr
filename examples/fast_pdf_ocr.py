"""Streaming PDF batch OCR example using pypdfium2 + silicon-ocr `iter_batch`.

Memory stays bounded regardless of PDF page count (only `chunk_size` pages are rendered in RAM at once).

Usage:
  python examples/fast_pdf_ocr.py input.pdf [--mode cascade|accurate] [--dpi 150] [--chunk-size 16] [--out out.txt]
"""
import argparse
import sys
import time
import numpy as np
import pypdfium2 as pdfium

from silicon_ocr import RapidOCR


def _render_pages(pdf: pdfium.PdfDocument, scale: float):
    for i in range(len(pdf)):
        page = pdf[i]
        bmp = page.render(scale=scale)
        arr = np.asarray(bmp.to_pil().convert("RGB"), dtype=np.uint8)
        bmp.close()
        page.close()
        yield arr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("--mode", choices=["cascade", "accurate", "tiny"], default="cascade")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--chunk-size", type=int, default=16)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    t0 = time.perf_counter()
    ocr = RapidOCR(mode=args.mode)
    t_load = time.perf_counter()
    pdf = pdfium.PdfDocument(args.pdf)
    n_pages = len(pdf)
    scale = args.dpi / 72.0

    chunks = []
    for idx, pg in enumerate(
        ocr.iter_batch(_render_pages(pdf, scale), chunk_size=args.chunk_size, is_rgb=True)
    ):
        chunks.append(f"--- Page {idx + 1} ---\n" + "\n".join(pg.txts or ()))

    tot_s = time.perf_counter() - t_load
    print(
        f"PDF {n_pages} pages (chunk={args.chunk_size}) | load={t_load - t0:.2f}s | "
        f"render+OCR={tot_s:.2f}s ({tot_s / max(n_pages, 1) * 1000:.1f}ms/page)",
        file=sys.stderr,
    )
    text_out = "\n\n".join(chunks)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text_out)
    else:
        print(text_out[:1200])
    ocr.close()


if __name__ == "__main__":
    main()
