"""Report how many operations of each CoreML bucket Core ML schedules on the Apple Neural Engine.

Source of the "ANE op share" figures in README.md. Uses Core ML's own compute plan
(`MLComputePlan`, macOS 14.4+, coremltools >= 8) with `CPU_AND_NE`, counting non-const
operations whose preferred compute device is the Neural Engine.

Usage:
  python bench/check_ane_placement.py [MODELS_COREML_DIR] [--min-share 0.9] [--json out.json]

MODELS_COREML_DIR defaults to ~/.cache/silicon-ocr/v0.1.0/models_coreml (or ~/.cache/silicon-ocr/models_coreml). Exits non-zero if any
bucket's ANE share is below --min-share.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("models_dir", nargs="?", default=None)
    p.add_argument("--min-share", type=float, default=0.0, help="fail if any bucket is below this ANE share")
    p.add_argument("--json", default=None, help="write per-bucket results to this JSON file")
    args = p.parse_args()

    import coremltools as ct
    from coremltools.models.compute_device import MLGPUComputeDevice, MLNeuralEngineComputeDevice
    from coremltools.models.compute_plan import MLComputePlan

    if args.models_dir:
        models_dir = Path(args.models_dir).expanduser()
    else:  # same lookup order as the package: versioned cache dir first, then the cache root
        cache = Path.home() / ".cache" / "silicon-ocr"
        models_dir = next(
            (d for d in (cache / "v0.1.0" / "models_coreml", cache / "models_coreml") if d.is_dir()),
            cache / "v0.1.0" / "models_coreml",
        )
    pkgs = sorted(models_dir.glob("*.mlpackage"))
    if not pkgs:
        print(f"No .mlpackage found in {models_dir}", file=sys.stderr)
        return 2

    results = {}
    failed = False
    with tempfile.TemporaryDirectory() as td:
        for pkg in pkgs:
            compiled = ct.models.utils.compile_model(str(pkg), destination_path=str(Path(td) / f"{pkg.stem}.mlmodelc"))
            plan = MLComputePlan.load_from_path(path=str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
            counts: Counter = Counter()
            off_ane: Counter = Counter()
            for op in plan.model_structure.program.functions["main"].block.operations:
                if op.operator_name == "const":
                    continue
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if usage is None:
                    continue
                dev = usage.preferred_compute_device
                kind = (
                    "ANE" if isinstance(dev, MLNeuralEngineComputeDevice)
                    else "GPU" if isinstance(dev, MLGPUComputeDevice)
                    else "CPU"
                )
                counts[kind] += 1
                if kind != "ANE":
                    off_ane[op.operator_name] += 1
            total = sum(counts.values())
            share = counts["ANE"] / total if total else 0.0
            results[pkg.stem] = {"ops": total, "ane_share": round(share, 4), "non_ane_ops": dict(off_ane)}
            ok = share >= args.min_share
            failed |= not ok
            print(f"[{'OK' if ok else 'LOW'}] {pkg.stem:16s} ANE {share:6.1%} of {total:3d} ops  non-ANE: {dict(off_ane)}")

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
