"""统一模型导出工具：直接从官方 PaddleOCR ONNX 导出全部原生 CoreML 静态单形状模型（零 PyTorch 依赖）。

支持模型：
  - PP-OCRv6_small_det  -> 6 个检测桶 (640x640, 640x960, 960x640, 1280x896, 896x1280, 1280x1280)
  - PP-OCRv6_tiny_rec   -> 6 个识别桶 (16x320, 16x640, 8x1280, 4x320, 4x640, 2x1280)，含图内 argmax+max_prob
  - PP-OCRv6_small_rec  -> 6 个高精度识别桶 (srec_16x320..srec_2x1280)，含 Transformer 注意力 + 图内 argmax+max_prob
"""
import argparse
import os
import statistics
import time
import numpy as np


def get_attrs(node):
    import onnx

    d = {}
    for a in node.attribute:
        val = onnx.helper.get_attribute_value(a)
        if isinstance(val, bytes):
            val = val.decode("utf-8")
        d[a.name] = val
    return d


def resolve_reshape_shape(in_shape, target):
    """将含 0 / -1 的 ONNX Reshape 目标形状解析为纯正整数静态列表（ANE 最友好）。"""
    in_shape = [int(x) for x in in_shape]
    out = [int(x) for x in target]
    for i, v in enumerate(out):
        if v == 0:
            out[i] = in_shape[i]
    neg_idx = [i for i, v in enumerate(out) if v == -1]
    if neg_idx:
        tot = 1
        for x in in_shape:
            tot *= x
        known = 1
        for i, v in enumerate(out):
            if i != neg_idx[0]:
                known *= v
        out[neg_idx[0]] = tot // known
    return out


def build_static_mil_from_onnx(onnx_path, static_shape, rec_in_graph_decode=False):
    import onnx
    from onnx import numpy_helper
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    m = onnx.load(onnx_path)
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    nodes = list(m.graph.node)
    out_name = m.graph.output[0].name
    in_spec = mb.TensorSpec(shape=static_shape, dtype=types.fp32)

    @mb.program(input_specs=[in_spec], opset_version=ct.target.macOS14)
    def prog(x):
        env = {m.graph.input[0].name: x}
        # 静态形状常量表：对 Shape -> Slice -> Squeeze -> Concat 链做编译期常量折叠！
        const_env = dict(inits)

        def is_const(name):
            return name in const_env and name not in env

        def get_var(name):
            if name in env:
                return env[name]
            if name in const_env:
                arr = const_env[name]
                if arr.dtype == np.float64:
                    arr = arr.astype(np.float32)
                v = mb.const(val=arr)
                env[name] = v
                return v
            raise KeyError(f"Missing tensor: {name}")

        def get_const(name):
            if name in const_env:
                return const_env[name]
            raise KeyError(f"Expected constant: {name}")

        for n in nodes:
            op = n.op_type
            at = get_attrs(n)
            ins = list(n.input)
            o = n.output[0]

            if op == "Identity":
                if is_const(ins[0]):
                    const_env[o] = get_const(ins[0])
                else:
                    env[o] = get_var(ins[0])
            elif op == "Shape":
                shp = [int(d) for d in get_var(ins[0]).shape]
                const_env[o] = np.array(shp, dtype=np.int64)
            elif op == "Slice":
                starts = [int(v) for v in get_const(ins[1]).reshape(-1)]
                ends = [int(v) for v in get_const(ins[2]).reshape(-1)]
                axes = [int(v) for v in get_const(ins[3]).reshape(-1)] if len(ins) > 3 and ins[3] else list(range(len(starts)))
                steps = [int(v) for v in get_const(ins[4]).reshape(-1)] if len(ins) > 4 and ins[4] else [1] * len(starts)
                if is_const(ins[0]):
                    arr = get_const(ins[0])
                    sl = [slice(None)] * arr.ndim
                    for ax, st, ed, sp in zip(axes, starts, ends, steps):
                        sl[ax] = slice(st, ed, sp)
                    const_env[o] = arr[tuple(sl)]
                else:
                    inp = get_var(ins[0])
                    rank = len(inp.shape)
                    begin = [0] * rank
                    end = [int(d) for d in inp.shape]
                    stride = [1] * rank
                    for ax, st, ed, sp in zip(axes, starts, ends, steps):
                        ax = ax if ax >= 0 else rank + ax
                        begin[ax] = st
                        end[ax] = min(ed, end[ax])
                        stride[ax] = sp
                    env[o] = mb.slice_by_index(x=inp, begin=begin, end=end, stride=stride)
            elif op == "Squeeze":
                axes = list(at["axes"]) if "axes" in at else [int(v) for v in get_const(ins[1]).reshape(-1)]
                if is_const(ins[0]):
                    const_env[o] = np.squeeze(get_const(ins[0]), axis=tuple(axes))
                else:
                    env[o] = mb.squeeze(x=get_var(ins[0]), axes=axes)
            elif op == "Unsqueeze":
                axes = list(at["axes"]) if "axes" in at else [int(v) for v in get_const(ins[1]).reshape(-1)]
                if is_const(ins[0]):
                    arr = get_const(ins[0])
                    for ax in sorted(axes):
                        arr = np.expand_dims(arr, axis=ax)
                    const_env[o] = arr
                else:
                    env[o] = mb.expand_dims(x=get_var(ins[0]), axes=axes)
            elif op == "Concat":
                axis = int(at["axis"])
                if all(is_const(i) for i in ins):
                    const_env[o] = np.concatenate([np.atleast_1d(get_const(i)) for i in ins], axis=axis)
                else:
                    env[o] = mb.concat(values=[get_var(i) for i in ins], axis=axis)
            elif op == "Reshape":
                inp = get_var(ins[0])
                target = get_const(ins[1]).reshape(-1).tolist()
                resolved = resolve_reshape_shape(inp.shape, target)
                env[o] = mb.reshape(x=inp, shape=resolved)
            elif op == "Conv":
                inp = get_var(ins[0])
                w = get_const(ins[1]).astype(np.float32)
                b = get_const(ins[2]).astype(np.float32) if len(ins) > 2 and ins[2] else None
                strides = list(at.get("strides", [1, 1]))
                dilations = list(at.get("dilations", [1, 1]))
                groups = int(at.get("group", 1))
                if "auto_pad" in at and at["auto_pad"] == "SAME_UPPER":
                    kh, kw = w.shape[2], w.shape[3]
                    pt = (kh - 1) // 2; pb = (kh - 1) - pt
                    pl = (kw - 1) // 2; pr = (kw - 1) - pl
                    pad = [pt, pb, pl, pr]; pad_type = "custom"
                else:
                    pads = list(at.get("pads", [0, 0, 0, 0]))
                    pad = [pads[0], pads[2], pads[1], pads[3]]
                    pad_type = "custom" if any(pad) else "valid"
                kw_args = dict(x=inp, weight=mb.const(val=w), strides=strides, dilations=dilations, groups=groups, pad_type=pad_type)
                if pad_type == "custom":
                    kw_args["pad"] = pad
                if b is not None:
                    kw_args["bias"] = mb.const(val=b)
                env[o] = mb.conv(**kw_args)
            elif op == "ConvTranspose":
                inp = get_var(ins[0])
                w = get_const(ins[1]).astype(np.float32)
                b = get_const(ins[2]).astype(np.float32) if len(ins) > 2 and ins[2] else None
                strides = list(at.get("strides", [1, 1]))
                dilations = list(at.get("dilations", [1, 1]))
                groups = int(at.get("group", 1))
                pads = list(at.get("pads", [0, 0, 0, 0]))
                pad = [pads[0], pads[2], pads[1], pads[3]]
                kw_args = dict(x=inp, weight=mb.const(val=w), strides=strides, dilations=dilations, groups=groups,
                               pad_type="custom" if any(pad) else "valid")
                if any(pad):
                    kw_args["pad"] = pad
                if b is not None:
                    kw_args["bias"] = mb.const(val=b)
                env[o] = mb.conv_transpose(**kw_args)
            elif op == "BatchNormalization":
                inp = get_var(ins[0])
                scale = get_const(ins[1]).astype(np.float32)
                bias = get_const(ins[2]).astype(np.float32)
                mean = get_const(ins[3]).astype(np.float32)
                var = get_const(ins[4]).astype(np.float32)
                eps = float(at.get("epsilon", 1e-5))
                inv = scale / np.sqrt(var + eps)
                shift = bias - mean * inv
                shape = [1, -1] + [1] * (len(inp.shape) - 2)
                env[o] = mb.add(x=mb.mul(x=inp, y=mb.const(val=inv.reshape(shape))),
                                y=mb.const(val=shift.reshape(shape)))
            elif op == "Add":
                env[o] = mb.add(x=get_var(ins[0]), y=get_var(ins[1]))
            elif op == "Sub":
                env[o] = mb.sub(x=get_var(ins[0]), y=get_var(ins[1]))
            elif op == "Mul":
                env[o] = mb.mul(x=get_var(ins[0]), y=get_var(ins[1]))
            elif op == "Div":
                env[o] = mb.real_div(x=get_var(ins[0]), y=get_var(ins[1]))
            elif op == "Pow":
                env[o] = mb.pow(x=get_var(ins[0]), y=get_var(ins[1]))
            elif op == "Sqrt":
                env[o] = mb.sqrt(x=get_var(ins[0]))
            elif op == "Relu":
                env[o] = mb.relu(x=get_var(ins[0]))
            elif op == "Sigmoid":
                env[o] = mb.sigmoid(x=get_var(ins[0]))
            elif op == "HardSigmoid":
                alpha = float(at.get("alpha", 0.2))
                beta = float(at.get("beta", 0.5))
                env[o] = mb.clip(
                    x=mb.add(x=mb.mul(x=get_var(ins[0]), y=mb.const(val=np.float32(alpha))),
                             y=mb.const(val=np.float32(beta))),
                    alpha=0.0, beta=1.0,
                )
            elif op == "Erf":
                env[o] = mb.erf(x=get_var(ins[0]))
            elif op == "GlobalAveragePool":
                env[o] = mb.reduce_mean(x=get_var(ins[0]), axes=[2, 3], keep_dims=True)
            elif op == "ReduceMean":
                axes = list(at["axes"])
                kd = bool(at.get("keepdims", 1))
                env[o] = mb.reduce_mean(x=get_var(ins[0]), axes=axes, keep_dims=kd)
            elif op == "MaxPool":
                inp = get_var(ins[0])
                ks = list(at["kernel_shape"])
                strides = list(at.get("strides", [1, 1]))
                if "auto_pad" in at and at["auto_pad"] == "SAME_UPPER":
                    pt = (ks[0] - 1) // 2; pb = (ks[0] - 1) - pt
                    pl = (ks[1] - 1) // 2; pr = (ks[1] - 1) - pl
                    env[o] = mb.max_pool(x=inp, kernel_sizes=ks, strides=strides, pad_type="custom", pad=[pt, pb, pl, pr])
                else:
                    pads = list(at.get("pads", [0, 0, 0, 0]))
                    pad = [pads[0], pads[2], pads[1], pads[3]]
                    env[o] = mb.max_pool(x=inp, kernel_sizes=ks, strides=strides,
                                         pad_type="custom" if any(pad) else "valid",
                                         **({"pad": pad} if any(pad) else {}))
            elif op == "AveragePool":
                inp = get_var(ins[0])
                ks = list(at["kernel_shape"])
                strides = list(at.get("strides", [1, 1]))
                pads = list(at.get("pads", [0, 0, 0, 0]))
                pad = [pads[0], pads[2], pads[1], pads[3]]
                env[o] = mb.avg_pool(x=inp, kernel_sizes=ks, strides=strides,
                                     pad_type="custom" if any(pad) else "valid",
                                     exclude_padding_from_average=not bool(at.get("count_include_pad", 0)),
                                     **({"pad": pad} if any(pad) else {}))
            elif op == "Resize":
                inp = get_var(ins[0])
                scales = get_const(ins[2])
                sh, sw = int(round(float(scales[2]))), int(round(float(scales[3])))
                env[o] = mb.upsample_nearest_neighbor(x=inp, scale_factor_height=sh, scale_factor_width=sw)
            elif op == "Transpose":
                env[o] = mb.transpose(x=get_var(ins[0]), perm=list(at["perm"]))
            elif op == "MatMul":
                a_var = get_var(ins[0])
                b_var = mb.const(val=get_const(ins[1]).astype(np.float32)) if is_const(ins[1]) else get_var(ins[1])
                env[o] = mb.matmul(x=a_var, y=b_var)
            elif op == "Softmax":
                env[o] = mb.softmax(x=get_var(ins[0]), axis=int(at.get("axis", -1)))
            else:
                raise NotImplementedError(f"Unsupported op: {op}")

        if rec_in_graph_decode:
            probs = env[out_name]
            idx = mb.reduce_argmax(x=probs, axis=-1, keep_dims=False, name="argmax_idx")
            val = mb.reduce_max(x=probs, axes=[-1], keep_dims=False, name="max_prob")
            return idx, val
        return mb.identity(x=env[out_name], name="fetch_name_0")

    return prog


def export_static(onnx_path, out_pkg, static_shape, rec_in_graph_decode=False):
    import coremltools as ct

    prog = build_static_mil_from_onnx(onnx_path, static_shape, rec_in_graph_decode=rec_in_graph_decode)
    inputs = [ct.TensorType(name="x", shape=static_shape, dtype=np.float16)]
    if rec_in_graph_decode:
        outputs = [
            ct.TensorType(name="argmax_idx", dtype=np.int32),
            ct.TensorType(name="max_prob", dtype=np.float16),
        ]
    else:
        outputs = [ct.TensorType(name="fetch_name_0", dtype=np.float16)]
    mlmodel = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        inputs=inputs,
        outputs=outputs,
    )
    os.makedirs(os.path.dirname(out_pkg), exist_ok=True)
    mlmodel.save(out_pkg)
    return out_pkg


DET_BUCKETS = [
    (640, 640),
    (640, 960),
    (960, 640),
    (1280, 896),
    (896, 1280),
    (1280, 1280),
]

REC_BUCKETS = [
    (16, 320), (16, 640), (8, 1280),
    (4, 320),  (4, 640),  (2, 1280),
]


def main():
    p = argparse.ArgumentParser(description="Export all 18 static CoreML .mlpackage models from PaddleOCR ONNX")
    p.add_argument("--out-dir", default=os.path.expanduser("~/.cache/silicon-ocr/models_coreml"))
    p.add_argument("--only", choices=["all", "det", "tiny_rec", "small_rec"], default="all")
    p.add_argument("--det-onnx", default=os.path.expanduser("~/.paddlex/official_models/PP-OCRv6_small_det_onnx/inference.onnx"))
    p.add_argument("--tiny-rec-onnx", default=os.path.expanduser("~/.paddlex/official_models/PP-OCRv6_tiny_rec_onnx/inference.onnx"))
    p.add_argument("--small-rec-onnx", default=os.path.expanduser("~/.paddlex/official_models/PP-OCRv6_small_rec_onnx/inference.onnx"))
    p.add_argument("--bench", action="store_true")
    args = p.parse_args()

    if args.bench:
        import coremltools as ct
        import onnxruntime as ort

    rng = np.random.default_rng(42)
    targets = ["det", "tiny_rec", "small_rec"] if args.only == "all" else [args.only]

    if "det" in targets:
        ort_sess = ort.InferenceSession(args.det_onnx, providers=["CPUExecutionProvider"]) if args.bench else None
        for h, w in DET_BUCKETS:
            pkg = os.path.join(args.out_dir, f"det_{h}x{w}.mlpackage")
            shape = (1, 3, h, w)
            export_static(args.det_onnx, pkg, shape, rec_in_graph_decode=False)
            print(f"Exported {pkg}", flush=True)
            if args.bench and (h, w) in ((640, 640), (1280, 896)):
                x32 = rng.standard_normal(shape, dtype=np.float32)
                x16 = x32.astype(np.float16)
                ref = ort_sess.run(None, {"x": x32})[0]
                m = ct.models.MLModel(pkg, compute_units=ct.ComputeUnit.CPU_AND_NE)
                out = m.predict({"x": x16})["fetch_name_0"]
                mae = float(np.abs(out.astype(np.float32) - ref).mean())
                print(f"  [det_{h}x{w} ANE] mae={mae:.5f}", flush=True)

    rec_specs = []
    if "tiny_rec" in targets:
        rec_specs.append(("rec", args.tiny_rec_onnx))
    if "small_rec" in targets:
        rec_specs.append(("srec", args.small_rec_onnx))

    for prefix, onnx_path in rec_specs:
        ort_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]) if args.bench else None
        for b, w in REC_BUCKETS:
            pkg = os.path.join(args.out_dir, f"{prefix}_{b}x{w}.mlpackage")
            shape = (b, 3, 48, w)
            export_static(onnx_path, pkg, shape, rec_in_graph_decode=True)
            print(f"Exported {pkg}", flush=True)
            if args.bench and b in (16, 4) and w in (320, 640):
                x32 = rng.standard_normal(shape, dtype=np.float32)
                x16 = x32.astype(np.float16)
                ref = ort_sess.run(None, {"x": x32})[0]
                ref_idx = ref.argmax(-1)
                for cu_name, cu in [("ANE", ct.ComputeUnit.CPU_AND_NE), ("GPU", ct.ComputeUnit.CPU_AND_GPU)]:
                    m = ct.models.MLModel(pkg, compute_units=cu)
                    for _ in range(3):
                        out = m.predict({"x": x16})
                    ts = []
                    for _ in range(10):
                        t0 = time.perf_counter()
                        out = m.predict({"x": x16})
                        ts.append((time.perf_counter() - t0) * 1000)
                    agree = float((out["argmax_idx"] == ref_idx).mean())
                    med = statistics.median(ts)
                    print(f"  [{prefix}_{b}x{w} {cu_name}] median={med:6.2f}ms ({med/b:.2f}ms/line) argmax_agree={agree:.5f}", flush=True)


if __name__ == "__main__":
    main()
