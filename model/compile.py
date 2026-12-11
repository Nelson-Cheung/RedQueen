#!/usr/bin/env python3
"""Compile model.py with TVM's C backend into model/gen."""

import re
import sys
from pathlib import Path

import numpy as np
import tvm
from tvm import relax as rx
from tvm.tirx import PrimFunc

import model as spec

ROOT = Path(__file__).resolve().parent
GEN = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT.parent / "build" / "model"


def build_module(weights):
    # TVM's parser reads the function source, so the graph is a real file.
    lines = [
        "import numpy as np",
        "from tvm.script import relax as R",
        f"W = np.load(r'{GEN / 'weights.npz'}')",
        "",
        "@R.function",
        f"def mlp(inp: R.Tensor((1, {spec.IN}), 'float32')):",
        "    with R.dataflow():",
        "        h = inp",
    ]
    for i, (_units, act) in enumerate(spec.LAYERS):
        lines.append(f"        h = R.matmul(h, R.const(W['w{i}']))")
        if act == "relu":
            lines.append("        h = R.nn.relu(h)")
    lines += [
        "        R.output(h)",
        "    return h",
        "",
    ]
    graph = GEN / "_graph.py"
    graph.write_text("\n".join(lines) + "\n")
    import importlib.util

    module_spec = importlib.util.spec_from_file_location("nn_graph", graph)
    graph_mod = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(graph_mod)
    mod = tvm.IRModule.from_expr(graph_mod.mlp)
    mod = rx.get_pipeline("default")(mod)
    tir = tvm.IRModule({gv: fn for gv, fn in mod.functions_items() if isinstance(fn, PrimFunc)})
    return tvm.tirx.build(tir, target="c").inspect_source()


def c_array(name, arr):
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    body = ", ".join(f"{v:.8e}f" for v in flat)
    return f"static float {name}[{flat.size}] = {{{body}}};\n"


def by_suffix(names, prefix):
    found = []
    for name in names:
        if name == prefix:
            found.append((0, name))
        elif name.startswith(prefix) and name[len(prefix) :].isdigit():
            found.append((int(name[len(prefix) :]), name))
    return [name for _, name in sorted(found)]


def symbol_map(names):
    """TVM emits one C function per distinct kernel, so identical ReLUs share a name."""
    mats = by_suffix(names, "__tvm_ffi_matmul")
    relus = by_suffix(names, "__tvm_ffi_relu")
    mat_for = {}
    relu_for = {}
    width = spec.IN
    mi = ri = 0
    for units, act in spec.LAYERS:
        key = (width, units)
        if key not in mat_for:
            if mi >= len(mats):
                sys.exit(f"TVM matmul missing for {width}->{units}; have {mats}")
            mat_for[key] = mats[mi]
            mi += 1
        if act == "relu" and units not in relu_for:
            if ri >= len(relus):
                sys.exit(f"TVM relu missing for width {units}; have {relus}")
            relu_for[units] = relus[ri]
            ri += 1
        width = units
    return mat_for, relu_for


def emit_entry(weights, names):
    mat_for, relu_for = symbol_map(names)
    width = spec.IN
    max_w = max(width, *(units for units, _ in spec.LAYERS))
    lines = []
    decls = []
    for i, ((units, act), W) in enumerate(zip(spec.LAYERS, weights)):
        wt = np.ascontiguousarray(W.T)
        lines.append(c_array(f"w{i}", wt))
        mat = mat_for[(width, units)]
        decls.append(mat)
        step = [
            f"    /* layer {i}: {width} -> {units} */",
            f"    shape_a[0] = 1; shape_a[1] = {width};",
            f"    shape_b[0] = {width}; shape_b[1] = {units};",
            f"    shape_c[0] = 1; shape_c[1] = {units};",
            "    tensor2(&ta, cur, shape_a);",
            f"    tensor2(&tb, w{i}, shape_b);",
            "    tensor2(&tc, nxt, shape_c);",
            f"    fill3(arg3, &ta, &tb, &tc);",
            f"    if ({mat}(0, arg3, 3, 0)) return -1;",
        ]
        if act == "relu":
            relu = relu_for[units]
            decls.append(relu)
            step += [
                f"    shape_a[0] = 1; shape_a[1] = {units};",
                "    tensor2(&ta, nxt, shape_a);",
                "    tensor2(&tb, cur, shape_a);",
                "    fill2(arg2, &ta, &tb);",
                f"    if ({relu}(0, arg2, 2, 0)) return -1;",
            ]
            cur_after = "cur"
        else:
            step.append("    swap = cur; cur = nxt; nxt = swap;")
            cur_after = "cur"
        lines.append("\n".join(step))
        width = units
    body = "\n".join(lines)
    ordered = list(dict.fromkeys(decls))
    externs = "\n".join(
        f"extern int32_t {name}(void *, void *, int32_t, void *);" for name in ordered
    )
    return f"""
#include <stdint.h>
#include "dlpack/dlpack.h"
#include "tvm/ffi/c_api.h"

{externs}

static void tensor2(DLTensor *t, void *data, int64_t *shape)
{{
	t->data = data;
	t->device.device_type = kDLCPU;
	t->device.device_id = 0;
	t->ndim = 2;
	t->dtype.code = kDLFloat;
	t->dtype.bits = 32;
	t->dtype.lanes = 1;
	t->shape = shape;
	t->strides = 0;
	t->byte_offset = 0;
}}

static void fill2(TVMFFIAny *args, DLTensor *a, DLTensor *b)
{{
	unsigned i;
	for (i = 0; i < 2; i++) {{
		args[i].type_index = 0;
		args[i].zero_padding = 0;
		args[i].v_uint64 = 0;
	}}
	args[0].v_ptr = a;
	args[1].v_ptr = b;
}}

static void fill3(TVMFFIAny *args, DLTensor *a, DLTensor *b, DLTensor *c)
{{
	unsigned i;
	for (i = 0; i < 3; i++) {{
		args[i].type_index = 0;
		args[i].zero_padding = 0;
		args[i].v_uint64 = 0;
	}}
	args[0].v_ptr = a;
	args[1].v_ptr = b;
	args[2].v_ptr = c;
}}

int nn_model_run_f32(const float *in, float *out)
{{
	float buf0[{max_w}];
	float buf1[{max_w}];
	float *cur = buf0;
	float *nxt = buf1;
	float *swap;
	int64_t shape_a[2], shape_b[2], shape_c[2];
	DLTensor ta, tb, tc;
	TVMFFIAny arg2[2], arg3[3];
	unsigned i;

	for (i = 0; i < {spec.IN}; i++)
		cur[i] = in[i];
	for (; i < {max_w}; i++)
		cur[i] = 0;

{body}

	for (i = 0; i < {spec.LAYERS[-1][0]}; i++)
		out[i] = {cur_after}[i];
	return 0;
}}

int nn_model_run(const int32_t *in, int32_t *out)
{{
	float fin[{spec.IN}];
	float fout[{spec.LAYERS[-1][0]}];
	unsigned i;
	int rc;

	for (i = 0; i < {spec.IN}; i++)
		fin[i] = (float)in[i];
	rc = nn_model_run_f32(fin, fout);
	if (rc)
		return rc;
	for (i = 0; i < {spec.LAYERS[-1][0]}; i++)
		out[i] = (int32_t)fout[i];
	return 0;
}}
"""


def main():
    spec.apply_env()
    weights = spec.weights()
    if len(weights) != len(spec.LAYERS):
        sys.exit("weights() does not match LAYERS")
    GEN.mkdir(exist_ok=True)
    np.savez(
        GEN / "weights.npz",
        **{f"w{i}": np.ascontiguousarray(W.T) for i, W in enumerate(weights)},
    )
    src = build_module(weights)
    names = set(re.findall(r"int32_t (__tvm_ffi_[A-Za-z0-9_]+)\s*\(", src))
    entry = emit_entry(weights, names)
    (GEN / "kernels.c").write_text(src)
    (GEN / "nn_entry.c").write_text(entry)
    out = spec.LAYERS[-1][0]
    (GEN / "io.h").write_text(
        f"#ifndef NN_IO_H\n#define NN_IO_H\n#define NN_IN {spec.IN}\n#define NN_OUT {out}\n#endif\n"
    )
    print(f"wrote {GEN}  in={spec.IN} out={out} symbols={len(names)}")


if __name__ == "__main__":
    main()
