#!/usr/bin/env python3
"""Check the TVM C model against the NumPy network in model/model.py."""

import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model"
BUILD = ROOT / "build" / "model"
SO = ROOT / "build" / "test" / "nn_model.so"
PY = ROOT / ".tools" / "python" / "bin" / "python3"


def reference(x, weights, layers):
    h = np.asarray(x, dtype=np.float32).reshape(1, -1)
    for weight, act in zip(weights, layers):
        h = h @ weight.T
        if act == "relu":
            h = np.maximum(h, 0)
    return h.reshape(-1)


def ensure_sources():
    if not PY.is_file():
        sys.exit("run ./setup.sh first")
    subprocess.check_call([str(PY), "compile.py", str(BUILD)], cwd=MODEL)


def load_library():
    tvm = Path(subprocess.check_output(
        [str(PY), "-c", "import pathlib, tvm; print(pathlib.Path(tvm.__file__).resolve().parents[1])"],
        text=True,
    ).strip())
    SO.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "gcc", "-shared", "-fPIC", "-O2",
        f"-I{tvm / 'tvm' / 'include'}",
        f"-I{tvm / 'tvm_ffi' / 'include'}",
        "-o", str(SO),
        str(MODEL / "tvm_stub.c"),
        str(BUILD / "kernels.c"),
        str(BUILD / "nn_entry.c"),
        "-lm",
    ]
    subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(SO))
    lib.nn_model_run_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nn_model_run_f32.restype = ctypes.c_int
    return lib


def run_c(lib, x, n_out):
    src = np.asarray(x, dtype=np.float32)
    dst = np.zeros(n_out, dtype=np.float32)
    rc = lib.nn_model_run_f32(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise AssertionError(f"nn_model_run_f32 returned {rc} for {src}")
    return dst


def main():
    sys.path.insert(0, str(MODEL))
    import model

    ensure_sources()
    lib = load_library()
    weights = model.weights()
    acts = [act for _, act in model.LAYERS]
    n_out = model.LAYERS[-1][0]
    rng = np.random.default_rng(2)
    cases = [
        np.zeros(model.IN, dtype=np.float32),
        np.ones(model.IN, dtype=np.float32),
        np.arange(1, model.IN + 1, dtype=np.float32),
        -np.arange(1, model.IN + 1, dtype=np.float32),
        rng.standard_normal(model.IN).astype(np.float32),
    ]
    for x in cases:
        got = run_c(lib, x, n_out)
        exp = reference(x, weights, acts)
        if not np.allclose(got, exp, rtol=1e-4, atol=1e-4):
            raise SystemExit(f"mismatch\n  in  {x}\n  c   {got}\n  py  {exp}")
    print(f"ok  {len(cases)} inputs  {model.IN}->{n_out}")


if __name__ == "__main__":
    main()
