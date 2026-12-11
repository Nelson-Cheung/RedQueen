"""MLP compiled into the kernel module.

Edit IN and LAYERS. XDP always calls bpf_infer and does not see this shape.
Each pair is (output width, activation). The last activation should be None.
"""

import os

import numpy as np

SEED = 1
IN = 8
LAYERS = [
    (32, "relu"),
    (16, "relu"),
    (4, "relu"),
    (2, None),
]


def apply_env():
    spec = os.environ.get("NN_LAYERS", "").strip()
    if not spec:
        return
    dims = [int(part) for part in spec.split(",") if part]
    if len(dims) < 2:
        raise SystemExit("NN_LAYERS needs an input width and at least one layer")
    global IN, LAYERS
    IN = dims[0]
    LAYERS = [(n, "relu") for n in dims[1:-1]] + [(dims[-1], None)]


def weights():
    rng = np.random.default_rng(SEED)
    out = []
    width = IN
    for units, _act in LAYERS:
        # (out, in). compile.py feeds the transpose to matmul.
        out.append(rng.standard_normal((units, width)).astype(np.float32) * 0.05)
        width = units
    return out
