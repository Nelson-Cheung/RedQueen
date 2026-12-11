"""MLP compiled into the kernel module.

Edit IN and LAYERS, then run `make -C model`. Each pair is
(output width, activation). The last activation should be None.
"""

import numpy as np

SEED = 1
IN = 8
LAYERS = [
    (32, "relu"),
    (16, "relu"),
    (4, "relu"),
    (2, None),
]


def weights():
    rng = np.random.default_rng(SEED)
    out = []
    width = IN
    for units, _act in LAYERS:
        # (out, in). compile.py feeds the transpose to matmul.
        out.append(rng.standard_normal((units, width)).astype(np.float32) * 0.05)
        width = units
    return out
