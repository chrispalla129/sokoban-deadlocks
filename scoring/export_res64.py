"""Write res64's weights as one flat little-endian f32 file for the browser game (web/res64.f32).

Order: Conv_0..Conv_8 then Dense_0, Dense_1, each kernel (Flax layout: HWIO for convs, in x out for dense)
followed by its bias. web/src/res64.rs reads them back in that order.

usage: .venv/bin/python -I export_res64.py [msgpack] [out]
"""
import sys

import numpy as np
from flax import serialization

src = sys.argv[1] if len(sys.argv) > 1 else "results/v2-gpu/models/res64.msgpack"
out = sys.argv[2] if len(sys.argv) > 2 else "web/res64.f32"
p = serialization.msgpack_restore(open(src, "rb").read())["params"]
names = [f"Conv_{i}" for i in range(9)] + ["Dense_0", "Dense_1"]
assert sorted(p) == sorted(names), sorted(p)
flat = np.concatenate([np.asarray(p[n][k], np.float32).ravel() for n in names for k in ("kernel", "bias")])
assert flat.size == 301953, flat.size  # res64.json's parameter count
flat.astype("<f4").tofile(out)
print(f"{out}: {flat.size} floats")
