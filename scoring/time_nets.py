"""Per-position cost of the learned detectors: latency at batch 1 and throughput at bigger batches, on real
test positions, on the device JAX picks (run once with JAX_PLATFORMS=cuda and once with =cpu).

Models: small nets given as <models_dir>:<arch>,..., each also as <arch>_tta (averaged over the 8 board
symmetries, in one call), plus FAR AI's DRC(3,3) value and probe (2 thinking ticks, then the probe's dot
product; checkpoint drc_ckpt/model, probe <probe.json>). Jit-compiled and warmed up; the time is the median
over repeated calls of block_until_ready. Building the input planes from a board is not counted.
Batches: 1, 64, 1024 (and 8192 on a GPU).

Writes <out>/net_costs_<platform>.csv: model, params, device, batch, ms_per_batch, us_per_position.
usage: .venv/bin/python -I time_nets.py <data_dir> <out_dir> <probe.json> <models_dir>:<arch>[,<arch>...] ...
"""
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves this script's folder off the path
from drc import DRC, load_params  # noqa: E402
from nets import make  # noqa: E402
from positions import load, rgb  # noqa: E402

DATA, OUT, PROBE = sys.argv[1:4]
SPECS = [(d, a.split(",")) for d, a in (s.rsplit(":", 1) for s in sys.argv[4:])]
SYMS = [(k, f) for k in range(4) for f in (0, 1)]
dev = jax.devices()[0]
BATCHES = (1, 64, 1024, 8192) if dev.platform == "gpu" else (1, 64, 1024)  # a CPU is saturated by 1024
P = load(DATA, "test")
pick = np.random.default_rng(0).choice(len(P["y"]), max(BATCHES), replace=False)
X = P["planes"][pick].transpose(0, 2, 3, 1).astype(np.float32)
OBS = rgb(P["planes"][pick], P["player"][pick])


def tta(apply):
    def f(p, x):
        xs = []
        for k, fl in SYMS:
            r = jnp.rot90(x, k, axes=(1, 2))
            xs.append(r[:, :, ::-1] if fl else r)
        return jax.nn.sigmoid(apply(p, jnp.concatenate(xs))).reshape(len(SYMS), -1).mean(0)
    return f


def timed(fn, args, budget_s=1.0, max_reps=500):
    jax.block_until_ready(fn(*args))  # compile + warm up
    jax.block_until_ready(fn(*args))
    times, start = [], time.perf_counter()
    while len(times) < max_reps and (len(times) < 5 or time.perf_counter() - start < budget_s):
        t = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t)
    return float(np.median(times))


models = []
for d, archs in SPECS:
    for a in archs:
        m = make(a)
        params = serialization.from_bytes(m.init(jax.random.PRNGKey(0), jnp.zeros((1, 10, 10, 4))), open(f"{d}/{a}.msgpack", "rb").read())
        n = int(sum(v.size for v in jax.tree_util.tree_leaves(params)))
        models.append((a, n, jax.jit(lambda p, x, m=m: jax.nn.sigmoid(m.apply(p, x))), params, X))
        models.append((f"{a}_tta", n, jax.jit(tta(m.apply)), params, X))
net = DRC(load_params(os.path.join(os.path.dirname(os.path.abspath(__file__)), "drc_ckpt", "model")))
pr = json.load(open(PROBE))
probe = {k: jnp.asarray(pr[k]) for k in ("mean", "scale", "coef")}


def drc_fn(probe, o):
    carry = net.init_carry(o.shape[0])
    for _ in range(2):
        carry, _, v, hid, pooled = net._step_impl(carry, o)
    f = (jnp.concatenate([hid, pooled], -1) - probe["mean"]) / probe["scale"]
    return v, f @ probe["coef"] + pr["intercept"]


drc_params = int(sum(np.size(v) for v in jax.tree_util.tree_leaves(net.p))) if hasattr(net, "p") else -1
models.append(("drc+probe", drc_params, jax.jit(drc_fn), probe, OBS))

rows = []
for name, n, fn, params, inp in models:
    for b in BATCHES:
        if name.endswith("_tta") and b > 1024:
            continue  # 8 boards per position: 8192 positions is 65K boards, past res128's GPU memory
        x = jax.device_put(jnp.asarray(inp[:b]), dev)
        s = timed(fn, (params, x))
        rows.append(dict(model=name, params=n, device=str(dev), batch=b, ms_per_batch=s * 1e3, us_per_position=s * 1e6 / b))
        print(f"{name:14s} {str(dev):10s} batch {b:5d}: {s * 1e3:9.3f} ms/batch  {s * 1e6 / b:9.2f} us/position", flush=True)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, f"net_costs_{dev.platform}.csv"), "w") as f:
    f.write("model,params,device,batch,ms_per_batch,us_per_position\n")
    f.writelines(f"{r['model']},{r['params']},{r['device']},{r['batch']},{r['ms_per_batch']:.6g},{r['us_per_position']:.6g}\n" for r in rows)
