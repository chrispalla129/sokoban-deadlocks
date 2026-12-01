"""Score the states stored by scale_run.py with the small trained nets and add their per-level AUCs.

usage: python3 -I score_nets.py <scripts_dir> <models_dir> <levels_dir> <out.jsonl> <in.jsonl> [<in.jsonl> ...]
"""
import importlib.util
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from sklearn.metrics import roc_auc_score

SD, MD, LD, OUT = sys.argv[1:5]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load("pilot", os.path.join(SD, "pilot.py"))
N = load("nets", os.path.join(SD, "nets.py"))
W = P.W
nets = {}
for arch in ("tied32", "cnn32"):
    m = N.make(arch)
    tmpl = m.init(jax.random.PRNGKey(0), jnp.zeros((1, W, W, 4)))
    prm = serialization.from_bytes(tmpl, open(os.path.join(MD, f"{arch}.msgpack"), "rb").read())
    meta = json.load(open(os.path.join(MD, f"{arch}.json")))
    nets[arch] = (jax.jit(lambda p, x, m=m: jax.nn.sigmoid(m.apply(p, x))), prm, meta)


def planes(lv, boxes, reg):
    x = np.zeros((W * W, 4), np.float32)
    for i in range(W * W):
        x[i] = ((lv.walls >> i) & 1, (lv.goals >> i) & 1, (boxes >> i) & 1, (reg >> i) & 1)
    return x.reshape(W, W, 4)


timing, levels_cache, recs = {}, {}, []
for path in sys.argv[5:]:
    for line in open(path):
        r = json.loads(line)
        if "timing" in r:
            timing.update(r["timing"])
        else:
            recs.append(r)

# per-state latency at batch size one, after compilation
x1 = jnp.zeros((1, W, W, 4))
for arch, (f, prm, meta) in nets.items():
    f(prm, x1).block_until_ready()
    t = time.perf_counter()
    for _ in range(300):
        f(prm, x1).block_until_ready()
    timing[f"{arch}_ms"] = (time.perf_counter() - t) / 300 * 1000
    timing[f"{arch}_params"] = meta["params"]

with open(OUT, "w") as fout:
    fout.write(json.dumps({"timing": timing}) + "\n")
    for r in recs:
        if r.get("rows"):
            if r["file"] not in levels_cache:
                levels_cache[r["file"]] = dict(P.parse_levels(os.path.join(LD, r["file"])))
            lv = P.Level(levels_cache[r["file"]][r["level"]])
            X = np.stack([planes(lv, row["bx"], row["rg"]) for row in r["rows"]])
            y = np.array([row["y"] for row in r["rows"]])
            st = np.array([row["st"] for row in r["rows"]])
            for arch, (f, prm, meta) in nets.items():
                sc = np.concatenate([np.asarray(f(prm, jnp.asarray(X[i:i + 512]))) for i in range(0, len(X), 512)])
                sc = sc.reshape(-1)
                for row, v in zip(r["rows"], sc):
                    row[arch] = round(float(v), 5)
                for subset in ("just_lost", "hard"):
                    mask = (st == subset) | (st == "solvable")
                    yy = y[mask]
                    r[f"auc_{subset}_{arch}"] = float(roc_auc_score(yy, sc[mask])) if len(set(yy.tolist())) > 1 else None
        fout.write(json.dumps(r) + "\n")
print(json.dumps(timing))
