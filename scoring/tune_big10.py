"""Scores a scoring/tune_big10.sh folder: res64 (3 seeds, fixed 10x10 cutoff) on the study's uniform sampling of the new
levels, on each `soko big` group, and on the exact-map forward walks (soko/examples/oracle.rs). Winnable groups give
false alarms, deadlocked ones catch; 95% intervals from 1,000 draws resampling levels.
usage: scoring/.venv/bin/python -I scoring/tune_big10.py <tune_big10.sh folder>
"""
import csv
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves this script's folder off the path
import positions as P  # noqa: E402
from nets import make  # noqa: E402

D = sys.argv[1]
NETS = {"res64": "results/v2-gpu/models", "res64_seed1": "results/v2-seed1/models", "res64_seed2": "results/v2-seed2/models"}
cuts = {r["detector"]: float(r["cutoff"]) for r in csv.DictReader(open("results/eval-v2-seeds/evaluation.csv"))
        if r["detector"] in NETS and r["mode"] == "fixed" and r["boxes"] == "4"}
levels = {k: (P.mask(g, "#"), P.mask(g, ".*+"), ((1 << 100) - 1) & ~P.mask(g, "#")) for k, g in P.parse_levels(f"{D}/s10/test/levels.txt").items()}


def planes(r):
    wl, gl, fl = levels[r["level"]]
    bx = int(r["boxes"], 16)
    return np.stack([P.to_bits(x) for x in (wl, gl, bx, P.region(fl, bx, int(r["player"])))]).reshape(4, 10, 10)


st = P.load(f"{D}/study", "test")
sets = {f"study {g}": (st["planes"][st["group"] == g], st["level"][st["group"] == g]) for g in ("winnable", "just_lost", "rules_miss")}
for path in (f"{D}/s10/test/positions.csv", f"{D}/oracle.csv"):
    rows = list(csv.DictReader(open(path)))
    grp, lvl, pl = np.array([r["group"] for r in rows]), np.array([r["level"] for r in rows]), np.stack([planes(r) for r in rows])
    for g in dict.fromkeys(grp):
        sets[g] = (pl[grp == g], lvl[grp == g])

flags = {k: [] for k in sets}
for name, d in NETS.items():
    model = make("res64")
    params = serialization.from_bytes(model.init(jax.random.PRNGKey(0), jnp.zeros((1, 10, 10, 4))), open(f"{d}/{name}.msgpack", "rb").read())
    f = jax.jit(lambda x: model.apply(params, x))
    cut = np.log(cuts[name]) - np.log1p(-cuts[name])  # the nets score in logits
    for k, (pl, _) in sets.items():
        flags[k].append(np.concatenate([np.asarray(f(jnp.asarray(pl[i:i + 1024].transpose(0, 2, 3, 1).astype(np.float32)))) for i in range(0, len(pl), 1024)]) > cut)

rng = np.random.default_rng(0)
for k, (pl, lv) in sets.items():
    fl, u = np.mean(flags[k], axis=0), np.unique(lv)
    idx = {x: np.where(lv == x)[0] for x in u}
    boot = [np.concatenate([fl[idx[x]] for x in rng.choice(u, len(u))]).mean() for _ in range(1000)]
    print(f"{k:16s} {len(fl):6d} positions, {len(u):3d} levels: res64 flags {100 * fl.mean():5.2f}% [{100 * np.percentile(boot, 2.5):.2f}-{100 * np.percentile(boot, 97.5):.2f}]")
