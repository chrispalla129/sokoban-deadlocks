"""Quiet-machine timing pass: time each check on the same stored states, so speed numbers are comparable.

Measures, per box count (on a spread of mappable levels):
  classic rules per state, question ladder per state (deadlocked and winnable states), ladder table build per level,
  seconds per expansion of the rule-pruned search (from real proofs run to exhaustion),
and per-state latency (batch of one) of the DRC (2 ticks) and the small nets.

usage: python3 -I timing_pass.py <scripts_dir> <drc_model> <models_dir> <levels_dir> <scale_all.jsonl> <out.json> [levels_per_boxcount]
"""
import importlib.util
import itertools
import json
import os
import random
import sys
import time
from collections import defaultdict

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

SD, DRCP, MD, LD, INP, OUT = sys.argv[1:7]
LPB = int(sys.argv[7]) if len(sys.argv) > 7 else 5


def load(name, path, argv=None):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    if argv is not None:
        old, sys.argv = sys.argv, argv
    spec.loader.exec_module(m)
    if argv is not None:
        sys.argv = old
    return m


P = load("pilot", os.path.join(SD, "pilot.py"))
LP = load("ladder_pilot", os.path.join(SD, "ladder_pilot.py"), argv=["x", os.path.join(SD, "pilot.py")])
P.Level.matching_fails = LP.matching_fails_general
D = load("drc", os.path.join(SD, "drc.py"))
N = load("nets", os.path.join(SD, "nets.py"))
bits, canon, W = P.bits, P.canon, P.W


def real_prove(lv, boxes, reg):
    t0 = time.perf_counter()
    seen = {(boxes, canon(reg))}
    frontier = [(boxes, reg)]
    n = 0
    while frontier:
        nxt = []
        for bx, rg in frontier:
            n += 1
            for b in bits(bx):
                for d in P.DIRS:
                    t = b + d
                    if (rg >> (b - d)) & 1 and (lv.floor >> t) & 1 and not (bx >> t) & 1:
                        nb = (bx & ~(1 << b)) | (1 << t)
                        if lv.win(nb):
                            raise RuntimeError("found a solution: state was not deadlocked")
                        nreg = lv.region(b, nb)
                        key = (nb, canon(nreg))
                        if key in seen:
                            continue
                        seen.add(key)
                        if lv.cheap_dead(nb, t):
                            continue
                        nxt.append((nb, nreg))
        frontier = nxt
    return time.perf_counter() - t0, n


def ladder(lv, boxes, cell, tables, K):
    bl = list(bits(boxes))
    for k in range(1, K + 1):
        for comb in itertools.combinations(bl, k):
            if not lv.reduced_solvable(sum(1 << x for x in comb), cell, tables):
                return k
    return 0


def best_of(f, reps=5):
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best * 1000


recs = [json.loads(l) for l in open(INP)]
recs = [r for r in recs if "timing" not in r and r.get("rows")]
by_b = defaultdict(list)
for r in recs:
    by_b[r["boxes"]].append(r)
cache = {}
rng = random.Random(7)
out = {"per_boxes": {}, "latency_ms": {}}
for b in sorted(by_b):
    rs = sorted(by_b[b], key=lambda r: r["map_states"])
    pick = [rs[i] for i in sorted({round(j * (len(rs) - 1) / max(1, LPB - 1)) for j in range(LPB)})]
    acc = defaultdict(list)
    for r in pick:
        if r["file"] not in cache:
            cache[r["file"]] = dict(P.parse_levels(os.path.join(LD, r["file"])))
        lv = P.Level(cache[r["file"]][r["level"]])
        K = r["ladder_k"]
        t = time.perf_counter()
        tables = {k: lv.solvable_table(k) for k in range(1, K + 1)}
        acc["ladder_tables_s"].append(time.perf_counter() - t)
        dead = [x for x in r["rows"] if x["y"] == 1]
        win = [x for x in r["rows"] if x["y"] == 0]
        for x in rng.sample(dead, min(20, len(dead))) + rng.sample(win, min(20, len(win))):
            bx, cell = x["bx"], canon(x["rg"])
            tag = "dead" if x["y"] else "winnable"
            acc[f"rule_ms_{tag}"].append(best_of(lambda: bool((bx & lv.dead) or LP.any_freeze(lv, bx)
                                                                or lv.matching_fails(bx))))
            acc[f"ladder_ms_{tag}"].append(best_of(lambda: ladder(lv, bx, cell, tables, K)))
        cal = [x for x in dead if x["exhaust"] and 200 < x["exhaust"] < 300000]
        for x in rng.sample(cal, min(4, len(cal))):
            sec, n = real_prove(lv, x["bx"], x["rg"])
            acc["expansion_count_mismatch"].append(int(n != x["exhaust"]))
            acc["sec_per_expansion"].append(sec / n)
    summ = {"levels_timed": len(pick)}
    for k, v in acc.items():
        summ[f"{k}_median"] = float(np.median(v))
        summ[f"{k}_p90"] = float(np.percentile(v, 90))
        summ[f"{k}_n"] = len(v)
    out["per_boxes"][str(b)] = summ
    print(b, json.dumps(summ), flush=True)

# learned checks: per-state latency at batch size one (median of timed calls, after compilation)
drc_params = D.load_params(DRCP)
drc = D.DRC(drc_params)
o1 = jnp.zeros((1, W, W, 3), jnp.uint8)


def drc_once(ticks=2):
    carry = drc.init_carry(1)
    for _ in range(ticks):
        carry, _, v, _, _ = drc.step(carry, o1)
    return np.asarray(v)


drc_once()
ts = []
for _ in range(100):
    t = time.perf_counter()
    drc_once()
    ts.append(time.perf_counter() - t)
out["latency_ms"]["drc_2ticks"] = float(np.median(ts) * 1000)
x1 = jnp.zeros((1, W, W, 4))
for arch in ("tied32", "cnn32"):
    m = N.make(arch)
    tmpl = m.init(jax.random.PRNGKey(0), x1)
    prm = serialization.from_bytes(tmpl, open(os.path.join(MD, f"{arch}.msgpack"), "rb").read())
    f = jax.jit(lambda p, x, m=m: jax.nn.sigmoid(m.apply(p, x)))
    f(prm, x1).block_until_ready()
    ts = []
    for _ in range(300):
        t = time.perf_counter()
        f(prm, x1).block_until_ready()
        ts.append(time.perf_counter() - t)
    out["latency_ms"][arch] = float(np.median(ts) * 1000)
out["latency_ms"]["drc_params"] = int(sum(np.size(a) for a in jax.tree_util.tree_leaves(drc_params)))
print(json.dumps(out["latency_ms"]))
json.dump(out, open(OUT, "w"), indent=1)
