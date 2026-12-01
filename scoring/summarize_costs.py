"""One table of what each deadlock check costs, from the timings in <costs_dir> (soko cost, time_nets.py).

Proof checks, per box count on test positions (one thread, idle machine):
  rules, ladder: time per position, median and 90th percentile, over every position
  ladder tables: one-time build per level, median and max
  search: time to prove a deadlocked position lost (run to the end), median / p90 / max, and ns per state
Learned checks: time per position at batch 1 (latency) and at the largest batch (throughput), CPU and GPU.

usage: .venv/bin/python -I summarize_costs.py <data_dir> <costs_dir>
"""
import csv
import os
import sys

import numpy as np

DATA, COSTS = sys.argv[1:3]
boxes_of = {r["id"]: int(r["boxes"]) for r in csv.DictReader(open(f"{DATA}/manifest.csv")) if r["status"] == "kept"}
pos = list(csv.DictReader(open(f"{DATA}/test/positions.csv")))
cost = list(csv.DictReader(open(f"{COSTS}/test_proof_costs.csv")))
assert len(pos) == len(cost)
b = np.array([boxes_of[p["level"]] for p in pos])
num = lambda k: np.array([float(c[k]) if c[k] else np.nan for c in cost])
rules, ladder, search, exp = num("rules_ns"), num("ladder_ns"), num("search_ns"), num("expansions")
tabs = list(csv.DictReader(open(f"{COSTS}/test_ladder_tables.csv")))
tb, tns = np.array([int(t["boxes"]) for t in tabs]), np.array([float(t["table_ns"]) for t in tabs])


def us(x):
    return f"{x / 1e3:.2f}" if x < 1e5 else f"{x / 1e3:.0f}"


def ms(x):
    return f"{x / 1e6:.2f}" if x < 1e8 else f"{x / 1e6:.0f}"


print(open(f"{COSTS}/machine.txt").read().strip().replace("Model name:", "CPU:").replace("  ", ""))
print("\nproof checks on test (one thread)")
print(f"{'boxes':>5} {'rules us (p90)':>16} {'ladder us (p90)':>17} {'ladder tables ms (max)':>24} {'search ms: median / p90 / max':>32} {'ns/state':>9}")
for n in sorted(set(b)):
    m, d = b == n, (b == n) & ~np.isnan(search)
    s = search[d]
    print(f"{n:>5} {us(np.median(rules[m])):>8} ({us(np.percentile(rules[m], 90))}) {us(np.median(ladder[m])):>8} ({us(np.percentile(ladder[m], 90))})"
          f" {ms(np.median(tns[tb == n])):>14} ({ms(tns[tb == n].max())}) {ms(np.median(s)):>14} / {ms(np.percentile(s, 90))} / {ms(s.max())}"
          f" {s.sum() / exp[d].sum():9.0f}")

print("\nlearned checks: us per position at batch 1 (latency) / at the largest batch (throughput)")
nets = {}
for dev in ("gpu", "cpu"):
    path = f"{COSTS}/net_costs_{dev}.csv"
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            nets.setdefault(r["model"], {}).setdefault(dev, {})[int(r["batch"])] = float(r["us_per_position"])
            nets[r["model"]]["params"] = r["params"]
print(f"{'model':14} {'params':>9} {'GPU: batch 1 / largest':>24} {'CPU: batch 1 / largest':>24}")
for name, d in nets.items():
    cell = lambda dev: f"{d[dev][1]:.0f} / {d[dev][max(d[dev])]:.2f} (b{max(d[dev])})" if dev in d else "-"
    print(f"{name:14} {d['params']:>9} {cell('gpu'):>24} {cell('cpu'):>24}")
