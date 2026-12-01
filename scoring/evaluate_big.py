"""The 10x10-trained detectors on big boards: `soko big` levels (10x10, 25x25, 50x50) labeled by certificates.

The small nets are fully convolutional with a pooled head, so their weights run unchanged at any board size.
Each net scores every val and test position of <big_dir>/s<N>; alarms use cutoffs that flag at most 1% of
winnable positions (evaluate.py's rule), two ways:
  fixed     the net's fixed cutoff from the 10x10 study (4-box val), read from evaluate.py's evaluation.csv
  per_size  from this size's val winnable positions
Test metrics per size: fa_winnable, fa_walk, fa_last_winnable (share of certified winnable positions flagged),
catch_just_lost, catch_rules_miss (share of proved deadlocks flagged), flag_unknown (share of unlabeled pushes
flagged, not graded), fa_worst_level, auc_median (per level, just_lost vs winnable), score_*_median (logits), us_per_position (scoring
the test split on this machine, batches of BATCH). 95% intervals from BOOT draws resampling test levels and,
for per_size, val levels. Seed means (<det>_seedmean) as in evaluate.py.

Also writes proofs.csv: per size, where the labels came from and what the proofs cost (soko big's columns).
usage: .venv/bin/python -I evaluate_big.py <big_dir> <out_dir> <evaluation.csv>[,...] <models_dir>:<name>[,<name>...] ...
"""
import csv
import os
import re
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves this script's folder off the path
from nets import make  # noqa: E402

BIG, OUT, CUTS = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
SPECS = [(d, n.split(",")) for d, n in (a.rsplit(":", 1) for a in sys.argv[4:])]
NAMES = [n for _, ns in SPECS for n in ns]
MAX_FA, BOOT, BATCH = 0.01, 1000, 256
SIZES = sorted(int(d[1:]) for d in os.listdir(BIG) if re.fullmatch(r"s\d+", d))
RATES = {"fa_winnable": "winnable", "fa_pulled": "pulled", "fa_walk": "walk", "fa_last_winnable": "last_winnable",
         "catch_just_lost": "just_lost", "catch_rules_miss": "rules_miss", "flag_unknown": "unknown"}
CI = ("fa_winnable", "catch_just_lost", "catch_rules_miss")

with np.errstate(divide="ignore"):  # nets score in logits (no ties at a saturated 1.0), so the probability cutoffs convert
    fixed = {r["detector"]: float(np.log(float(r["cutoff"])) - np.log1p(-float(r["cutoff"]))) for p in CUTS for r in csv.DictReader(open(p))
             if r["mode"] == "fixed" and r["boxes"] == "4" and r["detector"] in NAMES}
assert set(NAMES) <= set(fixed), f"no fixed 10x10 cutoff for {set(NAMES) - set(fixed)}"


def to_bits(m, cells):
    return np.unpackbits(np.frombuffer(m.to_bytes((cells + 7) // 8, "little"), np.uint8), bitorder="little")[:cells]


def region(floor, boxes, start, n):
    free, reg = floor & ~boxes, 1 << start
    while True:
        nxt = reg | (((reg << 1) | (reg >> 1) | (reg << n) | (reg >> n)) & free)
        if nxt == reg:
            return reg
        reg = nxt


def load(n, split):
    d, cells = f"{BIG}/s{n}/{split}", n * n
    levels, name = {}, None
    for line in open(f"{d}/levels.txt"):
        if line.startswith(";"):
            name, levels[line[1:].strip()] = line[1:].strip(), []
        elif line.startswith("#"):
            levels[name].append(line.rstrip("\n"))
    mask = lambda g, chars: sum(1 << (r * n + c) for r, row in enumerate(g) for c, ch in enumerate(row) if ch in chars)
    lv = {k: (mask(g, "#"), mask(g, ".*+"), ((1 << cells) - 1) & ~mask(g, "#")) for k, g in levels.items()}
    rows = list(csv.DictReader(open(f"{d}/positions.csv")))
    planes = np.empty((len(rows), 4, cells), np.uint8)
    for i, r in enumerate(rows):
        walls, goals, floor = lv[r["level"]]
        bx = int(r["boxes"], 16)
        for ch, m in enumerate((walls, goals, bx, region(floor, bx, int(r["player"]), n))):
            planes[i, ch] = to_bits(m, cells)
    col = lambda k, f=str: np.array([f(r[k]) for r in rows])
    num = lambda k: col(k, lambda v: float(v) if v else np.nan)
    return dict(level=col("level"), group=col("group"), rules=col("rules") == "1", ladder=num("ladder"),
                ladder_ns=num("ladder_ns"), search=num("search"), search_ns=num("search_ns"),
                planes=planes.reshape(-1, 4, n, n).transpose(0, 2, 3, 1))


def scorer(models_dir, name):
    model = make(re.sub(r"(_b\d+)?(_seed\d+)?$", "", name))
    params = serialization.from_bytes(model.init(jax.random.PRNGKey(0), jnp.zeros((1, 10, 10, 4))),
                                      open(f"{models_dir}/{name}.msgpack", "rb").read())
    logit = jax.jit(lambda x: model.apply(params, x))
    return lambda X: np.concatenate([np.asarray(logit(jnp.asarray(X[i:i + BATCH], jnp.float32))) for i in range(0, len(X), BATCH)])


def cutoff(neg):
    return np.sort(neg)[int(np.ceil((1 - MAX_FA) * len(neg))) - 1]  # flag only scores strictly above this


def per_level(P, s):
    return {lv: {g: s[(P["level"] == lv) & (P["group"] == g)] for g in RATES.values()} for lv in np.unique(P["level"])}


def rates(per, levels, thr):
    return {k: float((v > thr).mean()) if len(v := np.concatenate([per[lv][g] for lv in levels])) else np.nan for k, g in RATES.items()}


scorers = {n: scorer(d, n) for d, ns in SPECS for n in ns}
out, boots, proofs = [], {}, []
for n in SIZES:
    V, T = load(n, "val"), load(n, "test")
    vlev, tlev = np.unique(V["level"]), np.unique(T["level"])
    rng = np.random.default_rng(n)  # per size, so a run over some sizes matches a run over all
    draws = [(rng.choice(vlev, len(vlev)), rng.choice(tlev, len(tlev))) for _ in range(BOOT)]  # shared by every net
    for name in NAMES:
        vs = scorers[name](V["planes"])
        t0 = time.perf_counter()
        ts = scorers[name](T["planes"])
        us = (time.perf_counter() - t0) / len(ts) * 1e6
        vper, tper = per_level(V, vs), per_level(T, ts)
        for mode in ("fixed", "per_size"):
            thr = fixed[name] if mode == "fixed" else cutoff(np.concatenate([vper[lv]["winnable"] for lv in vlev]))
            row = dict(size=n, detector=name, mode=mode, cutoff=float(thr), **rates(tper, tlev, thr))
            full = [lv for lv in tlev if len(tper[lv]["winnable"]) and len(tper[lv]["just_lost"])]
            row["fa_worst_level"] = max(float((tper[lv]["winnable"] > thr).mean()) for lv in full)
            row["auc_median"] = float(np.median([roc_auc_score(np.r_[np.ones(len(tper[lv]["just_lost"])), np.zeros(len(tper[lv]["winnable"]))],
                                                               np.r_[tper[lv]["just_lost"], tper[lv]["winnable"]]) for lv in full]))
            boot = np.array([[rates(tper, dt, thr if mode == "fixed" else cutoff(np.concatenate([vper[lv]["winnable"] for lv in dv])))[k]
                              for k in CI] for dv, dt in draws])
            boots[(name, mode, n)] = boot
            for k, lo, hi in zip(CI, *np.nanpercentile(boot, [2.5, 97.5], axis=0)):
                row[f"{k}_lo"], row[f"{k}_hi"] = float(lo), float(hi)
            row.update(score_winnable_median=float(np.median(ts[T["group"] == "winnable"])), score_just_lost_median=float(np.median(ts[T["group"] == "just_lost"])),
                       us_per_position=us, test_levels=len(tlev), test_positions=len(ts))
            out.append(row)
        print(f"{n}x{n} {name} done ({us:.0f} us/position)", file=sys.stderr, flush=True)

    L = list(csv.DictReader(open(f"{BIG}/s{n}/test/levels.csv")))
    lc = lambda k: np.array([float(r[k]) for r in L])
    succ = {k: lc(f"succ_{k}").sum() for k in ("winnable", "rules", "ladder", "unknown")}
    jl, rm, searched = T["group"] == "just_lost", T["group"] == "rules_miss", ~np.isnan(T["search"])
    proofs.append(dict(size=n, boxes=int(lc("boxes")[0]), floor_median=float(np.median(lc("floor"))),
                       solution_pushes_median=float(np.median(lc("solution_pushes"))), ladder_k=int(lc("ladder_k").min()),
                       ladder_table_states_median=float(np.median(lc("ladder_states"))), ladder_table_ms_median=float(np.median(lc("ladder_ms"))),
                       **{f"pushes_off_path_{k}": v / sum(succ.values()) for k, v in succ.items()},
                       just_lost_by_rules=float(T["rules"][jl].mean()), ladder_us_median=float(np.nanmedian(T["ladder_ns"][jl | rm])) / 1e3,
                       searched=int(searched.sum()), search_proved=int((T["search"][searched] >= 0).sum()),
                       search_s_median=float(np.median(T["search_ns"][searched])) / 1e9 if searched.any() else np.nan))

for det in NAMES:
    group = [d for d in NAMES if re.sub(r"_seed\d+", "", d) == det]
    if len(group) < 2:
        continue
    for mode in ("fixed", "per_size"):
        for n in SIZES:
            rs = [next(r for r in out if r["detector"] == d and r["mode"] == mode and r["size"] == n) for d in group]
            row = {k: float(np.mean([r[k] for r in rs])) if isinstance(v, float) else v for k, v in rs[0].items()}
            row.update(detector=f"{det}_seedmean", cutoff=float("nan"))
            for k, lo, hi in zip(CI, *np.nanpercentile(np.mean([boots[(d, mode, n)] for d in group], axis=0), [2.5, 97.5], axis=0)):
                row[f"{k}_lo"], row[f"{k}_hi"] = float(lo), float(hi)
            out.append(row)

os.makedirs(OUT, exist_ok=True)
for fname, rows in (("evaluation.csv", out), ("proofs.csv", proofs)):
    with open(os.path.join(OUT, fname), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])

pct = lambda r, k: f"{100 * r[k]:5.1f}%" + (f" [{100 * r[k + '_lo']:.1f}-{100 * r[k + '_hi']:.1f}]" if f"{k}_lo" in r else "")
for mode in ("fixed", "per_size"):
    print(f"\n== cutoff: {mode}")
    print(f"{'size':>5} {'detector':22s} {'fa winnable':>20s} {'fa walk':>7s} {'worst':>6s} {'catch just_lost':>22s} {'catch rules_miss':>22s} {'unknown':>8s} {'AUC':>6s} {'us/pos':>7s}")
    for r in out:
        if r["mode"] == mode:
            print(f"{r['size']:>5} {r['detector']:22s} {pct(r, 'fa_winnable'):>20s} {100 * r['fa_walk']:6.1f}% {100 * r['fa_worst_level']:5.1f}% "
                  f"{pct(r, 'catch_just_lost'):>22s} {pct(r, 'catch_rules_miss'):>22s} {100 * r['flag_unknown']:7.1f}% {r['auc_median']:6.4f} {r['us_per_position']:7.0f}")
print("\n== labels and proofs on test")
for p in proofs:
    print(", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in p.items()))
