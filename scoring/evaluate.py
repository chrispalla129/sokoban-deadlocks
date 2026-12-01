"""Final evaluation of the deadlock detectors on TEST, with alarm cutoffs fixed on VAL beforehand.

Learned detectors output a score (higher = more likely deadlocked). Each gets a cutoff chosen on val so that
at most 1% of val's winnable positions score above it (the old study's rule), two ways:
  fixed    one cutoff from the 4-box val levels, used unchanged at every box count (does an alarm transfer?)
  per_box  a cutoff from the val levels with the same box count (the box count is known when checking a level)
Proof-based checks flag only deadlocks they prove, so they never raise a false alarm (asserted):
  rules          the quick board rules (positions.csv)
  ladder         some group of up to min(4, boxes-1) boxes is unsolvable on its own (proofs.csv, `soko prove`)
  rules+ladder   either
  search<=N      a rule-pruned search proves it lost within N expanded states (proofs.csv expansions)
Hybrids ladder+<net>: rules+ladder first, and the net decides only what they leave open. The proof part never
flags a solvable position, so a hybrid's false alarms and cutoff are exactly its net's; it catches the union.
Seed means <det>_seedmean: a net also trained with other seeds (<arch>_seed<N>) gets each metric averaged over
its seeds, with intervals from the per-draw average (the draws are shared, so they cover the level sampling).

Test metrics per box count, pooled over that box count's levels:
  fa_winnable, fa_last_winnable, fa_as_played   share of solvable positions flagged: random winnable ones,
                                                ones a push before a deadlock, ones reached in play-throughs
  fa_worst_level                                highest single-level fa_winnable
  catch_just_lost, catch_rules_miss, catch_as_played   share of deadlocked positions flagged
  auc_median                                    median over levels of AUC, just_lost vs winnable
_lo/_hi: 95% intervals from BOOT draws that resample val levels (so the cutoff moves too) and test levels.

Writes <out>/evaluation.csv and <out>/costs.csv (proof costs on test: search expansions, measured times),
and prints a summary.
usage: .venv/bin/python -I evaluate.py <data_dir> <out_dir> <results_dir>:<col>[,<col>...] ...
"""
import csv
import glob
import os
import re
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

DATA, OUT = sys.argv[1:3]
SPECS = [(d, c.split(",")) for d, c in (a.rsplit(":", 1) for a in sys.argv[3:])]
LEARNED = [c for _, cols in SPECS for c in cols]
HYBRIDS = [f"ladder+{c}" for c in LEARNED]
MAX_FA, BOOT = 0.01, 1000
SEARCH_BUDGETS = (100, 1_000, 10_000, 100_000)
SOLVABLE = ("winnable", "last_winnable", "as_played")
DEAD = ("just_lost", "rules_miss", "as_played")
boxes_of = {r["id"]: int(r["boxes"]) for r in csv.DictReader(open(f"{DATA}/manifest.csv")) if r["status"] == "kept"}


def load(split):
    rows = list(csv.DictReader(open(f"{DATA}/{split}/positions.csv")))
    pos = dict(level=np.array([r["level"] for r in rows]), group=np.array([r["group"] for r in rows]),
               y=np.array([r["deadlocked"] == "1" for r in rows]), rules=np.array([r["rules"] == "1" for r in rows]))
    assert not (pos["rules"] & ~pos["y"]).any(), f"{split}: the rules flagged a solvable position"
    scores = {}
    for d, cols in SPECS:
        found = {}
        for path in glob.glob(f"{d}/{split}/*.csv"):
            f = list(csv.DictReader(open(path)))
            found.update({c: np.array([float(r[c]) for r in f]) for c in cols if c in f[0]})
        for c in cols:
            assert c in found and len(found[c]) == len(rows), f"{d}/{split}: no column {c} with {len(rows)} rows"
            scores[c] = found[c]
    pr = list(csv.DictReader(open(f"{DATA}/{split}/proofs.csv")))
    assert len(pr) == len(rows), f"{split}/proofs.csv has {len(pr)} rows, positions.csv {len(rows)}"
    num = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in pr])
    pos.update(ladder=num("ladder"), expansions=num("expansions"), ladder_ns=num("ladder_ns"), rules_ns=num("rules_ns"), search_ns=num("search_ns"))
    proofs = {"rules": pos["rules"], "ladder": pos["ladder"] > 0, "rules+ladder": pos["rules"] | (pos["ladder"] > 0)}
    proofs.update({f"search<={b}": pos["expansions"] <= b for b in SEARCH_BUDGETS})  # blank (solvable) compares False
    for k, flag in proofs.items():
        assert not (flag & ~pos["y"]).any(), f"{split}: proof {k} flagged a solvable position"
        scores[k] = flag.astype(float)  # flagged scores 1, above the proofs' cutoff of 0.5
    for c in LEARNED:
        scores[f"ladder+{c}"] = np.where(proofs["rules+ladder"], 1e9, scores[c])  # proved: above any cutoff
    return pos, scores, list(proofs)


def by_level(pos, s, levels):
    """{level: {name: scores}} for the solvable groups (key 'S:<group>') and deadlocked groups ('D:<group>')."""
    out = {}
    for lv in levels:
        m = pos["level"] == lv
        out[lv] = {**{f"S:{g}": s[m & (pos["group"] == g) & ~pos["y"]] for g in SOLVABLE},
                   **{f"D:{g}": s[m & (pos["group"] == g) & pos["y"]] for g in DEAD}}
    return out


def cutoff(per, levels):
    neg = np.concatenate([per[lv]["S:winnable"] for lv in levels])
    return np.sort(neg)[int(np.ceil((1 - MAX_FA) * len(neg))) - 1]  # flag only scores strictly above this


def rates(per, levels, thr):
    r = {}
    for k in ("S:winnable", "S:last_winnable", "S:as_played", "D:just_lost", "D:rules_miss", "D:as_played"):
        v = np.concatenate([per[lv][k] for lv in levels])
        r[("fa_" if k[0] == "S" else "catch_") + k[2:]] = float((v > thr).mean()) if len(v) else float("nan")
    return r


(vp, vs, PROOFS), (tp, ts, _) = load("val"), load("test")
vb, tb = np.array([boxes_of[l] for l in vp["level"]]), np.array([boxes_of[l] for l in tp["level"]])
BOXES = sorted(set(tb))
v_levels = {b: np.unique(vp["level"][vb == b]) for b in BOXES}
t_levels = {b: np.unique(tp["level"][tb == b]) for b in BOXES}
rng = np.random.default_rng(0)
draws = [({b: rng.choice(v_levels[b], len(v_levels[b])) for b in BOXES},
          {b: rng.choice(t_levels[b], len(t_levels[b])) for b in BOXES}) for _ in range(BOOT)]  # shared by every detector
CI = ("fa_winnable", "catch_just_lost", "catch_rules_miss", "catch_as_played")
out, boots = [], {}
for det in PROOFS + LEARNED + HYBRIDS:
    vper = by_level(vp, vs[det], np.unique(vp["level"]))
    tper = by_level(tp, ts[det], np.unique(tp["level"]))
    for mode in (("proof",) if det in PROOFS else ("fixed", "per_box")):
        for b in BOXES:
            cut_levels = (lambda d: d[4]) if mode == "fixed" else (lambda d: d[b])
            thr = 0.5 if mode == "proof" else cutoff(vper, cut_levels(v_levels))
            row = dict(boxes=b, detector=det, mode=mode, cutoff=thr, **rates(tper, t_levels[b], thr))
            full = [lv for lv in t_levels[b] if len(tper[lv]["S:winnable"]) and len(tper[lv]["D:just_lost"])]
            row["fa_worst_level"] = max(float((tper[lv]["S:winnable"] > thr).mean()) for lv in full)
            row["auc_median"] = float(np.median([roc_auc_score(np.r_[np.ones(len(tper[lv]["D:just_lost"])), np.zeros(len(tper[lv]["S:winnable"]))],
                                                               np.r_[tper[lv]["D:just_lost"], tper[lv]["S:winnable"]]) for lv in full]))
            boot = np.array([[rates(tper, dt[b], 0.5 if mode == "proof" else cutoff(vper, cut_levels(dv)))[k] for k in CI] for dv, dt in draws])
            boots[(det, mode, b)] = boot
            for k, lo, hi in zip(CI, *np.nanpercentile(boot, [2.5, 97.5], axis=0)):
                row[f"{k}_lo"], row[f"{k}_hi"] = float(lo), float(hi)
            row.update(test_levels=len(t_levels[b]), val_levels_for_cutoff=len(cut_levels(v_levels)) if mode != "proof" else 0)
            out.append(row)
    print(f"{det} done", file=sys.stderr, flush=True)

for det in LEARNED + HYBRIDS:
    group = [d for d in LEARNED + HYBRIDS if re.sub(r"_seed\d+", "", d) == det]
    if len(group) < 2:
        continue
    for mode in ("fixed", "per_box"):
        for b in BOXES:
            rs = [next(r for r in out if r["detector"] == d and r["mode"] == mode and r["boxes"] == b) for d in group]
            row = {k: float(np.mean([r[k] for r in rs])) if isinstance(v, float) else v for k, v in rs[0].items()}
            row.update(detector=f"{det}_seedmean", cutoff=float("nan"))
            mean_boot = np.mean([boots[(d, mode, b)] for d in group], axis=0)
            for k, lo, hi in zip(CI, *np.nanpercentile(mean_boot, [2.5, 97.5], axis=0)):
                row[f"{k}_lo"], row[f"{k}_hi"] = float(lo), float(hi)
            out.append(row)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "evaluation.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in out])


def pct(r, k):
    ci = f" [{100 * r[k + '_lo']:.1f}-{100 * r[k + '_hi']:.1f}]" if f"{k}_lo" in r else ""
    return f"{100 * r[k]:5.1f}%{ci}"


for mode in ("fixed", "per_box"):
    print(f"\n== cutoff: {mode} {'(set on 4-box val, used at every box count)' if mode == 'fixed' else '(set on val levels of the same box count)'}")
    print(f"{'boxes':>5} {'detector':18s} {'false alarms (winnable)':>24s} {'worst level':>11s} {'catch just_lost':>22s} {'catch rules_miss':>22s} {'catch as_played':>22s}")
    for b in BOXES:
        for r in out:
            if r["boxes"] == b and r["mode"] in (mode, "proof"):
                print(f"{b:>5} {r['detector']:18s} {pct(r, 'fa_winnable'):>24s} {100 * r['fa_worst_level']:10.1f}% {pct(r, 'catch_just_lost'):>22s} "
                      f"{pct(r, 'catch_rules_miss'):>22s} {pct(r, 'catch_as_played'):>22s}")

# proof costs on test, per box count: how much search a proof takes, and measured times (soko prove,
# timed in-thread while the other threads were busy, so read them as rough)
costs = []
for b in BOXES:
    m = tb == b
    q = lambda v: (float(np.median(v)), float(np.percentile(v, 90)), float(v.max())) if len(v) else (np.nan,) * 3
    jl, rm = tp["expansions"][m & (tp["group"] == "just_lost")], tp["expansions"][m & (tp["group"] == "rules_miss")]
    timed = m & ~np.isnan(tp["search_ns"])
    ns_exp = float(np.median(tp["search_ns"][timed] / tp["expansions"][timed])) if timed.any() else np.nan
    row = dict(boxes=b, **{f"just_lost_expansions_{k}": v for k, v in zip(("median", "p90", "max"), q(jl))},
               **{f"rules_miss_expansions_{k}": v for k, v in zip(("median", "p90", "max"), q(rm))},
               rules_us_median=float(np.median(tp["rules_ns"][m])) / 1e3, ladder_us_median=float(np.median(tp["ladder_ns"][m])) / 1e3,
               ladder_us_p90=float(np.percentile(tp["ladder_ns"][m], 90)) / 1e3, search_ns_per_expansion=ns_exp, searches_timed=int(timed.sum()),
               as_played_proved=float((tp["rules"] | (tp["ladder"] > 0))[m & (tp["group"] == "as_played")].mean()))  # a hybrid skips its net there
    costs.append(row)
with open(os.path.join(OUT, "costs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(costs[0]))
    w.writeheader()
    w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in costs])
print("\n== proof costs on test (expansions: median / p90 / max; times measured under load)")
print(f"{'boxes':>5} {'search, just_lost':>26s} {'search, rules_miss':>26s} {'ns/expansion':>13s} {'rules us':>9s} {'ladder us (p90)':>16s} {'as_played proved':>17s}")
for r in costs:
    e = lambda g: f"{r[g + '_expansions_median']:.0f} / {r[g + '_expansions_p90']:.0f} / {r[g + '_expansions_max']:.0f}"
    print(f"{r['boxes']:>5} {e('just_lost'):>26s} {e('rules_miss'):>26s} {r['search_ns_per_expansion']:13.0f} {r['rules_us_median']:9.2f} "
          f"{r['ladder_us_median']:8.1f} ({r['ladder_us_p90']:.1f}) {100 * r['as_played_proved']:16.1f}%")
