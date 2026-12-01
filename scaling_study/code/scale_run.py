"""Scaling study: proof-based vs learned deadlock checks as the number of boxes grows.

For every level, build the full deadlock-pruned push map within a state budget. That gives exact
solvable/deadlocked labels and the size of the state space. If the map fits, sample
  just_lost : deadlocked states right after the losing push (what a player actually runs into)
  hard      : deadlocked states that none of the classic rules flag
  solvable  : winnable states (the negatives for AUC)
and record for each sampled state
  proof side  : classic rules (time), question ladder (smallest stuck group, groups <= min(4, boxes-1), time),
                search-to-exhaustion cost = states a rule-pruned search must expand to prove the state lost
  learned side: FAR AI DRC(3,3) value after 2 ticks, matching-distance heuristic as a score.
The small trained nets are scored afterwards by score_nets.py from the stored states (bx, rg).

usage: python3 -I scale_run.py <scripts_dir> <drc_model> <out.jsonl> <max_states> <max_seconds> <levels.txt>[:idx,..] ...
"""
import array
import importlib.util
import itertools
import json
import os
import random
import resource
import sys
import time

import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from sklearn.metrics import roc_auc_score

SD = sys.argv[1]
NSAMP = 150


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
drc = D.DRC(D.load_params(sys.argv[2]))
OUT, MAXS, MAXT = sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
bits, canon, popcount, W = P.bits, P.canon, P.popcount, P.W
COL = {k: np.array(v, np.uint8) for k, v in D.COLORS.items()}


def capped_map(lv):
    """Deadlock-pruned BFS over push states. Rule-dead states are generated but not expanded."""
    t0 = time.time()
    reg0 = lv.region(lv.player0, lv.boxes0)
    key0 = (lv.boxes0, canon(reg0))
    keys, regs, ids, cheap = [key0], [reg0], {key0: 0}, [False]
    src, dst = array.array("i"), array.array("i")
    sid = 0
    while sid < len(keys):  # FIFO order == id order, so no explicit queue is needed
        if len(keys) > MAXS or time.time() - t0 > MAXT:
            return None, len(keys), time.time() - t0
        boxes = keys[sid][0]
        if not (cheap[sid] or lv.win(boxes)):
            reg = regs[sid]
            for b in bits(boxes):
                for d in P.DIRS:
                    t = b + d
                    if (reg >> (b - d)) & 1 and (lv.floor >> t) & 1 and not (boxes >> t) & 1:
                        nb = (boxes & ~(1 << b)) | (1 << t)
                        nreg = lv.region(b, nb)
                        key = (nb, canon(nreg))
                        nid = ids.get(key)
                        if nid is None:
                            nid = len(keys)
                            ids[key] = nid
                            keys.append(key)
                            regs.append(nreg)
                            cheap.append(bool(lv.cheap_dead(nb, t)) and not lv.win(nb))
                        src.append(sid)
                        dst.append(nid)
        sid += 1
    del ids
    n = len(keys)
    src = np.frombuffer(src, np.int32).astype(np.int64)
    dst = np.frombuffer(dst, np.int32).astype(np.int64)
    win = np.fromiter((lv.win(k[0]) for k in keys), bool, count=n)
    wins = np.flatnonzero(win)
    # solvable = can reach a solved state: BFS on the reversed graph from a super-source wired to every win
    R = csr_matrix((np.ones(len(src) + len(wins)), (np.concatenate([dst, np.full(len(wins), n)]),
                                                    np.concatenate([src, wins]))), shape=(n + 1, n + 1))
    solv = np.zeros(n + 1, bool)
    solv[breadth_first_order(R, n, directed=True, return_predecessors=False)] = True
    del R
    G = csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    return dict(keys=keys, regs=regs, G=G, src=src, dst=dst, solv=solv[:n], cheap=np.array(cheap), win=win), \
        n, time.time() - t0


def exhaust_cost(G, cheap, s):
    """States a rule-pruned search must expand to prove s lost (rule-dead states are generated, not expanded)."""
    if cheap[s]:
        return 0
    order = breadth_first_order(G, s, directed=True, return_predecessors=False)
    return int((~cheap[order]).sum())


def real_prove(lv, boxes, reg):
    """Actually run the rule-pruned search to exhaustion and time it (to convert expansions into seconds)."""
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


def rgb(lv, boxes, reg):
    walls, goals = lv.walls, lv.goals
    obs = np.empty((W * W, 3), np.uint8)
    obs[:] = COL["floor"]
    for i in range(W * W):
        g, bx = (goals >> i) & 1, (boxes >> i) & 1
        if (walls >> i) & 1:
            obs[i] = COL["wall"]
        elif bx:
            obs[i] = COL["box_on_target"] if g else COL["box"]
        elif g:
            obs[i] = COL["target"]
    p = canon(reg)
    obs[p] = COL["player_on_target"] if (goals >> p) & 1 else COL["player"]
    return obs.reshape(W, W, 3)


def drc_value(obs_batch, ticks=2):
    o = jnp.asarray(obs_batch)
    carry = drc.init_carry(len(o))
    for _ in range(ticks):
        carry, _, v, _, _ = drc.step(carry, o)
    return np.asarray(v)


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) > 1 else None


# per-state DRC inference time (batch of one, after compilation)
o1 = np.zeros((1, 10, 10, 3), np.uint8)
drc_value(o1)
t = time.perf_counter()
for _ in range(50):
    drc_value(o1)
timing = {"drc_2ticks_ms": (time.perf_counter() - t) / 50 * 1000}
print(json.dumps({"timing": timing}), flush=True)

rng = random.Random(42)
fout = open(OUT, "a")
fout.write(json.dumps({"timing": timing}) + "\n")
for spec_arg in sys.argv[6:]:
    path, _, idx = spec_arg.partition(":")
    levels = P.parse_levels(path)
    if idx:
        levels = [levels[int(i)] for i in idx.split(",")]
    for name, rows in levels:
        lv = P.Level(rows)
        nbox = popcount(lv.boxes0)
        rec = dict(file=os.path.basename(path), level=name, boxes=nbox, floor=lv.nfloor)
        m, n, sec = capped_map(lv)
        rec.update(map_states=n, map_seconds=round(sec, 2), mappable=m is not None)
        if m is None:
            rec["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
            print(json.dumps(rec), flush=True)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            continue
        keys, regs, G, src, dst, solv, cheap, win = (m[k] for k in ("keys", "regs", "G", "src", "dst", "solv",
                                                                     "cheap", "win"))
        rec["n_edges"] = int(len(src))
        rec["n_solvable"] = int(solv.sum())
        rec["n_unsolvable"] = int((~solv).sum())
        rec["n_rule_dead"] = int(cheap.sum())
        K = min(4, nbox - 1)
        rec["ladder_k"] = K
        t1 = time.time()
        tables = {k: lv.solvable_table(k) for k in range(1, K + 1)}
        rec["ladder_tables_seconds"] = round(time.time() - t1, 3)
        rec["ladder_table_entries"] = sum(len(v) for v in tables.values())
        pd = LP.push_dist_tables(lv)

        jl = np.unique(dst[solv[src] & ~solv[dst]]).tolist()
        sol = np.flatnonzero(solv & ~win).tolist()
        cand = np.flatnonzero(~solv & ~cheap).tolist()
        rng.shuffle(cand)
        hard, tested = [], 0
        for s in cand:
            if len(hard) >= NSAMP:
                break
            tested += 1
            bx = keys[s][0]
            if not ((bx & lv.dead) or LP.any_freeze(lv, bx) or lv.matching_fails(bx)):
                hard.append(s)
        rec["n_just_lost"], rec["n_solvable_nonwin"], rec["n_unsolvable_not_rule_dead"] = len(jl), len(sol), len(cand)
        rec["hard_share_of_tested"] = round(len(hard) / tested, 4) if tested else None

        picks = [("just_lost", s) for s in rng.sample(jl, min(NSAMP, len(jl)))]
        picks += [("hard", s) for s in hard]
        picks += [("solvable", s) for s in rng.sample(sol, min(NSAMP, len(sol)))]
        rows_out, OB = [], []
        for stratum, s in picks:
            boxes, reg = keys[s][0], regs[s]
            cell = canon(reg)
            t2 = time.perf_counter()
            rule = bool((boxes & lv.dead) or LP.any_freeze(lv, boxes) or lv.matching_fails(boxes))
            rule_ms = (time.perf_counter() - t2) * 1000
            t2 = time.perf_counter()
            hit = 0
            bl = list(bits(boxes))
            for k in range(1, K + 1):
                for comb in itertools.combinations(bl, k):
                    if not lv.reduced_solvable(sum(1 << x for x in comb), cell, tables):
                        hit = k
                        break
                if hit:
                    break
            lad_ms = (time.perf_counter() - t2) * 1000
            ex = exhaust_cost(G, cheap, s) if not solv[s] else None
            OB.append(rgb(lv, boxes, reg))
            rows_out.append(dict(st=stratum, y=int(not solv[s]), bx=boxes, rg=reg, rule=rule,
                                 rule_ms=round(rule_ms, 4), ladder=hit, ladder_ms=round(lad_ms, 4),
                                 exhaust=ex, h=LP.h_match(pd, boxes)))
        if rows_out:
            v = np.concatenate([drc_value(np.stack(OB[i:i + 256])) for i in range(0, len(OB), 256)])
            scores = {"drc": -v, "heuristic": np.array([r["h"] for r in rows_out], float)}
            for i, r in enumerate(rows_out):
                for k, sc in scores.items():
                    r[k] = round(float(sc[i]), 5)
            y = np.array([r["y"] for r in rows_out])
            st = np.array([r["st"] for r in rows_out])
            for subset in ("just_lost", "hard"):
                mask = (st == subset) | (st == "solvable")
                for k, sc in scores.items():
                    rec[f"auc_{subset}_{k}"] = safe_auc(y[mask], sc[mask])
        # expansions -> seconds, measured on a few real proofs in this level
        cal = []
        for r in rows_out:
            if len(cal) >= 3:
                break
            if r["y"] == 1 and r["exhaust"] and 200 < r["exhaust"] < 300000:
                sec_, nexp = real_prove(lv, r["bx"], r["rg"])
                cal.append([nexp, sec_])
        rec["calibration"] = cal
        rec["sec_per_expansion"] = float(np.median([c[1] / c[0] for c in cal])) if cal else None
        rec["rows"] = rows_out
        rec["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        print(json.dumps({k: v for k, v in rec.items() if k not in ("rows", "calibration")}), flush=True)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        del m, keys, regs, G, src, dst, solv, cheap, win, tables
fout.close()
