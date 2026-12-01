"""Can a few yes/no questions prove a state unsolvable without enumerating the level?

Sound "subset ladder": Q_k = "is some group of k boxes unsolvable on its own?"
(answered from small per-level tables built backward from the goals).
Also records the classic cheap rules and generic features for a learned tree.

usage: python3 -I ladder_pilot.py <pilot.py> <out.json> <K> <levels.txt> [comma-separated indices]
"""
import importlib.util
import itertools
import json
import random
import sys
import time
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

spec = importlib.util.spec_from_file_location("pilot", sys.argv[1])
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
W, DIRS, bits, canon, popcount = P.W, P.DIRS, P.bits, P.canon, P.popcount
BIG = 10 ** 6


def matching_fails_general(self, boxes):
    bl = list(bits(boxes))
    match = {}

    def try_assign(i, seen):
        for g in self.reach_goals[bl[i]]:
            if g in seen:
                continue
            seen.add(g)
            if g not in match or try_assign(match[g], seen):
                match[g] = i
                return True
        return False

    return not all(try_assign(i, set()) for i in range(len(bl)))


P.Level.matching_fails = matching_fails_general


def push_dist_tables(lv):
    pd = []
    for g in lv.goal_list:
        dist = {g: 0}
        dq = deque([g])
        while dq:
            x = dq.popleft()
            for d in DIRS:
                y = x + d
                if (lv.floor >> y) & 1 and (lv.floor >> (y + d)) & 1 and y not in dist:
                    dist[y] = dist[x] + 1
                    dq.append(y)
        pd.append(dist)
    return pd


def h_match(pd, boxes):
    bl = list(bits(boxes))
    M = np.full((len(bl), len(pd)), BIG, dtype=np.int64)
    for i, b in enumerate(bl):
        for j, dist in enumerate(pd):
            v = dist.get(b)
            if v is not None:
                M[i, j] = v
    r, c = linear_sum_assignment(M)
    return int(min(M[r, c].sum(), 999))


def any_freeze(lv, boxes):
    return any(lv.freeze_at(boxes, b) for b in bits(boxes))


def features(lv, pd, boxes, reg):
    blocked = lv.walls | boxes
    on_goal = popcount(boxes & lv.goals)
    wall_adj = two_axis = zero_push = 0
    adj_pairs = 0
    pushes = 0
    for b in bits(boxes):
        off = not (lv.goals >> b) & 1
        nwall = sum(1 for d in DIRS if (lv.walls >> (b + d)) & 1)
        horiz = ((blocked >> (b - 1)) & 1) or ((blocked >> (b + 1)) & 1)
        vert = ((blocked >> (b - W)) & 1) or ((blocked >> (b + W)) & 1)
        if off and nwall:
            wall_adj += 1
        if off and horiz and vert:
            two_axis += 1
        m = lv.push_mask(boxes, reg, b)
        pushes += bin(m).count("1")
        if m == 0:
            zero_push += 1
        for d in (1, W):
            if (boxes >> (b + d)) & 1:
                adj_pairs += 1
    return dict(on_goal=on_goal, offgoal_wall_adjacent=wall_adj, offgoal_blocked_both_axes=two_axis,
                boxes_cannot_be_pushed=zero_push, adjacent_box_pairs=adj_pairs, legal_pushes=pushes,
                player_area_frac=round(popcount(reg) / lv.nfloor, 3), h_matching=h_match(pd, boxes),
                dead_square=int(bool(boxes & lv.dead)), freeze_2x2=int(any_freeze(lv, boxes)),
                matching_fails=int(lv.matching_fails(boxes)))


def smallest_dead_subset(lv, boxes, cell, tables, K):
    bl = list(bits(boxes))
    for k in range(1, min(K, len(bl) - 1) + 1):
        for comb in itertools.combinations(bl, k):
            S = sum(1 << x for x in comb)
            if not lv.reduced_solvable(S, cell, tables):
                return k
    return 0


def main():
    out, K, path = sys.argv[2], int(sys.argv[3]), sys.argv[4]
    levels = P.parse_levels(path)
    if len(sys.argv) > 5:
        levels = [levels[int(i)] for i in sys.argv[5].split(",")]
    rng = random.Random(5)
    results = []
    for name, rows in levels:
        lv = P.Level(rows)
        pd = push_dist_tables(lv)
        t0 = time.time()
        n = lv.enumerate()  # deadlock-pruned full map with exact labels
        t_map = time.time() - t0
        t1 = time.time()
        tables = {k: lv.solvable_table(k) for k in range(1, K + 1)}
        t_tab = time.time() - t1
        tab_sizes = {k: len(v) for k, v in tables.items()}
        keys, regs, edges, solv, cheap = lv.keys, lv.regs, lv.edges, lv.solv, lv.cheapdead
        just_lost = sorted({nid for s in range(n) if solv[s] for (nid, _, _) in edges[s] if not solv[nid]})
        hard = [s for s in range(n) if not solv[s] and not cheap[s]
                and not P.Level.matching_fails(lv, keys[s][0])
                and not (keys[s][0] & lv.dead) and not any_freeze(lv, keys[s][0])]
        solvable = [s for s in range(n) if solv[s] and not lv.win(keys[s][0])]
        samples = [("just_lost", s) for s in rng.sample(just_lost, min(150, len(just_lost)))]
        samples += [("rules_miss", s) for s in rng.sample(hard, min(150, len(hard)))]
        samples += [("solvable", s) for s in rng.sample(solvable, min(150, len(solvable)))]
        rows_out = []
        t2 = time.time()
        for stratum, s in samples:
            boxes, _ = keys[s]
            reg = regs[s]
            cell = canon(reg)
            f = features(lv, pd, boxes, reg)
            k = smallest_dead_subset(lv, boxes, cell, tables, K)
            if solv[s]:
                assert k == 0, "sound ladder flagged a solvable state"
            rows_out.append(dict(stratum=stratum, unsolvable=int(not solv[s]), smallest_dead_group=k,
                                 cheap_rules=int(f["dead_square"] or f["freeze_2x2"] or f["matching_fails"]), **f))
        t_q = (time.time() - t2) / max(1, len(samples))
        rec = dict(level=name, boxes=popcount(lv.boxes0), floor=lv.nfloor, map_states=n, t_map=round(t_map, 2),
                   table_sizes=tab_sizes, t_tables=round(t_tab, 2), sec_per_query=round(t_q, 5),
                   n_just_lost=len(just_lost), n_rules_miss=len(hard), rows=rows_out)
        print(json.dumps({k: v for k, v in rec.items() if k != "rows"}), flush=True)
        results.append(rec)
        with open(out, "w") as fh:
            json.dump(results, fh)


if __name__ == "__main__":
    main()
