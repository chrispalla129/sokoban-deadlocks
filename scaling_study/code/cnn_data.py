"""Build labeled datasets of Sokoban states for learned deadlock detectors.

Each state -> 4x10x10 uint8 planes (wall, goal, box, player-reachable floor),
label (1 = unsolvable), stratum, level id, and the generic tree features.

usage: python3 -I cnn_data.py <pilot.py> <ladder_pilot.py> <out.npz> <mode: train|test> <levels.txt>[:idx,idx] ...
"""
import importlib.util
import random
import sys

import numpy as np


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    return spec, mod


spec, P = load("pilot", sys.argv[1])
spec.loader.exec_module(P)
# ladder_pilot reads sys.argv at import only inside main(), so it is safe to import
spec2, LP = load("ladder_pilot", sys.argv[2])
argv_backup = sys.argv
sys.argv = [sys.argv[2], sys.argv[1]]  # ladder_pilot loads pilot.py from argv[1] at import
spec2.loader.exec_module(LP)
sys.argv = argv_backup
W, bits, canon = P.W, P.bits, P.canon
P.Level.matching_fails = LP.matching_fails_general

out_path, mode = sys.argv[3], sys.argv[4]
FEATS = ["on_goal", "offgoal_wall_adjacent", "offgoal_blocked_both_axes", "boxes_cannot_be_pushed",
         "adjacent_box_pairs", "legal_pushes", "player_area_frac", "h_matching",
         "dead_square", "freeze_2x2", "matching_fails"]
QUOTA = {"train": dict(solvable=1500, just_lost=1000, rules_miss=1000, rule_dead=500),
         "test": dict(solvable=150, just_lost=150, rules_miss=150, rule_dead=0)}[mode]
STRATA = ["solvable", "just_lost", "rules_miss", "rule_dead"]


def planes(lv, boxes, reg):
    x = np.zeros((4, W * W), np.uint8)
    for i in range(W * W):
        x[0, i] = (lv.walls >> i) & 1
        x[1, i] = (lv.goals >> i) & 1
        x[2, i] = (boxes >> i) & 1
        x[3, i] = (reg >> i) & 1
    return x.reshape(4, W, W)


rng = random.Random(123)
X, y, strat, lid, F = [], [], [], [], []
level_names = []
for spec_arg in sys.argv[5:]:
    path, _, idx = spec_arg.partition(":")
    levels = P.parse_levels(path)
    if idx:
        levels = [levels[int(i)] for i in idx.split(",")]
    for name, rows in levels:
        lv = P.Level(rows)
        pd = LP.push_dist_tables(lv)
        n = lv.enumerate()
        keys, regs, edges, solv, cheap = lv.keys, lv.regs, lv.edges, lv.solv, lv.cheapdead
        just_lost = sorted({nid for s in range(n) if solv[s] for (nid, _, _) in edges[s] if not solv[nid]})
        jl = set(just_lost)
        pools = {"solvable": [s for s in range(n) if solv[s] and not lv.win(keys[s][0])],
                 "just_lost": just_lost,
                 "rules_miss": [s for s in range(n) if not solv[s] and not cheap[s] and s not in jl
                                and not lv.matching_fails(keys[s][0]) and not (keys[s][0] & lv.dead)
                                and not LP.any_freeze(lv, keys[s][0])],
                 "rule_dead": [s for s in range(n) if cheap[s] and s not in jl]}
        li = len(level_names)
        level_names.append(f"{path.split('/')[-1]}#{name}")
        for st in STRATA:
            pool = pools[st]
            for s in rng.sample(pool, min(QUOTA[st], len(pool))):
                boxes = keys[s][0]
                X.append(planes(lv, boxes, regs[s]))
                y.append(0 if solv[s] else 1)
                strat.append(STRATA.index(st))
                lid.append(li)
                f = LP.features(lv, pd, boxes, regs[s])
                F.append([f[k] for k in FEATS])
        print(level_names[-1], n, {k: len(v) for k, v in pools.items()}, flush=True)

np.savez_compressed(out_path, X=np.array(X, np.uint8), y=np.array(y, np.uint8), stratum=np.array(strat, np.uint8),
                    level=np.array(lid, np.int32), F=np.array(F, np.float32), level_names=np.array(level_names),
                    strata=np.array(STRATA), feats=np.array(FEATS))
print("saved", out_path, len(y))
