"""Spot-check the scaling results: re-derive labels for sampled states by independent search, and recompute AUCs."""
import heapq, importlib.util, json, os, random, sys
import numpy as np
from sklearn.metrics import roc_auc_score
SD, INP, LD = sys.argv[1:4]
def load(name, path, argv=None):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    if argv is not None: old, sys.argv = sys.argv, argv
    spec.loader.exec_module(m)
    if argv is not None: sys.argv = old
    return m
P = load("pilot", os.path.join(SD, "pilot.py"))
LP = load("ladder_pilot", os.path.join(SD, "ladder_pilot.py"), argv=["x", os.path.join(SD, "pilot.py")])
P.Level.matching_fails = LP.matching_fails_general
bits, canon = P.bits, P.canon
def decide(lv, pd, boxes, reg, budget):
    if lv.win(boxes): return "solvable", 0
    seen = {(boxes, canon(reg))}; heap = [(0, 0, boxes, reg)]; n = cnt = 0
    while heap:
        _, _, bx, rg = heapq.heappop(heap); n += 1
        if n > budget: return "unknown", n
        for b in bits(bx):
            for d in P.DIRS:
                t = b + d
                if (rg >> (b - d)) & 1 and (lv.floor >> t) & 1 and not (bx >> t) & 1:
                    nb = (bx & ~(1 << b)) | (1 << t)
                    if lv.win(nb): return "solvable", n
                    nreg = lv.region(b, nb); key = (nb, canon(nreg))
                    if key in seen: continue
                    seen.add(key)
                    if lv.cheap_dead(nb, t): continue
                    cnt += 1; heapq.heappush(heap, (LP.h_match(pd, nb), cnt, nb, nreg))
    return "dead", n
recs = [json.loads(l) for l in open(INP)]
recs = [r for r in recs if "timing" not in r and r.get("rows")]
rng = random.Random(3); cache = {}; agree = disagree = unknown = 0; auc_diff = 0.0
for b in range(4, 9):
    rs = [r for r in recs if r["boxes"] == b]
    for r in rng.sample(rs, min(3, len(rs))):
        if r["file"] not in cache: cache[r["file"]] = dict(P.parse_levels(os.path.join(LD, r["file"])))
        lv = P.Level(cache[r["file"]][r["level"]]); pd = LP.push_dist_tables(lv)
        for x in rng.sample(r["rows"], 8):
            lab, n = decide(lv, pd, x["bx"], x["rg"], 400000)
            if lab == "unknown": unknown += 1
            elif (lab == "dead") == bool(x["y"]): agree += 1
            else: disagree += 1; print("DISAGREE", r["file"], r["level"], x["st"], lab)
            if lab == "dead" and x["exhaust"] is not None and n != x["exhaust"] and x["exhaust"] > 0:
                print("exhaust mismatch", r["level"], n, x["exhaust"])
        for sub in ("just_lost", "hard"):
            rows = [x for x in r["rows"] if x["st"] in (sub, "solvable")]
            a = roc_auc_score([x["y"] for x in rows], [x["drc"] for x in rows])
            auc_diff = max(auc_diff, abs(a - r[f"auc_{sub}_drc"]))
print(json.dumps(dict(labels_agree=agree, labels_disagree=disagree, labels_unknown=unknown, max_auc_recompute_diff=auc_diff)))
