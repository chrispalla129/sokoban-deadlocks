"""Pilot: exact deadlock-group catalogues on 4-box Boxoban-style levels, plus
simple explorers scored against them.  Push-space Sokoban with bitmasks.

usage: python3 -I pilot.py <levels.txt> <out.json> [max_levels] [seeds] [validate4]
"""
import itertools
import json
import random
import sys
import time
from collections import deque, defaultdict

import numpy as np

W = 10
DIRS = (-W, W, -1, 1)  # U D L R


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


def popcount(x):
    return bin(x).count("1")


def canon(reg):
    return (reg & -reg).bit_length() - 1


def parse_levels(path):
    levels, cur, name = [], [], None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith(";"):
            if cur:
                levels.append((name, cur))
                cur = []
            name = line[1:].strip()
        elif line.startswith("#"):
            cur.append(line.ljust(W))
    if cur:
        levels.append((name, cur))
    return levels


# 8 symmetries of a 2x2 window, positions TL, TR, BL, BR
D4 = [(0, 1, 2, 3), (2, 0, 3, 1), (3, 2, 1, 0), (1, 3, 0, 2),
      (1, 0, 3, 2), (2, 3, 0, 1), (0, 2, 1, 3), (3, 1, 2, 0)]


class Level:
    def __init__(self, rows):
        floor = goals = boxes = 0
        player = None
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                i = r * W + c
                if ch != "#":
                    floor |= 1 << i
                if ch in ".*+":
                    goals |= 1 << i
                if ch in "$*":
                    boxes |= 1 << i
                if ch in "@+":
                    player = i
        border = 0
        for i in range(W * W):
            r, c = divmod(i, W)
            if r in (0, W - 1) or c in (0, W - 1):
                border |= 1 << i
        assert floor & border == 0, "level must be enclosed by walls"
        self.floor, self.goals, self.boxes0, self.player0 = floor, goals, boxes, player
        self.walls = ((1 << (W * W)) - 1) & ~floor
        self.nfloor = popcount(floor)
        self._dead_and_reach()

    # ---------- geometry ----------
    def region(self, start, boxes):
        free = self.floor & ~boxes
        reg = 1 << start
        while True:
            nxt = reg | (((reg << 1) | (reg >> 1) | (reg << W) | (reg >> W)) & free)
            if nxt == reg:
                return reg
            reg = nxt

    def _dead_and_reach(self):
        # goals reachable by a lone box from each square (forward pushes, player
        # access relaxed to "can stand behind if floor") -> dead squares & matching
        fl = self.floor
        self.reach_goals = {}
        for x in bits(fl):
            seen = {x}
            dq = deque([x])
            while dq:
                y = dq.popleft()
                for d in DIRS:
                    if (fl >> (y - d)) & 1 and (fl >> (y + d)) & 1 and (y + d) not in seen:
                        seen.add(y + d)
                        dq.append(y + d)
            self.reach_goals[x] = frozenset(g for g in seen if (self.goals >> g) & 1)
        self.dead = 0
        for x, gs in self.reach_goals.items():
            if not gs:
                self.dead |= 1 << x
        self.goal_list = list(bits(self.goals))

    def freeze_at(self, boxes, dst):
        """2x2 rule: a window containing dst fully walls/boxes with an off-goal box."""
        blocked = self.walls | boxes
        for a in (dst, dst - 1, dst - W, dst - W - 1):
            cells = (a, a + 1, a + W, a + W + 1)
            if all((blocked >> c) & 1 for c in cells):
                if any((boxes >> c) & 1 and not (self.goals >> c) & 1 for c in cells):
                    return True
        return False

    def matching_fails(self, boxes):
        bl = list(bits(boxes))
        cands = [self.reach_goals[b] for b in bl]
        for perm in itertools.permutations(self.goal_list, len(bl)):
            if all(perm[i] in cands[i] for i in range(len(bl))):
                return False
        return True

    def cheap_dead(self, boxes, dst):
        return ((self.dead >> dst) & 1) or self.freeze_at(boxes, dst) or self.matching_fails(boxes)

    def win(self, boxes):
        return boxes & ~self.goals == 0

    def push_mask(self, boxes, reg, b):
        m = 0
        for di, d in enumerate(DIRS):
            if (reg >> (b - d)) & 1 and (self.floor >> (b + d)) & 1 and not (boxes >> (b + d)) & 1:
                m |= 1 << di
        return m

    # ---------- exact forward enumeration ----------
    def enumerate(self):
        reg0 = self.region(self.player0, self.boxes0)
        keys = [(self.boxes0, canon(reg0))]
        regs = [reg0]
        ids = {keys[0]: 0}
        cheapdead = [False]
        edges = [[]]
        q = deque([0])
        while q:
            sid = q.popleft()
            boxes = keys[sid][0]
            if self.win(boxes) or cheapdead[sid]:
                continue
            reg = regs[sid]
            out = edges[sid]
            for b in bits(boxes):
                for di, d in enumerate(DIRS):
                    dst = b + d
                    if (reg >> (b - d)) & 1 and (self.floor >> dst) & 1 and not (boxes >> dst) & 1:
                        nb = (boxes & ~(1 << b)) | (1 << dst)
                        nreg = self.region(b, nb)
                        key = (nb, canon(nreg))
                        nid = ids.get(key)
                        if nid is None:
                            nid = len(keys)
                            ids[key] = nid
                            keys.append(key)
                            regs.append(nreg)
                            cheapdead.append(bool(self.cheap_dead(nb, dst)) and not self.win(nb))
                            edges.append([])
                            q.append(nid)
                        out.append((nid, b, dst))
        n = len(keys)
        rev = [[] for _ in range(n)]
        for sid in range(n):
            for (nid, _, _) in edges[sid]:
                rev[nid].append(sid)
        solv = [False] * n
        dq = deque()
        for sid in range(n):
            if self.win(keys[sid][0]):
                solv[sid] = True
                dq.append(sid)
        while dq:
            v = dq.popleft()
            for u in rev[v]:
                if not solv[u]:
                    solv[u] = True
                    dq.append(u)
        self.keys, self.regs, self.edges, self.solv, self.cheapdead = keys, regs, edges, solv, cheapdead
        return n

    # ---------- retrograde tables for reduced k-box problems ----------
    def solvable_table(self, k):
        seen = {}
        dq = deque()
        for gs in itertools.combinations(self.goal_list, k):
            B = 0
            for g in gs:
                B |= 1 << g
            rem = self.floor & ~B
            while rem:
                s = canon(rem)
                reg = self.region(s, B)
                rem &= ~reg
                key = (B, canon(reg))
                if key not in seen:
                    seen[key] = reg
                    dq.append(key)
        while dq:
            key = dq.popleft()
            Bp = key[0]
            Rp = seen[key]
            for pp in bits(Bp):
                for d in DIRS:
                    p = pp - d
                    if not (Rp >> p) & 1:
                        continue
                    qq = p - d
                    if not (self.floor >> qq) & 1 or (Bp >> qq) & 1:
                        continue
                    B = (Bp & ~(1 << pp)) | (1 << p)
                    R = self.region(qq, B)
                    nkey = (B, canon(R))
                    if nkey not in seen:
                        seen[nkey] = R
                        dq.append(nkey)
        return set(seen)

    def reduced_solvable(self, S, player_cell, tables):
        reg = self.region(player_cell, S)
        return (S, canon(reg)) in tables[popcount(S)]

    def freeze_cert(self, S):
        blocked = self.walls | S
        for a in range(W * W - W - 1):
            cells = (a, a + 1, a + W, a + W + 1)
            if not all((blocked >> c) & 1 for c in cells):
                continue
            inbox = sum(1 << c for c in cells if (S >> c) & 1)
            if inbox != S:
                continue
            if not any((S >> c) & 1 and not (self.goals >> c) & 1 for c in cells):
                continue
            pat = tuple("W" if (self.walls >> c) & 1 else ("G" if (self.goals >> c) & 1 else "B")
                        for c in cells)
            return min(tuple(pat[i] for i in perm) for perm in D4)
        return None


def local_patch_sig(lv, S):
    cells = list(bits(S))
    rs = [c // W for c in cells]
    cs = [c % W for c in cells]
    r0, r1 = max(min(rs) - 1, 0), min(max(rs) + 1, W - 1)
    c0, c1 = max(min(cs) - 1, 0), min(max(cs) + 1, W - 1)
    grid = []
    for r in range(r0, r1 + 1):
        row = []
        for c in range(c0, c1 + 1):
            i = r * W + c
            if (lv.walls >> i) & 1:
                ch = "W"
            elif (S >> i) & 1:
                ch = "G" if (lv.goals >> i) & 1 else "B"
            else:
                ch = "g" if (lv.goals >> i) & 1 else "."
            row.append(ch)
        grid.append(tuple(row))
    g = tuple(grid)
    variants = []
    for _ in range(4):
        variants.append(g)
        variants.append(tuple(tuple(reversed(row)) for row in g))
        g = tuple(zip(*g[::-1]))
    return min(variants)


def alt_maps(lv, G):
    """Map each proposal group to (a) a local-patch group and (b) a cause-level
    group where matching (Hall-violation) deadlocks are keyed by their goal set."""
    patch, cause, kind = {}, {}, {}
    for g in G:
        if g[0] != "other":
            patch[g] = cause[g] = g
            kind[g] = g[0]
            continue
        S = g[1]
        patch[g] = ("patch", local_patch_sig(lv, S))
        if lv.matching_fails(S):
            nbr = frozenset().union(*(lv.reach_goals[b] for b in bits(S)))
            cause[g] = ("match", tuple(sorted(nbr)), popcount(S))
            kind[g] = "other-matching"
        else:
            cause[g] = g
            kind[g] = "other-search"
    return patch, cause, kind


def catalogue(lv, tables):
    """Groups for every first-loss successor; returns dict nid -> frozenset(groups)."""
    groups_of = {}
    lemma_viol = 0
    fl_edges = 0
    min_sizes = defaultdict(int)
    for sid, out in enumerate(lv.edges):
        if not lv.solv[sid]:
            continue
        for (nid, b, dst) in out:
            if lv.solv[nid]:
                continue
            fl_edges += 1
            boxes = lv.keys[nid][0]
            player_cell = b  # player stands on the box's old cell
            # lemma check: subsets without the pushed box must be solvable
            others = [x for x in bits(boxes) if x != dst]
            for r in range(1, 4):
                for comb in itertools.combinations(others, r):
                    S = sum(1 << x for x in comb)
                    if not lv.reduced_solvable(S, player_cell, tables):
                        lemma_viol += 1
            if nid in groups_of:
                continue
            blist = list(bits(boxes))
            dead_sets = []
            for r in range(1, 5):
                for comb in itertools.combinations(blist, r):
                    S = sum(1 << x for x in comb)
                    if any(D & S == D for D in dead_sets):
                        continue  # superset of a known deadlocked subset
                    dead = True if r == 4 else not lv.reduced_solvable(S, player_cell, tables)
                    if dead:
                        dead_sets.append(S)
            gs = set()
            for S in dead_sets:
                k = popcount(S)
                min_sizes[k] += 1
                if k == 1:
                    gs.add(("single",))
                else:
                    cert = lv.freeze_cert(S)
                    if cert is not None:
                        gs.add(("freeze",) + cert)
                    else:
                        gs.add(("other", S, canon(lv.region(player_cell, S))))
            groups_of[nid] = frozenset(gs)
    return groups_of, fl_edges, lemma_viol, dict(min_sizes)


# ---------------- explorers ----------------
class Explorer:
    def __init__(self, lv, groups_of, verifier, rng):
        self.lv, self.g, self.verifier, self.rng = lv, groups_of, verifier, rng

    def vdead(self, nid):
        return (not self.lv.solv[nid]) if self.verifier == "ideal" else self.lv.cheapdead[nid]

    def terminal(self, nid):
        return self.lv.win(self.lv.keys[nid][0]) or self.vdead(nid)

    def record(self, sid, nid, found, curve, used, marks):
        if self.lv.solv[sid] and not self.lv.solv[nid]:
            found |= self.g[nid]
        while marks and used >= marks[0]:
            if marks[0] == SNAP:
                self.snap = frozenset(found)
            curve.append(len(found))
            marks.pop(0)


SNAP = 500


def finish(ex, found, curve, marks):
    while marks:
        if marks[0] == SNAP:
            ex.snap = frozenset(found)
        curve.append(len(found))
        marks.pop(0)


def features(lv, nid, k):
    boxes = lv.keys[nid][0]
    reg = lv.regs[nid]
    f = sorted((b, lv.push_mask(boxes, reg, b)) for b in bits(boxes))
    if k == 1:
        return f
    return list(itertools.combinations(f, 2))


def heuristic_score(lv, boxes, b, dst):
    nb = (boxes & ~(1 << b)) | (1 << dst)
    blocked = lv.walls | nb
    s = sum(1 for d in DIRS if (blocked >> (dst + d)) & 1)
    return s + (0 if (lv.goals >> dst) & 1 else 1)


def run_archive(lv, groups_of, verifier, sched, act, budget_marks, seed, horizon=1):
    """Go-Explore-style loop: pick checkpoint, run untested push(es).
    sched: uniform | novelty1 | novelty2 | oracle (best new-group pair anywhere, else novelty1)
    act:   uniform | heuristic | oracle (best new-group push at the chosen checkpoint, else uniform)
    horizon: pushes per selection (H=1 is the proposal; H>1 continues from the new successor)."""
    rng = random.Random(seed)
    ex = Explorer(lv, groups_of, verifier, rng)
    k = 2 if sched == "novelty2" else 1
    counts = defaultdict(int)
    feats = {}
    order = []          # archived nids
    pos = {}
    untested = {}
    cval = []
    inv = defaultdict(list)
    found, curve, marks = set(), [], list(budget_marks)
    used = 0

    def add_state(nid):
        fs = features(lv, nid, k)
        feats[nid] = fs
        for u in fs:
            counts[u] += 1
        pos[nid] = len(order)
        order.append(nid)
        acts = [] if ex.terminal(nid) else list(range(len(lv.edges[nid])))
        untested[nid] = acts
        cval.append(0)
        for u in fs:
            inv[u].append(nid)
        touched = set()
        for u in fs:
            touched.update(inv[u])
        for s_ in touched:
            cval[pos[s_]] = min(counts[u] for u in feats[s_])

    def gain(sid, a):
        nid = lv.edges[sid][a][0]
        if lv.solv[sid] and not lv.solv[nid]:
            return len(groups_of[nid] - found)
        return 0

    def choose_action(sid):
        acts = untested[sid]
        if act == "uniform":
            return rng.randrange(len(acts))
        if act == "oracle":
            sc = [(gain(sid, a), rng.random(), jj) for jj, a in enumerate(acts)]
            best = max(sc)
            return best[2] if best[0] > 0 else rng.randrange(len(acts))
        boxes = lv.keys[sid][0]
        sc = [(heuristic_score(lv, boxes, lv.edges[sid][a][1], lv.edges[sid][a][2]), rng.random(), jj)
              for jj, a in enumerate(acts)]
        return max(sc)[2]

    def novelty_pick(elig):
        w = np.array([len(untested[order[i]]) / (1.0 + cval[i]) for i in elig])
        idx = int(np.searchsorted(np.cumsum(w), rng.random() * w.sum(), side="right"))
        return elig[min(idx, len(elig) - 1)]

    add_state(0)
    seen = {0}
    budget = budget_marks[-1]
    while used < budget:
        elig = [i for i, s_ in enumerate(order) if untested[s_]]
        if not elig:
            break
        j = None
        if sched == "uniform":
            i = rng.choice(elig)
        elif sched == "oracle":
            best = (0, 0, None, None)
            for ii in elig:
                sid_ = order[ii]
                for jj, a in enumerate(untested[sid_]):
                    g = gain(sid_, a)
                    if g > 0:
                        cand = (g, rng.random(), ii, jj)
                        if cand > best:
                            best = cand
            if best[2] is not None:
                i, j = best[2], best[3]
            else:
                i = novelty_pick(elig)
        else:
            i = novelty_pick(elig)
        sid = order[i]
        steps = 0
        while used < budget and untested.get(sid) and steps < horizon:
            if j is None:
                j = choose_action(sid)
            a = untested[sid].pop(j)
            j = None
            nid = lv.edges[sid][a][0]
            used += 1
            steps += 1
            is_new = nid not in seen
            if is_new:
                seen.add(nid)
                add_state(nid)
            ex.record(sid, nid, found, curve, used, marks)
            if not is_new:
                break
            sid = nid
    finish(ex, found, curve, marks)
    return curve, ex.snap


def run_bfs(lv, groups_of, verifier, budget_marks, seed):
    rng = random.Random(seed)
    ex = Explorer(lv, groups_of, verifier, rng)
    found, curve, marks = set(), [], list(budget_marks)
    used, seen, q = 0, {0}, deque([0])
    budget = budget_marks[-1]
    while q and used < budget:
        sid = q.popleft()
        if ex.terminal(sid):
            continue
        out = list(lv.edges[sid])
        rng.shuffle(out)  # randomized tie order so seeds differ
        for (nid, b, dst) in out:
            if used >= budget:
                break
            used += 1
            ex.record(sid, nid, found, curve, used, marks)
            if nid not in seen:
                seen.add(nid)
                q.append(nid)
    finish(ex, found, curve, marks)
    return curve, ex.snap


def run_randomwalk(lv, groups_of, verifier, budget_marks, seed):
    rng = random.Random(seed)
    ex = Explorer(lv, groups_of, verifier, rng)
    found, curve, marks = set(), [], list(budget_marks)
    used, sid = 0, 0
    budget = budget_marks[-1]
    while used < budget:
        if ex.terminal(sid) or not lv.edges[sid]:
            sid = 0
            if not lv.edges[0]:
                break
        nid = rng.choice(lv.edges[sid])[0]
        used += 1
        ex.record(sid, nid, found, curve, used, marks)
        sid = nid
    finish(ex, found, curve, marks)
    return curve, ex.snap


def main():
    path, out = sys.argv[1], sys.argv[2]
    max_levels = int(sys.argv[3]) if len(sys.argv) > 3 else 999
    nseeds = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    validate4 = len(sys.argv) > 5 and sys.argv[5] == "1"
    marks = [50, 100, 250, 500, 1000]
    configs = [("randomwalk", None, None, 1), ("bfs", None, None, 1),
               ("archive", "uniform", "uniform", 1), ("archive", "novelty1", "uniform", 1),
               ("archive", "novelty2", "uniform", 1), ("archive", "novelty1", "heuristic", 1)]
    verifiers = ("ideal", "cheap")
    if len(sys.argv) > 6 and sys.argv[6] == "extra":
        configs = [("archive", "novelty1", "uniform", 1), ("archive", "novelty1", "oracle", 1),
                   ("archive", "oracle", "uniform", 1), ("archive", "novelty1", "uniform", 5),
                   ("archive", "novelty1", "oracle", 5)]
        verifiers = ("ideal",)
    results = []
    for name, rows in parse_levels(path)[:max_levels]:
        t0 = time.time()
        lv = Level(rows)
        n = lv.enumerate()
        t_enum = time.time() - t0
        assert lv.solv[0], "start must be solvable"
        t1 = time.time()
        tables = {k: lv.solvable_table(k) for k in (1, 2, 3)}
        t_tab = time.time() - t1
        val = None
        if validate4:
            t4 = lv.solvable_table(4)
            mism = sum(1 for sid in range(n) if ((lv.keys[sid] in t4) != lv.solv[sid]))
            val = mism
        t2 = time.time()
        groups_of, fl_edges, lemma_viol, min_sizes = catalogue(lv, tables)
        t_cat = time.time() - t2
        G = set().union(*groups_of.values()) if groups_of else set()
        patch, cause, kind = alt_maps(lv, G)
        comp = defaultdict(int)
        for g in G:
            comp[kind[g]] += 1
        # how many first-loss successors carry each category
        succ_cat = defaultdict(int)
        for gs in groups_of.values():
            for c in {kind[g] for g in gs}:
                succ_cat[c] += 1
        Gp = set(patch.values())
        Gc = set(cause.values())
        rec = dict(level=name, floor=lv.nfloor, states=n, solvable=sum(lv.solv),
                   cheapdead=sum(lv.cheapdead), first_loss_edges=fl_edges,
                   first_loss_succ=len(groups_of), groups=len(G), composition=dict(comp),
                   groups_alt_patch=len(Gp), groups_alt_cause=len(Gc),
                   succ_with_category=dict(succ_cat), min_subset_sizes=min_sizes,
                   lemma_violations=lemma_viol, validate4_mismatches=val,
                   t_enum=round(t_enum, 2), t_tables=round(t_tab, 2), t_catalogue=round(t_cat, 2),
                   explorers={})
        print(json.dumps({k: v for k, v in rec.items() if k != "explorers"}), flush=True)
        if len(G) == 0:
            results.append(rec)
            continue
        cat_tot = defaultdict(int)
        for g in G:
            cat_tot[kind[g]] += 1
        for verifier in verifiers:
            for (ekind, sched, act, hz) in configs:
                label = ekind if ekind != "archive" else f"{sched}+{act}" + (f"+H{hz}" if hz != 1 else "")
                curves, per_seed500, alt_p, alt_c, bycat = [], [], [], [], defaultdict(list)
                for sd in range(nseeds):
                    if ekind == "randomwalk":
                        c, snap = run_randomwalk(lv, groups_of, verifier, marks, sd)
                    elif ekind == "bfs":
                        c, snap = run_bfs(lv, groups_of, verifier, marks, sd)
                    else:
                        c, snap = run_archive(lv, groups_of, verifier, sched, act, marks, sd, hz)
                    curves.append([x / len(G) for x in c])
                    per_seed500.append(len(snap) / len(G))
                    alt_p.append(len({patch[g] for g in snap}) / len(Gp))
                    alt_c.append(len({cause[g] for g in snap}) / len(Gc))
                    for cat, tot in cat_tot.items():
                        bycat[cat].append(sum(1 for g in snap if kind[g] == cat) / tot)
                arr = np.array(curves)
                rec["explorers"][f"{verifier}:{label}"] = dict(
                    marks=marks, mean=[round(float(x), 4) for x in arr.mean(0)],
                    sd=[round(float(x), 4) for x in arr.std(0)],
                    seeds500=[round(x, 4) for x in per_seed500],
                    alt_patch500=round(float(np.mean(alt_p)), 4),
                    alt_cause500=round(float(np.mean(alt_c)), 4),
                    bycat500={k: round(float(np.mean(v)), 4) for k, v in bycat.items()})
        print(json.dumps({"level": name, "explorers_at_500": {k: v["mean"][marks.index(500)]
                                                              for k, v in rec["explorers"].items()}}),
              flush=True)
        results.append(rec)
        with open(out, "w") as f:
            json.dump(results, f, indent=1)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
