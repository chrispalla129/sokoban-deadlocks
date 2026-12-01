"""Score every check the same way: AUC, plus false alarms and catches at a cutoff fixed in advance.

1. Probe. FAR AI's DRC(3,3) value is not a deadlock probability, so we also read the network through a logistic-regression
   probe on its internal state (dense layer + pooled ConvLSTM states, after 2 thinking ticks), trained on the same
   4-box training levels and labels as the tiny nets. Every learned check then outputs P(deadlocked).
2. Cutoffs. For every learned check, one cutoff is chosen on the 8 held-out 4-box validation levels so that at most 1%
   of their winnable positions are flagged. It is then frozen and applied unchanged to every test level at every box
   count, so the false-alarm rate on bigger levels shows whether a fixed alarm transfers.
3. Metrics on the scaling-study positions (exact labels from full maps):
   AUC (per level): chance that a random deadlocked position scores higher than a random winnable one (ties count
       half); median over levels per box count, and pooled over all levels of a box count.
   False alarms: share of winnable positions flagged at the frozen cutoff.
   Catches: share of deadlocked positions flagged (just-lost positions; deadlocks the classic rules miss).
   Proof checks flag only what they prove, so their false-alarm rate is 0 by construction; their catch rate is the
   share they prove.

usage: python3 -I probe_eval.py <scripts_dir> <drc_model> <models_dir> <levels_dir> <train4.npz> <scale_all.jsonl> <out_dir>
"""
import csv
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SD, DRCP, MD, LD, TRAIN, INP, OUT = sys.argv[1:8]
MAX_FA_VAL = 0.01
TICKS = 2
os.makedirs(OUT, exist_ok=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load("pilot", os.path.join(SD, "pilot.py"))
D = load("drc", os.path.join(SD, "drc.py"))
N = load("nets", os.path.join(SD, "nets.py"))
net = D.DRC(D.load_params(DRCP))
COL = {k: np.array(v, np.uint8) for k, v in D.COLORS.items()}
W = P.W


def observations(X):
    """X: (n, 4, 10, 10) planes wall, goal, box, player-reachable -> (n, 10, 10, 3) RGB frames the DRC was trained on."""
    walls, goals, boxes, reg = (X[:, i].astype(bool) for i in range(4))
    n = len(X)
    obs = np.empty((n, 10, 10, 3), np.uint8)
    obs[:] = COL["floor"]
    obs[goals] = COL["target"]
    obs[boxes & ~goals] = COL["box"]
    obs[boxes & goals] = COL["box_on_target"]
    obs[walls] = COL["wall"]
    first = reg.reshape(n, -1).argmax(1)
    r, c = first // 10, first % 10
    on_goal = goals[np.arange(n), r, c]
    obs[np.arange(n), r, c] = np.where(on_goal[:, None], COL["player_on_target"], COL["player"])
    return obs


def drc_run(X, bs=512):
    vals, feats = [], []
    for i in range(0, len(X), bs):
        o = jnp.asarray(observations(X[i:i + bs]))
        carry = net.init_carry(len(o))
        for _ in range(TICKS):
            carry, _, v, hid, pooled = net.step(carry, o)
        vals.append(np.asarray(v))
        feats.append(np.c_[np.asarray(hid), np.asarray(pooled)])
    return np.concatenate(vals), np.concatenate(feats)


nets = {}
for arch in ("tied32", "cnn32"):
    m = N.make(arch)
    tmpl = m.init(jax.random.PRNGKey(0), jnp.zeros((1, W, W, 4)))
    prm = serialization.from_bytes(tmpl, open(os.path.join(MD, f"{arch}.msgpack"), "rb").read())
    f = jax.jit(lambda p, x, m=m: jax.nn.sigmoid(m.apply(p, x)))
    nets[arch] = lambda X, f=f, prm=prm: np.concatenate(
        [np.asarray(f(prm, jnp.asarray(X[i:i + 1024].transpose(0, 2, 3, 1).astype(np.float32)))).reshape(-1)
         for i in range(0, len(X), 1024)])

# ---------- 1. probe on the 4-box training levels ----------
t0 = time.time()
tr = np.load(TRAIN)
nlev = int(tr["level"].max()) + 1
is_val = tr["level"] >= nlev - 8  # the same 8 held-out levels the tiny nets used for validation
rng = np.random.default_rng(0)
tr_idx = np.flatnonzero(~is_val)
tr_idx = np.sort(rng.choice(tr_idx, min(40000, len(tr_idx)), replace=False))
va_idx = np.flatnonzero(is_val)
v_tr, F_tr = drc_run(tr["X"][tr_idx])
v_va, F_va = drc_run(tr["X"][va_idx])
print(f"DRC features for {len(tr_idx)} training + {len(va_idx)} validation positions ({time.time() - t0:.0f}s)",
      flush=True)
scaler = StandardScaler().fit(F_tr)
probe = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
probe.fit(scaler.transform(F_tr), tr["y"][tr_idx])
y_va = tr["y"][va_idx]
val_scores = {
    "drc_probe": probe.predict_proba(scaler.transform(F_va))[:, 1],
    "drc": -v_va,
    "tied32": nets["tied32"](tr["X"][va_idx]),
    "cnn32": nets["cnn32"](tr["X"][va_idx]),
    "heuristic": tr["F"][va_idx, list(tr["feats"]).index("h_matching")].astype(float),
}

# ---------- 2. cutoffs fixed on validation ----------
cutoffs = {}
for m, s in val_scores.items():
    neg = np.sort(s[y_va == 0])
    thr = float(neg[int(np.ceil((1 - MAX_FA_VAL) * len(neg))) - 1]) + 1e-9  # flag only scores above the 99th pct
    cutoffs[m] = dict(cutoff=thr, val_false_alarms=float((s[y_va == 0] >= thr).mean()),
                      val_catch=float((s[y_va == 1] >= thr).mean()), val_auc=float(roc_auc_score(y_va, s)))
    print(m, json.dumps({k: round(v, 4) for k, v in cutoffs[m].items()}), flush=True)

# ---------- 3. score the scaling-study positions ----------
recs = [json.loads(l) for l in open(INP)]
head = [r for r in recs if "timing" in r]
recs = [r for r in recs if "timing" not in r]
cache = {}
t1 = time.time()
for r in recs:
    if not r.get("rows"):
        continue
    if r["file"] not in cache:
        cache[r["file"]] = dict(P.parse_levels(os.path.join(LD, r["file"])))
    lv = P.Level(cache[r["file"]][r["level"]])
    X = np.zeros((len(r["rows"]), 4, W, W), np.uint8)
    for i, row in enumerate(r["rows"]):
        for ch, mask in enumerate((lv.walls, lv.goals, row["bx"], row["rg"])):
            X[i, ch] = np.array([(mask >> k) & 1 for k in range(W * W)], np.uint8).reshape(W, W)
    _, F = drc_run(X)
    s = probe.predict_proba(scaler.transform(F))[:, 1]
    for row, v in zip(r["rows"], s):
        row["drc_probe"] = round(float(v), 5)
    y = np.array([row["y"] for row in r["rows"]])
    st = np.array([row["st"] for row in r["rows"]])
    for sub in ("just_lost", "hard"):
        mask = (st == sub) | (st == "solvable")
        r[f"auc_{sub}_drc_probe"] = float(roc_auc_score(y[mask], s[mask])) if len(set(y[mask].tolist())) > 1 else None
print(f"probe scores for the scaling positions ({time.time() - t1:.0f}s)", flush=True)
with open(os.path.join(OUT, "scale_all.jsonl"), "w") as f:
    for r in head + recs:
        f.write(json.dumps(r) + "\n")

# fixed-cutoff false alarms and catches per box count (positions pooled over that box count's mapped levels)
LEARNED = ["drc_probe", "drc", "tied32", "cnn32", "heuristic"]
by_b = defaultdict(list)
for r in recs:
    if r.get("rows"):
        by_b[r["boxes"]].append(r)
rows_out = []
for b in sorted(by_b):
    rows = [x for r in by_b[b] for x in r["rows"]]
    win = [x for x in rows if x["st"] == "solvable"]
    jl = [x for x in rows if x["st"] == "just_lost"]
    hd = [x for x in rows if x["st"] == "hard"]
    for m in LEARNED:
        thr = cutoffs[m]["cutoff"]
        lv_fa = [np.mean([x[m] >= thr for x in r["rows"] if x["st"] == "solvable"]) for r in by_b[b]
                 if any(x["st"] == "solvable" for x in r["rows"])]
        rows_out.append(dict(boxes=b, check=m, kind="learned", cutoff=round(thr, 5),
                             false_alarm_rate=float(np.mean([x[m] >= thr for x in win])),
                             false_alarm_rate_worst_level=float(max(lv_fa)),
                             catch_just_lost=float(np.mean([x[m] >= thr for x in jl])),
                             catch_rules_miss=float(np.mean([x[m] >= thr for x in hd])),
                             winnable_positions=len(win), just_lost_positions=len(jl), rules_miss_positions=len(hd),
                             levels=len(by_b[b])))
    for m, flag_jl, flag_hd in (("rules", lambda x: x["rule"], lambda x: x["rule"]),
                                ("rules+ladder", lambda x: x["rule"] or x["ladder"] > 0,
                                 lambda x: x["rule"] or x["ladder"] > 0)):
        rows_out.append(dict(boxes=b, check=m, kind="proof", cutoff="", false_alarm_rate=0.0,
                             false_alarm_rate_worst_level=0.0,
                             catch_just_lost=float(np.mean([flag_jl(x) for x in jl])),
                             catch_rules_miss=float(np.mean([flag_hd(x) for x in hd])),
                             winnable_positions=len(win), just_lost_positions=len(jl), rules_miss_positions=len(hd),
                             levels=len(by_b[b])))
with open(os.path.join(OUT, "fixed_cutoff.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
    w.writeheader()
    w.writerows([{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows_out])
json.dump(dict(method=__doc__, probe=dict(features="DRC dense layer (256) + pooled ConvLSTM max/mean (192), "
                                                   f"after {TICKS} ticks; standardized",
                                          model="logistic regression, class-balanced, C=1",
                                          train_positions=int(len(tr_idx)), train_levels=int(nlev - 8),
                                          validation_positions=int(len(va_idx)), validation_levels=8),
               max_false_alarm_on_validation=MAX_FA_VAL, cutoffs=cutoffs),
          open(os.path.join(OUT, "probe_and_cutoffs.json"), "w"), indent=1)
for r in rows_out:
    print(r["boxes"], f"{r['check']:13s}", f"FA {r['false_alarm_rate']:.3f} (worst level {r['false_alarm_rate_worst_level']:.3f})",
          f"catch JL {r['catch_just_lost']:.3f}", f"catch rules-miss {r['catch_rules_miss']:.3f}")
