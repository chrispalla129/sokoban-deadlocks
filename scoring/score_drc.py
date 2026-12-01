"""FAR AI's DRC(3,3) on every position: its value, and a probe that reads it as P(deadlocked).

drc        minus the network's value after TICKS thinking ticks (higher = more likely lost)
drc_probe  logistic regression on the network's internal state after TICKS ticks (dense layer 256 +
           max/mean-pooled ConvLSTM states 192, standardized, class-balanced, C=1), fit on all
           training positions; the value is not a deadlock probability, so the old study did the same

Writes <results>/<split>/drc.csv (row = positions.csv row, drc, drc_probe) and <results>/models/drc_probe.json.

Checkpoint (Apache-2.0), saved as drc_ckpt/model next to this script:
  https://huggingface.co/AlignmentResearch/learned-planner/resolve/main/drc33/bkynosqi/cp_2002944000/model
  sha256 779e7e03cbffce1b16cc7f75dc91882f31c0219c84128469a020303796a89ddd

usage: .venv/bin/python -I score_drc.py <data_dir> <results_dir>
"""
import json
import os
import sys
import time

import jax.numpy as jnp
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves this script's folder off the path
from drc import DRC, load_params  # noqa: E402
from positions import load, rgb  # noqa: E402

DATA, OUT = sys.argv[1:3]
CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drc_ckpt", "model")
TICKS, BATCH = 2, 1024
net = DRC(load_params(CKPT))


def run(P):
    """Value and probe features for every position, in fixed-size batches (one compile)."""
    obs = rgb(P["planes"], P["player"])
    vals, feats = [], []
    for i in range(0, len(obs), BATCH):
        o = obs[i:i + BATCH]
        n = len(o)
        o = np.concatenate([o, np.zeros((BATCH - n,) + o.shape[1:], o.dtype)])
        carry = net.init_carry(BATCH)
        for _ in range(TICKS):
            carry, _, v, hid, pooled = net.step(carry, jnp.asarray(o))
        vals.append(np.asarray(v)[:n])
        feats.append(np.c_[np.asarray(hid), np.asarray(pooled)][:n])
    return np.concatenate(vals), np.concatenate(feats)


os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
t0 = time.time()
P = load(DATA, "train")
v_tr, F_tr = run(P)
print(f"train: {len(v_tr)} positions through the network ({time.time() - t0:.0f}s)", flush=True)
scaler = StandardScaler().fit(F_tr)
probe = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0).fit(scaler.transform(F_tr), P["y"])
print(f"probe fit ({time.time() - t0:.0f}s)", flush=True)
json.dump(dict(features=f"DRC dense (256) + pooled ConvLSTM max/mean (192) after {TICKS} ticks",
               train_positions=len(v_tr), mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
               coef=probe.coef_[0].tolist(), intercept=float(probe.intercept_[0])),
          open(os.path.join(OUT, "models", "drc_probe.json"), "w"))

for split in ("train", "val", "test"):
    if split != "train":
        P = load(DATA, split)
        v_tr, F_tr = run(P)
    p = probe.predict_proba(scaler.transform(F_tr))[:, 1]
    os.makedirs(os.path.join(OUT, split), exist_ok=True)
    with open(os.path.join(OUT, split, "drc.csv"), "w") as f:
        f.write("row,drc,drc_probe\n")
        f.writelines(f"{i},{-v:.6g},{q:.6g}\n" for i, (v, q) in enumerate(zip(v_tr, p)))
    print(f"{split}: {len(p)} scored ({time.time() - t0:.0f}s)", flush=True)
