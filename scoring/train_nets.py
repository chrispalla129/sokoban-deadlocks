"""Train the small deadlock detectors on the training positions, then score every split.

Architectures from nets.py (default tied32 and cnn32). Input: planes wall, goal, box, player-reachable.
Training: all train positions, a random one of the 8 board symmetries per batch, class-balanced
cross-entropy, Adam with the learning rate cosine-decayed from 1e-3 to 0 over all epochs, batch 256.
The epoch kept is the one with the best AUC on the validation positions at the training box counts (4 for
data/v1 and v2), so bigger levels never steer it. Nets in PROGRESSIVE train on a random number of
recurrent steps per batch and are selected and scored at the largest.

A seed other than 0 changes the initial weights, batch order and symmetries, and names each net
<arch>_seed<S> (seed 0 keeps the plain names and reproduces earlier runs). Training box counts other than 4
alone tag the name too, <arch>_b<counts>[_seed<S>] (e.g. res64_b456), so nets trained on different data never
share a column name.

Writes <results>/models/<name>.msgpack + .json and <results>/<split>/nets.csv with, per net:
  <name>        the score
  <name>_tta    the score averaged over the 8 board symmetries
  <name>_s<N>   (PROGRESSIVE nets only) the score after N recurrent steps, N in EXTRA_STEPS

usage: .venv/bin/python -I train_nets.py <data_dir> <results_dir> [epochs] [arch,arch,...] [seed]
"""
import json
import os
import sys
import time
from functools import partial

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")  # same result every run on GPU too

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from flax import serialization  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves this script's folder off the path
from nets import make  # noqa: E402
from positions import load  # noqa: E402

DATA, OUT = sys.argv[1:3]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
ARCHS = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("tied32", "cnn32")
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
PROGRESSIVE = {"gated32": (4, 16)}  # fewest, most recurrent steps per training batch
EXTRA_STEPS = (8, 24, 32)
SYMS = [(k, f) for k in range(4) for f in (0, 1)]
os.makedirs(os.path.join(OUT, "models"), exist_ok=True)


def nhwc(planes):
    return planes.transpose(0, 2, 3, 1).astype(np.float32)


def sym(x, k, f):
    x = jnp.rot90(x, k, axes=(1, 2))
    return x[:, :, ::-1] if f else x


tr, va = load(DATA, "train"), load(DATA, "val")
Xtr, ytr = nhwc(tr["planes"]), tr["y"].astype(np.float32)
TRAIN_BOXES = sorted(set(tr["boxes_n"].tolist()))
TAG = "" if TRAIN_BOXES == [4] else "_b" + "".join(map(str, TRAIN_BOXES))
seen = np.isin(va["boxes_n"], TRAIN_BOXES)
Xva, yva = nhwc(va["planes"][seen]), va["y"][seen]
Xbig, ybig = nhwc(va["planes"][~seen]), va["y"][~seen]  # logged only, never used to pick an epoch
w_pos, w_neg = 0.5 / ytr.mean(), 0.5 / (1 - ytr.mean())
print("devices:", jax.devices(), flush=True)
scores = {}

for arch in ARCHS:
    model, name = make(arch), arch + TAG + ("" if SEED == 0 else f"_seed{SEED}")
    lo, hi = PROGRESSIVE.get(arch, (None, None))
    params = model.init(jax.random.PRNGKey(SEED), jnp.zeros((1, 10, 10, 4)))
    n_params = int(sum(p.size for p in jax.tree_util.tree_leaves(params)))
    opt = optax.adam(optax.cosine_decay_schedule(1e-3, EPOCHS * (len(ytr) // 256)))  # one step per full batch
    opt_state = opt.init(params)

    def apply(p, x, n):
        return model.apply(p, x) if n is None else model.apply(p, x, steps=n)

    @partial(jax.jit, static_argnums=4)
    def step(params, opt_state, xb, yb, n):
        def loss_fn(p):
            w = jnp.where(yb == 1, w_pos, w_neg)
            return jnp.mean(w * optax.sigmoid_binary_cross_entropy(apply(p, xb, n), yb))

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    predict = jax.jit(lambda p, x, n: jax.nn.sigmoid(apply(p, x, n)), static_argnums=2)

    def predict_all(p, X, n=hi, tta=False, bs=2048):
        out = []
        for i in range(0, len(X), bs):
            xb = jnp.asarray(X[i:i + bs])
            s = sum(predict(p, sym(xb, k, f), n) for k, f in SYMS) / len(SYMS) if tta else predict(p, xb, n)
            out.append(np.asarray(s))
        return np.concatenate(out)

    rng, srng = np.random.default_rng(SEED), np.random.default_rng(1000 * SEED + 1)  # srng draws step counts, leaving rng's stream as before
    best, t0 = (-1.0, None, 0), time.time()
    for ep in range(EPOCHS):
        perm = rng.permutation(len(ytr))
        for i in range(0, len(perm) - 255, 256):
            idx = perm[i:i + 256]
            xb = np.rot90(Xtr[idx], rng.integers(4), axes=(1, 2))
            if rng.integers(2):
                xb = xb[:, :, ::-1, :]
            n = None if lo is None else int(srng.integers(lo, hi + 1))
            params, opt_state, _ = step(params, opt_state, jnp.asarray(np.ascontiguousarray(xb)), jnp.asarray(ytr[idx]), n)
        auc = roc_auc_score(yva, predict_all(params, Xva))
        if auc > best[0]:
            best = (auc, params, ep + 1)
        line = f"{name} epoch {ep + 1}: train-box val AUC {auc:.4f}"
        if (ep + 1) % 5 == 0 or ep + 1 == EPOCHS:  # the bigger-level check costs ~8% of an epoch, so only every 5th
            line += f", bigger-box val AUC {roc_auc_score(ybig, predict_all(params, Xbig)):.4f} (not used)"
        print(f"{line} ({time.time() - t0:.0f}s)", flush=True)

    open(os.path.join(OUT, "models", f"{name}.msgpack"), "wb").write(serialization.to_bytes(best[1]))
    json.dump(dict(arch=arch, seed=SEED, params=n_params, epochs=EPOCHS, best_epoch=best[2], train_boxes=TRAIN_BOXES, val_auc=round(best[0], 4),
                   lr="adam 1e-3, cosine decay to 0 over all epochs", train_steps=None if lo is None else [lo, hi],
                   train_seconds=round(time.time() - t0, 1), train_positions=len(ytr), device=str(jax.devices()[0])),
              open(os.path.join(OUT, "models", f"{name}.json"), "w"), indent=1)
    cols = {name: {}, f"{name}_tta": dict(tta=True)}
    if lo is not None:
        cols.update({f"{name}_s{n}": dict(n=n) for n in EXTRA_STEPS})
    for split in ("train", "val", "test"):
        X = nhwc((tr if split == "train" else va if split == "val" else load(DATA, "test"))["planes"])
        for c, kw in cols.items():
            scores.setdefault(split, {})[c] = predict_all(best[1], X, **kw)

for split, by_col in scores.items():
    os.makedirs(os.path.join(OUT, split), exist_ok=True)
    with open(os.path.join(OUT, split, "nets.csv"), "w") as f:
        f.write("row," + ",".join(by_col) + "\n")
        cols = list(by_col.values())
        f.writelines(f"{i}," + ",".join(f"{c[i]:.6g}" for c in cols) + "\n" for i in range(len(cols[0])))
print("saved", {n: json.load(open(os.path.join(OUT, "models", f"{n}.json")))["val_auc"] for n in (a + TAG + ("" if SEED == 0 else f"_seed{SEED}") for a in ARCHS)})
