"""Train a small deadlock detector on 4-box levels and save its weights.

usage: python3 -I train_save.py <nets.py> <train.npz> <arch> <out_dir> [epochs]
"""
import importlib.util
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from sklearn.metrics import roc_auc_score

spec = importlib.util.spec_from_file_location("nets", sys.argv[1])
N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N)
tr = np.load(sys.argv[2])
ARCH, OUT = sys.argv[3], sys.argv[4]
EPOCHS = int(sys.argv[5]) if len(sys.argv) > 5 else 12
os.makedirs(OUT, exist_ok=True)

X = tr["X"].transpose(0, 2, 3, 1).astype(np.float32)
nlev = int(tr["level"].max()) + 1
is_val = tr["level"] >= nlev - 8
Xtr, ytr = X[~is_val], tr["y"][~is_val].astype(np.float32)
Xva, yva = X[is_val], tr["y"][is_val]

model = N.make(ARCH)
params = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 10, 10, 4)))
nparams = int(sum(p.size for p in jax.tree_util.tree_leaves(params)))
w_pos, w_neg = 0.5 / ytr.mean(), 0.5 / (1 - ytr.mean())
opt = optax.adam(1e-3)
opt_state = opt.init(params)


@jax.jit
def step(params, opt_state, xb, yb):
    def loss_fn(p):
        logits = model.apply(p, xb)
        w = jnp.where(yb == 1, w_pos, w_neg)
        return jnp.mean(w * optax.sigmoid_binary_cross_entropy(logits, yb))

    loss, grads = jax.value_and_grad(loss_fn)(params)
    updates, opt_state = opt.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss


predict = jax.jit(lambda p, x: jax.nn.sigmoid(model.apply(p, x)))


def predict_all(p, X, bs=2048):
    return np.concatenate([np.asarray(predict(p, jnp.asarray(X[i:i + bs]))) for i in range(0, len(X), bs)])


rng = np.random.default_rng(0)
best = (-1.0, None, 0)
t0 = time.time()
for ep in range(EPOCHS):
    perm = rng.permutation(len(ytr))
    for i in range(0, len(perm) - 255, 256):
        idx = perm[i:i + 256]
        xb = np.rot90(Xtr[idx], rng.integers(4), axes=(1, 2))
        if rng.integers(2):
            xb = xb[:, :, ::-1, :]
        params, opt_state, _ = step(params, opt_state, jnp.asarray(np.ascontiguousarray(xb)), jnp.asarray(ytr[idx]))
    auc = roc_auc_score(yva, predict_all(params, Xva))
    if auc > best[0]:
        best = (auc, params, ep + 1)
    print(f"{ARCH} epoch {ep + 1}: val AUC {auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
open(os.path.join(OUT, f"{ARCH}.msgpack"), "wb").write(serialization.to_bytes(best[1]))
json.dump({"arch": ARCH, "params": nparams, "best_epoch": best[2], "val_auc": round(best[0], 4),
           "train_seconds": round(time.time() - t0, 1), "trained_on": "40 four-box levels (8 more for validation)"},
          open(os.path.join(OUT, f"{ARCH}.json"), "w"), indent=1)
print("saved", ARCH, best[0], best[2])
