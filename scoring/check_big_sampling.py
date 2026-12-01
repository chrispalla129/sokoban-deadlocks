"""Same nets, same fixed 10x10 cutoffs, on (a) the study's 4-box test set and (b) the big generator's 10x10 levels
sampled with the study's sampler (soko sample). Separates 'easier boards' from 'easier position sampling'.
usage (from the project folder): scoring/.venv/bin/python -I scoring/check_big_sampling.py data/big/s10-study-sampled
The study-sampled set: manifest + levels copied from data/big/s10/test, then `soko sample --data data/big/s10-study-sampled`.
"""
import csv, re, sys
import jax, jax.numpy as jnp, numpy as np
from flax import serialization
sys.path.insert(0, "scoring")
from nets import make
from positions import load

NETS = {"res64": "results/v2-gpu/models", "res64_seed1": "results/v2-seed1/models", "res64_seed2": "results/v2-seed2/models",
        "cnn32": "results/v2-gpu/models", "cnn32_seed1": "results/v2-seed1/models", "gated32": "results/v2-gpu/models"}
cut = {}
for p in ("results/eval-v2-seeds/evaluation.csv", "results/eval-v2-gated/evaluation.csv", "results/eval-v2/evaluation.csv"):
    for r in csv.DictReader(open(p)):
        if r["mode"] == "fixed" and r["boxes"] == "4" and r["detector"] in NETS and r["detector"] not in cut and r["cutoff"] != "nan":
            c = float(r["cutoff"]); cut[r["detector"]] = np.log(c) - np.log1p(-c)
assert set(NETS) <= set(cut), set(NETS) - set(cut)

def score(name, X):
    model = make(re.sub(r"(_seed\d+)?$", "", name))
    params = serialization.from_bytes(model.init(jax.random.PRNGKey(0), jnp.zeros((1, 10, 10, 4))), open(f"{NETS[name]}/{name}.msgpack", "rb").read())
    f = jax.jit(lambda x: model.apply(params, x))
    return np.concatenate([np.asarray(f(jnp.asarray(X[i:i + 512]))) for i in range(0, len(X), 512)])

sets = {}
for label, data in (("study 4-box", "data/v2"), ("big-gen 10x10", sys.argv[1])):
    d = load(data, "test")
    keep = d["boxes_n"] == 4
    sets[label] = ({k: v[keep] for k, v in d.items()}, d["planes"][keep].transpose(0, 2, 3, 1).astype(np.float32))
G = ("winnable", "last_winnable", "as_played", "just_lost", "rules_miss")
print(f"{'set':14s} {'net':12s} " + " ".join(f"{g:>13s}" for g in G) + "   (winnable groups: % flagged; deadlocked: % caught)")
for label, (d, X) in sets.items():
    for name in NETS:
        s = score(name, X) > cut[name]
        cells = []
        for g in G:
            m = d["group"] == g
            if g == "as_played":  # mixed; report false alarms on its winnable rows
                m &= d["y"] == 0
            cells.append(f"{100 * s[m].mean():12.2f}%")
        print(f"{label:14s} {name:12s} " + " ".join(cells), flush=True)
    print(f"{label:14s} rows: " + ", ".join(f"{g} {(d['group'] == g).sum()}" for g in G))
