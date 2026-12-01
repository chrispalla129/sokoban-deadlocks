# Proving vs. guessing Sokoban deadlocks

Can a pre-trained network tell a Sokoban player "this level is now unwinnable" as reliably as an exact
proof, while staying fast as levels get harder? This repo has everything needed to reproduce the study:
the level generator, exact state-space mapper and proof checks (Rust), the networks and evaluation
(Python/JAX), the trained weights, and the result files behind every number.

**Result.** The claim fails on false alarms and holds on speed. A cutoff tuned on 4-box levels flags
1.3% of winnable positions at 4 boxes but 6.0% at 8 (res64, 3 seeds), while the nets still rank
positions almost perfectly (AUC 0.999). Re-tuning the cutoff per box count fixes it, but needs exact
labels at every size. A cheap proof check (the "ladder": no small group of boxes can be solved alone)
catches 95% of just-lost positions at 8 boxes with zero false alarms, and ladder first + net is best.

## Layout

| Path | What it is |
|---|---|
| `soko/` | Rust crate: generator, exact mapper, sampler, proof checks (rules, ladder, search), big-board generator. `cargo test` checks it against the pilot. |
| `scoring/` | Python: nets (`nets.py`), training (`train_nets.py`), FAR AI DRC scoring (`drc.py`, `score_drc.py`), evaluation (`evaluate.py`, `evaluate_big.py`), timing, big-board checks. |
| `scaling_study/` | The original Python pilot (76 levels). The Rust tests use its levels and results as a regression baseline. |
| `web/` | The game in the browser, with live deadlock warnings (rules, ladder, res64, full search): `soko` compiled to WebAssembly. Play it at https://chrispalla129.github.io/sokoban-deadlocks/; build locally with `web/build.sh`, then serve `web/site/`. |
| `sokoban_game/` | Play Sokoban levels in Jumanji's viewer (`play_sokoban.py`). |
| `data/v2/` | The 10×10 validation and test splits (levels, sampled positions, proofs) and the full manifest. Training data is not included; rebuild it (below). |
| `results/` | Trained weights (`*/models/`), each net's per-position scores on validation and test (`*/val`, `*/test`), and every evaluation output (`eval-*/evaluation.csv`, `costs-pc/`, `tune-big10*/`). |

Run names: `v2-gpu` (cnn32, cnn64, res64, gated32, seed 0), `v2-seed1`/`v2-seed2` (res64 and cnn32, seeds 1–2),
`v2-gpu-big` (res128, res64x8), `v3-b456*` (res64 trained on 4–6 boxes, 3 seeds), `v1` (the DRC value and
linear-probe scores; the probe was fit on the 2,000-level training set).

## Setup

- Rust (edition 2024, so a recent stable toolchain). `soko/.cargo/config.toml` builds for the local CPU
  (`target-cpu=native`); remove it to build portable binaries.
- Python 3.12: `python3 -m venv scoring/.venv && scoring/.venv/bin/pip install -r scoring/requirements.txt`.
  A GPU helps for training and the big boards but isn't required.
- FAR AI's DRC(3,3) checkpoint is not included. It's on Hugging Face at `AlignmentResearch/learned-planner`,
  `drc33/bkynosqi/cp_2002944000` (Apache-2.0). Put its `cfg.json` and `model` in `scoring/drc_ckpt/`.
  It's only needed to redo the DRC rows (`score_drc.py`, `time_nets.py`).

```bash
cd soko && cargo build --release --examples && cargo test --release && cd ..
```

All commands below run from the repo root. `soko` means `soko/target/release/soko`, and `py` means
`scoring/.venv/bin/python -I`.

## Reproduce

**Re-run the evaluation from the included scores** (minutes, no GPU):

```bash
py scoring/evaluate.py data/v2 results/eval-v2-hybrid-rerun results/v1:drc,drc_probe results/v2-gpu:cnn32,res64,res64_tta results/v2-gpu-big:res128
```

**From scratch.** Everything is deterministic from seeds. The included `data/v2` and `results/` folders are reference copies: move them aside, or change the output paths below, before rebuilding.

1. Datasets. `v2` has 20,000 four-box training levels; validation and test are 360 and 200 levels at 4–8 boxes.
   `v1` is the same with 2,000 training levels (used for the DRC probe); `v3` trains on 4–6 boxes.
   ```bash
   soko build --out data/v2 --train 20000 && soko sample --data data/v2 && soko prove --data data/v2
   soko build --out data/v1 && soko sample --data data/v1
   soko build --out data/v3 --train 6667 --train-boxes 4,5,6 --mem-gb 16 && soko sample --data data/v3
   ```
2. Train the nets (30 epochs each; writes weights and per-position scores):
   ```bash
   py scoring/train_nets.py data/v2 results/v2-gpu 30 res64,cnn64,cnn32,gated32
   py scoring/train_nets.py data/v2 results/v2-seed1 30 res64,cnn32 1
   py scoring/train_nets.py data/v2 results/v2-seed2 30 res64,cnn32 2
   py scoring/train_nets.py data/v2 results/v2-gpu-big 30 res64x8,res128
   py scoring/train_nets.py data/v3 results/v3-b456 30 res64
   py scoring/train_nets.py data/v3 results/v3-b456-seed1 30 res64 1
   py scoring/train_nets.py data/v3 results/v3-b456-seed2 30 res64 2
   py scoring/score_drc.py data/v1 results/v1
   ```
3. Evaluate. Cutoffs are set on validation so at most 1% of winnable positions are flagged, either once on
   4-box levels (fixed) or per box count; intervals are 1,000 bootstrap draws over levels.
   ```bash
   py scoring/evaluate.py data/v2 results/eval-v2-hybrid results/v1:drc,drc_probe results/v2-gpu:cnn32,res64,res64_tta results/v2-gpu-big:res128
   py scoring/evaluate.py data/v2 results/eval-v2-seedmean results/v2-gpu:res64,res64_tta,cnn32 results/v2-seed1:res64_seed1,res64_seed1_tta,cnn32_seed1 results/v2-seed2:res64_seed2,res64_seed2_tta,cnn32_seed2
   py scoring/evaluate.py data/v2 results/eval-v2-gated results/v2-gpu:gated32_s8,gated32,gated32_s24,gated32_s32,gated32_tta
   py scoring/evaluate.py data/v2 results/eval-v3-b456 results/v2-gpu:res64,res64_tta results/v2-seed1:res64_seed1,res64_seed1_tta results/v2-seed2:res64_seed2,res64_seed2_tta results/v3-b456:res64_b456,res64_b456_tta results/v3-b456-seed1:res64_b456_seed1,res64_b456_seed1_tta results/v3-b456-seed2:res64_b456_seed2,res64_b456_seed2_tta
   ```
4. Cost per check (proofs on one CPU thread; nets on CPU and GPU):
   ```bash
   soko cost --data data/v2 --out results/costs-pc
   py scoring/time_nets.py data/v2 results/costs-pc results/v1/models/drc_probe.json results/v2-gpu/models:cnn32,res64 results/v2-gpu-big/models:res128
   py scoring/summarize_costs.py data/v2 results/costs-pc
   ```
5. Bigger boards (25×25 and 50×50, labels from proofs, nets unchanged). `scoring/run_big2.sh` builds the
   10×10, 25×25 and 50×50 splits with `soko big` and scores them with `evaluate_big.py` into `results/eval-big2`
   (about an hour on 16 cores, mostly the 50×50 test split). `scoring/compare_big.py` compares it with the
   first generator's run in `results/eval-big`.
6. How easy the big-board positions are: `scoring/tune_big10.sh <new dir> 200 [boxes]` runs the study's own
   uniform sampler on the big generator's 10×10 levels and scores both (outputs in `results/tune-big10*`).

Every `evaluation.csv` column is described at the top of `scoring/evaluate.py`; `evaluate_big.py`,
`soko/src/big.rs` and `soko/src/sample.rs` document the big-board and sampling groups the same way.
