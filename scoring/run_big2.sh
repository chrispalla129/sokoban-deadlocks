#!/bin/bash
# new-generator big splits (same seeds as data/big), then GPU scoring into results/eval-big2
cd "$(dirname "$0")/.."  # repo root
B=soko/target/release/soko
split() { # size boxes ladder
  $B big --size $1 --boxes $2 --ladder $3 --budget 0 --seeds $(($1 * 1000000 + 200000))..$(($1 * 1000000 + 200040)) --out data/big2/s$1/val --threads 16 &&
  $B big --size $1 --boxes $2 --ladder $3 --budget 100000 --seeds $(($1 * 1000000 + 300000))..$(($1 * 1000000 + 300040)) --out data/big2/s$1/test --threads 16
}
if split 10 4 3 && split 25 30 3 && split 50 120 2; then echo "build ok $(date)"; else echo "build failed $(date)"; exit 1; fi
cd scoring
export XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv/bin/python -I evaluate_big.py ../data/big2 ../results/eval-big2 ../results/eval-v3-b456/evaluation.csv,../results/eval-v2-seedmean/evaluation.csv,../results/eval-v2-gated/evaluation.csv,../results/eval-v2-hybrid/evaluation.csv ../results/v2-gpu/models:res64,cnn32,gated32 ../results/v2-seed1/models:res64_seed1,cnn32_seed1 ../results/v2-seed2/models:res64_seed2,cnn32_seed2 ../results/v3-b456/models:res64_b456 ../results/v3-b456-seed1/models:res64_b456_seed1 ../results/v3-b456-seed2/models:res64_b456_seed2 ../results/v2-gpu-big/models:res128 > ../results/eval-big2.log 2>&1
echo "scoring exit $? $(date)"
