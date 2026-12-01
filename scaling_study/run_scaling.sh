#!/usr/bin/env bash
# Box-count scaling study: proof-based vs learned deadlock checks on Sokoban (4-8 boxes, 10x10).
# Run from this folder. Needs python3 with jax, flax, optax, numpy, scipy, scikit-learn, matplotlib.
# FAR AI's DRC(3,3) checkpoint (HF AlignmentResearch/learned-planner, drc33/bkynosqi/cp_2002944000, Apache-2.0)
# goes in drc_ckpt/model (not included here).
# The levels in levels/ came from gym-sokoban's reverse-play generator via code/gen_levels.py
# (seed in each ";" header; seeds that failed to generate were skipped):
#   python3 -I code/gen_levels.py <gym_sokoban/envs/room_utils.py> <out.txt> <seed_start> <count> <boxes> <steps>
#   4 boxes: steps 34 (levels_a 1000+, levels_b 2000+, train_a 4000+, train_b 5000+)   5: steps 40 (gen5 8000+)
#   6: steps 45 (levels6 3000+, gen6 3100+)   7: steps 48 (gen7 9000+)   8: steps 50 (levels8_a 6000+, levels8_b 7000+, gen8 7100+)
set -euo pipefail
C=code; L=levels; M=models; R=results
mkdir -p "$M" "$R"

# 1. Labeled 4-box training data (40 training + 8 validation levels). It trains the small nets and the probe on FAR
#    AI's network, and the 8 validation levels fix every learned check's alarm cutoff.
#    models/ already holds the trained small nets; uncomment the two train_save lines to retrain them.
python3 -I $C/cnn_data.py $C/pilot.py $C/ladder_pilot.py $R/train4.npz train $L/train_a.txt $L/train_b.txt
# python3 -I $C/train_save.py $C/nets.py $R/train4.npz tied32 $M 12
# python3 -I $C/train_save.py $C/nets.py $R/train4.npz cnn32 $M 12

# 2. Exact labels, proof costs and DRC scores per level (4M-state mapping budget). Sampling uses one random
#    stream per process, so these are the exact process splits behind results/ (the run was resumed once).
python3 -I $C/scale_run.py $C drc_ckpt/model $R/scale_A.jsonl 4000000 600 \
  $L/levels_a.txt $L/levels_b.txt $L/gen5.txt $L/levels6.txt $L/gen6.txt &
python3 -I $C/scale_run.py $C drc_ckpt/model $R/scale_B.jsonl 4000000 600 $L/gen7.txt:0,1,2,3,4,5,6,7,8 &
wait
python3 -I $C/scale_run.py $C drc_ckpt/model $R/scale_B2.jsonl 4000000 600 $L/gen7.txt:9,10,11,12,13,14 &
python3 -I $C/scale_run.py $C drc_ckpt/model $R/scale_C.jsonl 4000000 600 $L/gen8.txt $L/levels8_b.txt:0,1,2 &
wait
python3 -I $C/scale_run.py $C drc_ckpt/model $R/scale_C2.jsonl 4000000 600 $L/levels8_a.txt $L/levels8_b.txt:3

# 3. Score the same states with the small nets, time every check on an otherwise idle machine.
python3 -I $C/score_nets.py $C $M $L $R/scale_all.jsonl \
  $R/scale_A.jsonl $R/scale_B.jsonl $R/scale_B2.jsonl $R/scale_C.jsonl $R/scale_C2.jsonl
python3 -I $C/timing_pass.py $C drc_ckpt/model $M $L $R/scale_all.jsonl $R/timing.json 5

# 4. How every check is scored (details in code/probe_eval.py):
#    AUC, per level: chance a random deadlocked position scores above a random winnable one (ties count half);
#        reported as the median over levels per box count, and pooled over all levels of a box count.
#    False alarms: one cutoff per learned check, chosen on the 8 held-out 4-box validation levels so that at most 1%
#        of their winnable positions are flagged, then frozen for every test level; false-alarm rate = winnable
#        positions flagged, catch rate = deadlocked positions flagged. Proof checks only flag what they prove, so
#        their false-alarm rate is 0 and their catch rate is the share they prove.
#    This step also trains the probe that reads FAR AI's network as P(deadlocked), and adds its scores to
#    scale_all.jsonl (rewritten in place), plus fixed_cutoff.csv and probe_and_cutoffs.json.
python3 -I $C/probe_eval.py $C drc_ckpt/model $M $L $R/train4.npz $R/scale_all.jsonl $R
python3 -I $C/scale_summary.py $R/scale_all.jsonl $R/timing.json $R 4000000 $R/fixed_cutoff.csv

# 5. Spot-check labels against an independent best-first search.
python3 -I $C/verify_scale.py $C $R/scale_all.jsonl $L
