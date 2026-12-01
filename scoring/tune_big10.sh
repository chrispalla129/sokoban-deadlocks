#!/bin/bash
# 10x10 levels from the current `soko big`, compared with the old study's levels and its uniform sampling.
# usage (from the project folder): scoring/tune_big10.sh <new out_dir> [test levels, default 200] [boxes, default 4]
set -e
D=${1:?usage: scoring/tune_big10.sh <new out_dir> [levels]}; N=${2:-200}; K=${3:-4}; B=soko/target/release/soko
[ -e "$D" ] && { echo "$D exists; pick a new folder" >&2; exit 1; }
mkdir -p $D/study/test
$B big --size 10 --boxes $K --ladder 3 --budget 0 --seeds 10300000..$((10300000 + N)) --out $D/s10/test --threads 16 2>/dev/null
cp $D/s10/test/levels.txt $D/study/test/boxes$K.txt
$B map $D/study/test/boxes$K.txt > $D/map.jsonl 2>/dev/null
python3 - $D $K <<'PY'
import csv, json, statistics as st, sys
D, K = sys.argv[1], sys.argv[2]
seed = {r["id"]: r["seed"] for r in csv.DictReader(open(f"{D}/s10/test/levels.csv"))}
m = [json.loads(l) for l in open(f"{D}/map.jsonl")]
with open(f"{D}/study/manifest.csv", "w") as f:  # the layout `soko sample` reads
    f.write("id,split,boxes,seed,status,states\n")
    for r in sorted(m, key=lambda r: r["level"]):
        f.write(f'{r["level"]},test,{K},{seed[r["level"]]},kept,{r["states"]}\n')
q = lambda k: st.median(r[k] for r in m)
old = [r for r in csv.DictReader(open("data/v2/manifest.csv")) if r["split"] == "test" and r["status"] == "kept" and r["boxes"] == K]
print(f"{len(m)} levels, {K} boxes: median positions {q('states')}, winnable {q('solvable')}, floor {q('floor')} (old study's test levels: positions {st.median(int(r['states']) for r in old)}, floor {st.median(int(r['floor']) for r in old)})")
PY
$B sample --data $D/study --threads 16 2>/dev/null
soko/target/release/examples/oracle $D/s10/test > $D/oracle.csv
scoring/.venv/bin/python -I scoring/tune_big10.py $D 2>&1 | grep -v "^WARNING\|^I0000\|TfrtCpu\|xla_bridge"
