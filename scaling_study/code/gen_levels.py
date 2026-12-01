"""Generate Boxoban-style 10x10, 4-box levels with gym-sokoban's reverse-play
generator (the I2A / Boxoban 'unfiltered' procedure). Writes Boxoban text format.

usage: python3 -I gen_levels.py <path/to/room_utils.py> <out.txt> <seed_start> <count>
"""
import importlib.util
import random
import sys
import time

import numpy as np

room_utils_path, out_path, seed_start, count = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
NUM_BOXES = int(sys.argv[5]) if len(sys.argv) > 5 else 4
NUM_STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else 34
spec = importlib.util.spec_from_file_location("room_utils", room_utils_path)
ru = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ru)


def to_text(structure, state):
    rows = []
    for r in range(structure.shape[0]):
        row = []
        for c in range(structure.shape[1]):
            s, x = int(structure[r, c]), int(state[r, c])
            if s == 0:
                ch = '#'
            elif x == 5:
                ch = '@' if s != 2 else '+'
            elif x in (3, 4):
                ch = '$' if s != 2 else '*'
            elif s == 2:
                ch = '.'
            else:
                ch = ' '
            row.append(ch)
        rows.append(''.join(row))
    return rows


with open(out_path, 'w') as f:
    made = 0
    seed = seed_start
    while made < count:
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.time()
        try:
            structure, state, _ = ru.generate_room(dim=(10, 10), p_change_directions=0.35,
                                                   num_steps=NUM_STEPS, num_boxes=NUM_BOXES, tries=4)
        except (RuntimeError, RuntimeWarning) as e:
            print(f"seed {seed}: skipped ({e})", flush=True)
            seed += 1
            continue
        rows = to_text(structure, state)
        f.write(f"; {seed}\n" + "\n".join(rows) + "\n\n")
        f.flush()
        print(f"seed {seed}: ok in {time.time() - t0:.1f}s", flush=True)
        made += 1
        seed += 1
