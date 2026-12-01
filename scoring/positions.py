"""Load <data>/<split>/positions.csv (written by `soko sample`) as model inputs.

load() returns a dict of numpy arrays, one entry per positions.csv row, in file order:
  level, group (str), boxes_n (box count), y (1 = deadlocked), player (cell r*10+c),
  planes (n, 4, 10, 10) uint8 = wall, goal, box, player-reachable floor (the small nets' input)
rgb() renders planes + player as the 10x10 RGB frames FAR AI's network was trained on.
"""
import csv

import numpy as np

from drc import COLORS

W = 10
COL = {k: np.array(v, np.uint8) for k, v in COLORS.items()}


def parse_levels(path):
    levels, name, rows = {}, None, []
    for line in open(path):
        if line.startswith(";"):
            if rows:
                levels[name] = rows
            name, rows = line[1:].strip(), []
        elif line.startswith("#"):
            rows.append(line.rstrip("\n").ljust(W))
    if rows:
        levels[name] = rows
    return levels


def mask(rows, chars):
    return sum(1 << (r * W + c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch in chars)


def region(floor, boxes, start):
    free, reg = floor & ~boxes, 1 << start
    while True:
        nxt = reg | (((reg << 1) | (reg >> 1) | (reg << W) | (reg >> W)) & free)
        if nxt == reg:
            return reg
        reg = nxt


def to_bits(x):
    return np.unpackbits(np.frombuffer(x.to_bytes(13, "little"), np.uint8), bitorder="little")[:W * W]


def load(data, split):
    boxes_n = {r["id"]: int(r["boxes"]) for r in csv.DictReader(open(f"{data}/manifest.csv")) if r["status"] == "kept"}
    rows = list(csv.DictReader(open(f"{data}/{split}/positions.csv")))
    levels = {}
    for b in sorted({boxes_n[r["level"]] for r in rows}):
        for lid, g in parse_levels(f"{data}/{split}/boxes{b}.txt").items():
            levels[lid] = (mask(g, "#"), mask(g, ".*+"), ((1 << W * W) - 1) & ~mask(g, "#"))
    planes = np.empty((len(rows), 4, W * W), np.uint8)
    for i, r in enumerate(rows):
        walls, goals, floor = levels[r["level"]]
        bx, p = int(r["boxes"], 16), int(r["player"])
        for ch, m in enumerate((walls, goals, bx, region(floor, bx, p))):
            planes[i, ch] = to_bits(m)
    return dict(
        level=np.array([r["level"] for r in rows]),
        group=np.array([r["group"] for r in rows]),
        boxes_n=np.array([boxes_n[r["level"]] for r in rows]),
        y=np.array([int(r["deadlocked"]) for r in rows], np.uint8),
        player=np.array([int(r["player"]) for r in rows]),
        planes=planes.reshape(-1, 4, W, W),
    )


def rgb(planes, player):
    walls, goals, boxes = (planes[:, i].astype(bool) for i in range(3))
    n = len(planes)
    obs = np.empty((n, W, W, 3), np.uint8)
    obs[:] = COL["floor"]
    obs[goals] = COL["target"]
    obs[boxes & ~goals] = COL["box"]
    obs[boxes & goals] = COL["box_on_target"]
    obs[walls] = COL["wall"]
    r, c, idx = player // W, player % W, np.arange(n)
    obs[idx, r, c] = np.where(goals[idx, r, c][:, None], COL["player_on_target"], COL["player"])
    return obs
