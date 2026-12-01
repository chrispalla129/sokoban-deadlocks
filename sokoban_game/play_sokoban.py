"""Play Jumanji's Sokoban in its built-in viewer, with the keyboard. Jumanji itself is used unchanged.

Keys: arrow keys or WASD move · u undo · r restart the level · n next level · q quit
Mouse: click a square above, below, left or right of the player to step that way.
If keys do nothing, click on the board once (gives the window keyboard focus), or run with --debug
to print every key the window receives.

Examples:
  python play_sokoban.py                                   # Boxoban test levels (small download on first run)
  python play_sokoban.py --dataset medium-test             # harder Boxoban levels
  python play_sokoban.py --levels ../scaling_study/levels/levels_a.txt
  python play_sokoban.py --levels ../scaling_study/levels/levels_a.txt --index 3
"""
import argparse
import itertools
import math
import os
import sys
import traceback

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt

from jumanji.environments import Sokoban
from jumanji.environments.routing.sokoban.constants import BOX, TARGET
from jumanji.environments.routing.sokoban.generator import (
    Generator,
    HuggingFaceDeepMindGenerator,
    convert_level_to_array,
)
from jumanji.environments.routing.sokoban.types import State

# Jumanji's action order (constants.MOVES): 0 up, 1 right, 2 down, 3 left
ACTIONS = {"up": 0, "w": 0, "right": 1, "d": 1, "down": 2, "s": 2, "left": 3, "a": 3}
DATASETS = ["unfiltered-test", "unfiltered-valid", "unfiltered-train", "medium-test", "medium-train", "hard"]
HELP = "arrows / WASD or click beside the player   ·   u undo   ·   r restart   ·   n next level   ·   q quit"


def give_keyboard_focus(canvas):
    """Ask the window toolkit to send key presses to the board."""
    try:
        canvas.setFocus()  # Qt
    except AttributeError:
        try:
            canvas.get_tk_widget().focus_force()  # Tk
        except Exception:
            pass


def read_levels(path):
    """Boxoban text format: a '; name' line followed by the level's rows."""
    levels, name, rows = [], None, []
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith(";"):
            if rows:
                levels.append((name, rows))
            name, rows = line[1:].strip(), []
        elif line.strip():
            rows.append(line.ljust(10)[:10])
    if rows:
        levels.append((name, rows))
    return levels


class LevelFileGenerator(Generator):
    """A Jumanji level generator that serves the levels in a Boxoban-format text file."""

    def __init__(self, path):
        super().__init__()
        levels = read_levels(path)
        keep = [(n, r) for n, r in levels if "".join(r).count("$") == 4]
        if len(keep) < len(levels):
            print(f"Skipped {len(levels) - len(keep)} level(s) that don't have exactly 4 boxes: Jumanji's "
                  "Sokoban assumes 4 boxes and would call a bigger level solved once 4 boxes are on goals.")
        if not keep:
            sys.exit(f"No 4-box levels in {path}.")
        self.names = [n for n, _ in keep]
        grids = [convert_level_to_array(r) for _, r in keep]
        self._fixed_grids = jnp.stack([g[0] for g in grids])
        self._variable_grids = jnp.stack([g[1] for g in grids])

    def level(self, i, key):
        var = self._variable_grids[i]
        return State(key=key, fixed_grid=self._fixed_grids[i], variable_grid=var,
                     agent_location=self.get_agent_coordinates(var), step_count=jnp.array(0, jnp.int32))

    def __call__(self, key):
        key, sub = jax.random.split(key)
        return self.level(jax.random.randint(sub, (), 0, len(self.names)), key)


class Game:
    """Keyboard play on top of Jumanji's environment and viewer."""

    def __init__(self, env, next_level, debug=False):
        self.env = env
        self.step = jax.jit(env.step)
        self.next_level = next_level
        self.debug = debug
        self.load()

    def load(self):
        self.start, self.label = self.next_level()
        self.state, self.history, self.solved = self.start, [], False
        self.show()

    def show(self):
        self.env.render(self.state)  # Jumanji's own matplotlib viewer
        fig = plt.figure("Sokoban")
        on_goals = int(jnp.sum((self.state.fixed_grid == TARGET) & (self.state.variable_grid == BOX)))
        status = "Solved!  Press n for the next level." if self.solved else f"boxes on goals {on_goals}/4"
        fig.suptitle(f"{self.label}   ·   moves {len(self.history)}   ·   {status}", fontsize=13)
        fig.supxlabel(HELP, fontsize=10, color="#555555")
        fig.canvas.draw_idle()

    def move(self, action):
        if self.solved:
            return
        new_state, _ = self.step(self.state, jnp.int32(action))
        if bool(jnp.any(new_state.variable_grid != self.state.variable_grid)):  # ignore bumps into walls
            self.history.append(self.state)
            self.state = new_state
            self.solved = bool(self.env.level_complete(new_state))
            self.show()

    def on_click(self, event):
        give_keyboard_focus(event.canvas)
        if event.inaxes is None or event.xdata is None:
            return
        # Jumanji's viewer draws grid cell (row, col) at x in [col, col+1], y in [9-row, 10-row]
        row, col = 9 - math.floor(event.ydata), math.floor(event.xdata)
        r0, c0 = (int(v) for v in self.state.agent_location)
        dr, dc = row - r0, col - c0
        if self.debug:
            print(f"click on row {row}, col {col} (player at {r0}, {c0})", flush=True)
        if dr == 0 and dc == 0:
            return
        try:
            self.move((0 if dr < 0 else 2) if abs(dr) >= abs(dc) else (3 if dc < 0 else 1))
        except Exception:
            traceback.print_exc()

    def on_key(self, event):
        if self.debug:
            print(f"key event: {event.key!r}", flush=True)
        try:
            self.handle_key((event.key or "").lower().split("+")[-1])  # "shift+up" -> "up"
        except Exception:
            traceback.print_exc()

    def handle_key(self, key):
        if key in ACTIONS:
            self.move(ACTIONS[key])
        elif key in ("u", "backspace") and self.history:
            self.state, self.solved = self.history.pop(), False
            self.show()
        elif key == "r":
            self.state, self.history, self.solved = self.start, [], False
            self.show()
        elif key == "n":
            self.load()
        elif key in ("q", "escape"):
            plt.close("all")


def build_game(args):
    for name in list(plt.rcParams):  # free the keys matplotlib binds by default (s = save, q = quit, ...)
        if name.startswith("keymap."):
            plt.rcParams[name] = []
    plt.rcParams["toolbar"] = "None"  # no pan/zoom toolbar: it can take keyboard focus and mouse clicks
    if args.levels:
        gen = LevelFileGenerator(args.levels)
        env = Sokoban(generator=gen, time_limit=1_000_000)
        order = itertools.count(args.index or 0)

        def next_level():
            i = next(order) % len(gen.names)
            return gen.level(i, jax.random.PRNGKey(i)), f"{os.path.basename(args.levels)} #{i} (level {gen.names[i]})"
    else:
        env = Sokoban(generator=HuggingFaceDeepMindGenerator(args.dataset, proportion_of_files=1),
                      time_limit=1_000_000)
        reset = jax.jit(env.reset)
        keys = iter(jax.random.split(jax.random.PRNGKey(args.seed), 100_000))
        count = itertools.count(1)

        def next_level():
            state, _ = reset(next(keys))
            return state, f"Boxoban {args.dataset}, level {next(count)}"
    game = Game(env, next_level, debug=getattr(args, "debug", False))
    canvas = plt.figure("Sokoban").canvas
    # matplotlib keeps only weak references to bound-method callbacks, so the game must stay referenced
    # for as long as the window is open, or its key and click handlers silently disappear.
    canvas.figure.sokoban_game = game
    canvas.mpl_connect("key_press_event", game.on_key)
    canvas.mpl_connect("button_press_event", game.on_click)
    canvas.mpl_connect("figure_enter_event", lambda event: give_keyboard_focus(event.canvas))
    give_keyboard_focus(canvas)
    return game


def main():
    p = argparse.ArgumentParser(description="Play Jumanji's Sokoban with its built-in viewer.")
    p.add_argument("--levels", help="Boxoban-format level file with 4-box levels, e.g. "
                                    "../scaling_study/levels/levels_a.txt")
    p.add_argument("--index", type=int, default=0, help="level to start from in --levels (0-based)")
    p.add_argument("--dataset", default="unfiltered-test", choices=DATASETS,
                   help="Boxoban split to play when --levels is not given (downloaded once, then cached)")
    p.add_argument("--seed", type=int, default=0, help="random seed for picking Boxoban levels")
    p.add_argument("--debug", action="store_true", help="print every key press and click the window receives")
    args = p.parse_args()
    if matplotlib.get_backend().lower() in ("agg", "pdf", "ps", "svg", "cairo", "template"):
        sys.exit("matplotlib has no window backend here. Install one: `pip install PyQt6` "
                 "(in requirements.txt), or your system's Tk package.")
    game = build_game(args)  # keep a reference while the window is open
    plt.show()
    return game


if __name__ == "__main__":
    main()
