"""Reading the game recordings written by scripts/record_rollouts.py.

The key unit is an incoming pass: the stretch during which the ball, moving towards the agent, crosses the
agent's half (WINDOW_START <= x < WINDOW_END, exactly where the fog lies). Defining passes by position rather
than by visibility gives the same window on every view, so models trained on different views compare directly.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINDOW_START = 42.0   # the fog's first column (and the court's midline)
WINDOW_END = 72.0     # the fog's last column + 1; the agent's paddle starts at 73


def load(path: str | Path) -> tuple[dict, dict]:
    """(arrays, meta) for a recording; path may name the .npz, the .json or the common stem."""
    stem = str(path).removesuffix(".npz").removesuffix(".json")
    with np.load(stem + ".npz") as data:
        arrays = {key: data[key] for key in data.files}
    meta = json.loads(Path(stem + ".json").read_text())
    return arrays, meta


@dataclass
class Pass:
    game: int
    rows: np.ndarray        # row indices of the pass's steps in the recording, in time order
    entry_vy: float         # vertical speed (pixels per step) just before entering; NaN if the ball was not seen
    hidden: np.ndarray      # per step: ball not on the model's frame


def incoming_passes(arrays: dict, min_steps: int = 3) -> list[Pass]:
    """All incoming passes through the window with at least min_steps steps."""
    x, y, game = arrays["ball_x"], arrays["ball_y"], arrays["game"]
    passes = []
    n = len(x)
    i = 1
    while i < n:
        inside = not np.isnan(x[i]) and WINDOW_START <= x[i] < WINDOW_END   # x is NaN where the ball was not located
        moving_in = not np.isnan(x[i - 1]) and x[i] > x[i - 1] and game[i] == game[i - 1]
        if inside and moving_in and not (WINDOW_START <= x[i - 1] < WINDOW_END):
            j = i
            while (j + 1 < n and game[j + 1] == game[i] and not np.isnan(x[j + 1])
                   and WINDOW_START <= x[j + 1] < WINDOW_END and x[j + 1] >= x[j]):
                j += 1
            rows = np.arange(i, j + 1)
            if len(rows) >= min_steps:
                vy = y[i] - y[i - 1] if not np.isnan(y[i - 1]) else np.nan
                passes.append(Pass(int(game[i]), rows, float(vy), ~arrays["visible"][rows]))
            i = j + 1
        else:
            i += 1
    return passes
