"""Figure `agents` (Fig. 2, fig:agents; results/figures/agents.pdf): schematic of the three agents (one row
each), drawn from the code in src/pong_rl/models.py.

    uv run python scripts/paper_figures/fig_agents.py

Needs no result file. Parameter counts are computed here by instantiating each model (6 actions, as
ALE/Pong-v5's minimal action set), so the figure cannot drift from the code.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *  # noqa: E402,F401,F403

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from pong_rl.models import (CONV_GRID, LSTM_HIDDEN_SIZE, ATTENTION_HEADS, READOUT_SIZE,  # noqa: E402
                            make_agent)
from pong_rl.train import FRAME_STACK  # noqa: E402


class _Spaces:
    def __init__(self, frames: int):
        self.single_observation_space = gym.spaces.Box(0, 255, (frames, 84, 84), np.uint8)
        self.single_action_space = gym.spaces.Discrete(6)


def parameters(arch: str) -> int:
    model = make_agent(arch, _Spaces(FRAME_STACK[arch]))
    return sum(p.numel() for p in model.parameters())


# Columns (x centre, width) in inches; every row uses the same grid so the blocks line up.
X = {"input": (0.56, 0.26), "conv": (0.88, 0.24), "map": (1.175, 0.21), "attn": (1.655, 0.58),
     "fc": (2.22, 0.24), "lstm": (2.59, 0.30), "heads": (3.04, 0.20)}
BOX_H = 0.26
ATTN_H = 0.36
# A few cells of the 7x7 map drawn darker: an illustrative attention spot (softmax weights over the 49 cells).
ATTENDED = {(4, 2): 1.0, (5, 2): 0.65, (4, 3): 0.65, (5, 3): 0.4, (3, 2): 0.35}
ARROW = dict(arrowstyle="-|>", color=INK_2, lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0)


def tint(colour: str, alpha: float):
    r, g, b, _ = to_rgba(colour)
    return (1 - alpha + alpha * r, 1 - alpha + alpha * g, 1 - alpha + alpha * b)


def box(ax, column, y, text, colour, memory=False, fontsize=7, h=BOX_H):
    x, w = X[column]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.03",
                                facecolor=tint(colour, 0.30 if memory else 0.07), edgecolor=colour,
                                linewidth=1.1 if memory else 0.6, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=INK, linespacing=0.95, zorder=3,
            fontweight="bold" if memory else "normal")


def left(column):
    return X[column][0] - X[column][1] / 2


def right(column):
    return X[column][0] + X[column][1] / 2


def arrow(ax, x0, x1, y, label=None, dy=0.045):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=ARROW, zorder=1)
    if label:
        ax.text((x0 + x1) / 2, y + dy, label, ha="center", va="bottom", fontsize=6, color=INK_2)


def frames(ax, y, n, colour):
    """n stacked 84x84 frames as small offset squares (court brown, as on the screen)."""
    x, w = X["input"]
    side, step = 0.18, 0.025
    x0 = x - (side + (n - 1) * step) / 2
    y0 = y - (side + (n - 1) * step) / 2
    for i in range(n):
        ax.add_patch(Rectangle((x0 + i * step, y0 + (n - 1 - i) * step), side, side, facecolor=COURT,
                               edgecolor="white", linewidth=0.5, zorder=2 + i * 0.01))
    ax.text(x, y - BOX_H / 2 - 0.035, f"{n} frame{'s' if n > 1 else ''}", ha="center", va="top", fontsize=6,
            color=INK_2)
    return x0 + side + (n - 1) * step


def conv_map(ax, y, colour):
    """The 7x7 map of conv features as a small grid."""
    x, w = X["map"]
    side = 0.21
    x0, y0 = x - side / 2, y - side / 2
    cell = side / CONV_GRID
    for i in range(CONV_GRID):
        for j in range(CONV_GRID):
            weight = ATTENDED.get((i, j), 0.07)
            ax.add_patch(Rectangle((x0 + i * cell, y0 + j * cell), cell, cell, facecolor=tint(colour, weight),
                                   edgecolor=colour, linewidth=0.3, zorder=2))
    ax.text(x, y - side / 2 - 0.03, "7×7×64\n+ x, y", ha="center", va="top", fontsize=6, color=INK_2,
            linespacing=0.95)


def heads(ax, y, colour):
    x, w = X["heads"]
    h = 0.11
    for dy, label in ((0.065, r"$\pi$"), (-0.065, r"$V$")):
        ax.add_patch(FancyBboxPatch((x - w / 2, y + dy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.02",
                                    facecolor=tint(colour, 0.07), edgecolor=colour, linewidth=0.6, zorder=2))
        ax.text(x, y + dy, label, ha="center", va="center", fontsize=7, color=INK, zorder=3)
    return x - w / 2


def recurrence(ax, y, colour):
    """A small loop over the LSTM block: the state carried to the next step."""
    x, w = X["lstm"]
    top = y + BOX_H / 2
    ax.annotate("", xy=(x + 0.07, top), xytext=(x - 0.07, top),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.7, mutation_scale=5, shrinkA=0, shrinkB=0,
                                connectionstyle="arc3,rad=-1.6"), zorder=3)


def row_label(ax, y, arch, colour):
    ax.add_patch(Rectangle((0.0, y - 0.13), 0.035, 0.26, facecolor=colour, edgecolor="none"))
    ax.text(0.07, y + 0.05, AGENT_NAME[arch], ha="left", va="center", fontsize=7.5, fontweight="bold",
            color=INK)
    ax.text(0.07, y - 0.075, f"{parameters(arch) / 1e6:.2f}M", ha="left", va="center", fontsize=6.5,
            color=INK_2)


def main():
    height = 2.12
    fig = plt.figure(figsize=(COL_W, height))
    fig.set_constrained_layout(False)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, COL_W)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")

    rows = {"cnn": 1.92, "lstm": 1.36, "attn_lstm_wide": 0.58}
    for arch, y in rows.items():
        colour = AGENT_COLOUR[arch]
        row_label(ax, y, arch, colour)
        stack_right = frames(ax, y, FRAME_STACK[arch], colour)
        box(ax, "conv", y, "conv\n×3", colour)
        arrow(ax, stack_right + 0.02, left("conv"), y)
        heads_left = heads(ax, y, colour)
        if arch in ("cnn", "lstm"):
            box(ax, "fc", y, "FC\n512", colour)
            arrow(ax, right("conv"), left("fc"), y, "flatten 7×7×64 = 3136")
            if arch == "cnn":
                arrow(ax, right("fc"), heads_left, y)
                ax.text((right("fc") + heads_left) / 2, y - 0.04, "no memory", ha="center", va="top", fontsize=6,
                        color=INK_2, style="italic")
            else:
                box(ax, "lstm", y, f"LSTM\n{LSTM_HIDDEN_SIZE}", colour, memory=True)
                recurrence(ax, y, colour)
                arrow(ax, right("fc"), left("lstm"), y)
                arrow(ax, right("lstm"), heads_left, y)
            continue
        # Attention agent.
        conv_map(ax, y, colour)
        arrow(ax, right("conv"), X["map"][0] - 0.105, y)
        box(ax, "attn", y, f"{ATTENTION_HEADS} heads\nkeys, values\nsoftmax over 49", colour, fontsize=6.5,
            h=ATTN_H)
        arrow(ax, X["map"][0] + 0.105, left("attn"), y)
        box(ax, "fc", y, f"FC\n{READOUT_SIZE}", colour)
        arrow(ax, right("attn"), left("fc"), y)
        box(ax, "lstm", y, f"LSTM\n{LSTM_HIDDEN_SIZE}", colour, memory=True)
        arrow(ax, right("fc"), left("lstm"), y)
        recurrence(ax, y, colour)
        arrow(ax, right("lstm"), heads_left, y)
        # The readout, raised above the boxes with a leader to its arrow.
        gap_x = (right("attn") + left("fc")) / 2
        label_y = y + ATTN_H / 2 + 0.07
        ax.plot([gap_x, gap_x], [y + 0.012, label_y - 0.012], color=INK_2, lw=0.4, zorder=1)
        ax.text(gap_x, label_y, "readout: the LSTM's only input", ha="center", va="bottom", fontsize=6,
                color=INK_2, style="italic")
        # Query fed back from the LSTM state of the previous step into every head.
        base = y - BOX_H / 2
        low = y - ATTN_H / 2 - 0.11
        ax.plot([X["lstm"][0], X["lstm"][0], X["attn"][0]], [base, low, low], color=colour, lw=0.8, zorder=1,
                solid_capstyle="butt")
        ax.annotate("", xy=(X["attn"][0], y - ATTN_H / 2), xytext=(X["attn"][0], low),
                    arrowprops=dict(ARROW, color=colour, lw=0.8), zorder=1)
        ax.text((X["lstm"][0] + X["attn"][0]) / 2, low - 0.03, r"query from $h_{t-1}$ (each head)", ha="center",
                va="top", fontsize=6.5, color=INK)
    save(fig, "agents")


if __name__ == "__main__":
    main()
