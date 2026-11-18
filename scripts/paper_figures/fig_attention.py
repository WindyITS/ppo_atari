"""Figure `attention`: the attention agent tracks the ball until it disappears, and its memory holds only what
attention let in.

    uv run python scripts/paper_figures/fig_attention.py      # -> paper/figures/attention.pdf / .png

(a) One returned flight of the curriculum Fog+Mask seed-2 model (analysis/attention_strip.npz): the frame the
    agent sees with its ball head's attention overlaid (green, opacity = weight); the open ring is the true
    position of the ball once the fog hides it. The fog is drawn as a faint tint (on the agent's screen it has
    the background's colour). The ball head is chosen on the even flights of the model's recording (E13).
(b) Ball head's attention on the ball's 3x3 cells, aligned on fog entry, one line per Fog+Mask winner; head
    chosen on even flights, curve from odd flights (analysis/attention_maps_attn_lstm_wide.json).
(c) Share of incoming balls returned when attention to the ball is blocked before the fog, when the same
    attention mass is blocked elsewhere, and when the ball is erased (E10/E16,
    analysis/attention_block_controls.jsonl). Numbers: paper/numbers/attention.md.
"""

import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *  # noqa: E402,F403
from numbers_attention import (BEFORE, attention_rows, block_rows, branch, head_curve, model_id,  # noqa: E402
                               own_returns)

ATTN = AGENT_COLOUR["attn_lstm_wide"]
STRIP_STEPS = (-9, -6, -3, 0, 3, 6)
W_FULL = 0.6          # attention weight of a cell drawn fully opaque
FOG_X = 42            # the fog starts at x >= 42 (agent's half)
COURT_ROWS = (14, 77)  # rows between the walls
X_MAX = 8              # panel (b) ends where the ball's 3x3 cells start to include the own paddle's column


def winners(att: dict, ret: dict) -> list:
    keys = [k for k in att if k[0] == "fog_mask" and ret[k][0] > 0]
    return sorted(keys, key=lambda k: (k[1] != "scratch", k[2]))


def strip_panel(fig, gs, att):
    strip = np.load(ANALYSIS / "attention_strip.npz")
    run = "/".join(Path(str(strip["checkpoint"])).parts[1:-1])
    head, _ = head_curve(att[model_id(run)], "ball", *BEFORE)
    steps = list(strip["steps"])
    rgb = np.array(to_rgb(ATTN))
    axes = []
    for n, t in enumerate(STRIP_STEPS):
        ax = fig.add_subplot(gs[n // 3, n % 3])
        axes.append(ax)
        i = steps.index(t)
        ax.imshow(strip["seen"][i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.add_patch(Rectangle((FOG_X - 0.5, COURT_ROWS[0] - 0.5), 84 - FOG_X, COURT_ROWS[1] - COURT_ROWS[0],
                               facecolor="white", alpha=0.10, edgecolor="none"))
        ax.plot([FOG_X - 0.5] * 2, [COURT_ROWS[0] - 0.5, COURT_ROWS[1] - 0.5], color="white", lw=0.5,
                ls=(0, (2, 2)), alpha=0.7)
        weights = strip["attention"][i][head].reshape(7, 7)
        overlay = np.zeros((7, 7, 4))
        overlay[..., :3] = rgb
        overlay[..., 3] = np.clip(weights / W_FULL, 0, 1) * 0.9
        ax.imshow(overlay, extent=(-0.5, 83.5, 83.5, -0.5), interpolation="nearest")
        x, y = strip["ball"][i]
        if x == x and x >= FOG_X:  # hidden by the fog: mark where the ball really is
            ax.add_patch(Circle((x, y), 3.2, fill=False, edgecolor="white", lw=0.8))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(INK_2)
            s.set_linewidth(0.4)
        ax.set_title("$t=0$" if t == 0 else f"$t={t:+d}$", fontsize=7, pad=1.5, color=INK)
    return axes, head


def flight_panel(ax, att, keys):
    for k in keys:
        row = att[k]
        steps = np.asarray(row["steps"])
        keep = steps <= X_MAX
        _, curve = head_curve(row, "ball", *BEFORE)
        ls = "-" if k[1] == "scratch" else (0, (3, 1.6))
        ax.plot(steps[keep], curve[keep], color=ATTN, lw=0.85, ls=ls)
        if k[1] != "scratch" and curve[steps == -6][0] < 0.6:  # the weak ball head: name it
            ax.annotate(f"curriculum s{k[2]}", xy=(-3, curve[steps == -3][0]), xytext=(-12.2, 0.05),
                        fontsize=6.5, color=INK_2, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.4, shrinkA=1, shrinkB=1))
    uniform = np.mean([att[k]["uniform"]["ball"] for k in keys])
    ax.axhline(uniform, color=NEUTRAL, lw=0.8, ls=(0, (1, 1.5)))
    ax.text(0.7, uniform - 0.02, "uniform", fontsize=6.5, color=INK_2, ha="left", va="top")
    ax.axvspan(-0.5, X_MAX + 0.5, color=FOG_TINT, alpha=0.18, lw=0)
    ax.text(0.7, 1.02, "ball in fog", fontsize=6.5, color=INK_2, ha="left", va="top")
    ax.set_xlim(-12.5, X_MAX + 0.5)
    ax.set_ylim(0, 1.04)
    ax.set_xticks([-12, -8, -4, 0, 4, 8])
    ax.set_xlabel("agent steps from fog entry")
    ax.set_ylabel("ball head's weight on the ball")
    handles = [Line2D([], [], color=ATTN, lw=0.85, ls="-", label="scratch"),
               Line2D([], [], color=ATTN, lw=0.85, ls=(0, (3, 1.6)), label="curriculum")]
    # above the axes: inside, it would cross the curves where they fall at fog entry
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, columnspacing=0.9,
              handlelength=1.7, handletextpad=0.4, borderaxespad=0.15)


CONDITIONS = (  # (branch, label, colour, marker)
    ("control", "control", ATTN, "o"),
    ("block_ball", "ball blocked", BAD, "v"),
    ("block_matched", "matched block", NEUTRAL, "s"),
    ("erase_ball", "ball erased", INK_2, "X"),
)


def block_panel(ax, blk, keys):
    offsets = np.linspace(-0.25, 0.25, len(CONDITIONS))
    for x, k in enumerate(keys):
        rows = blk[k]
        control = branch(rows, "control")["return_rate"]
        for dx, (b, _, c, m) in zip(offsets, CONDITIONS):
            v = branch(rows, b)["return_rate"]
            ax.plot(x + dx, v, marker=m, ms=4.6 if m == "X" else 4.2, color=c, mec="white", mew=0.3,
                    ls="none", zorder=3)
    ax.set_xlim(-0.5, len(keys) - 0.5)
    ax.set_ylim(0, 1.04)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"s{k[2]}" for k in keys])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylabel("share of balls returned")
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    groups = {}
    for x, k in enumerate(keys):
        groups.setdefault(k[1], []).append(x)
    for kind, xs in groups.items():
        name = "scratch" if kind == "scratch" else "curriculum"
        ax.text(np.mean(xs), -0.105, name, transform=tr, ha="center", va="top", fontsize=7, color=INK)
    for x in range(1, len(keys)):
        if keys[x][1] != keys[x - 1][1]:
            ax.axvline(x - 0.5, color=GRID, lw=0.6, zorder=0)
    handles = [Line2D([], [], color=c, marker=m, ls="none", ms=4.6 if m == "X" else 4.2, mec="white", mew=0.3,
                      label=lbl) for _, lbl, c, m in CONDITIONS]
    # One boxed column in the empty band between the two clusters of points (0.36-0.72): the white box
    # covers the grid lines and the divider behind it, and stays clear of both axes.
    ax.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.54), ncol=1, labelspacing=0.3,
              handletextpad=0.2, handlelength=1.2, borderpad=0.45, borderaxespad=0, frameon=True,
              facecolor="white", edgecolor=GRID, framealpha=1.0).get_frame().set_linewidth(0.6)


def main():
    att, blk, ret = attention_rows(), block_rows(), own_returns()
    keys = winners(att, ret)
    fig = plt.figure(figsize=(FULL_W, 2.4))
    # two panels: the block experiment (former panel c) is reported in the text and in table_attention.tex
    gs = GridSpec(3, 4, figure=fig, width_ratios=[1.3, 1.3, 1.3, 3.0], height_ratios=[1, 1, 0.06],
                  wspace=0.04, hspace=0.02)
    axes, _ = strip_panel(fig, gs, att)
    scale_bar(fig.add_subplot(gs[2, 1:3]))
    axb = fig.add_subplot(gs[:, 3])
    flight_panel(axb, att, keys)
    panel_tag(axb, "b")
    # (a): the strip's axes keep their aspect, so put its tag level with (b)'s and (c)'s
    fig.canvas.draw()
    title_y = axb.title.get_window_extent().transformed(fig.transFigure.inverted()).y0
    x0 = axes[0].get_position().x0
    # to the left of the first frame, so it cannot collide with that frame's "t = ..." title
    fig.text(0.001, title_y, "(a)", fontsize=7.5, color=INK, ha="left", va="bottom")
    save(fig, "attention")


def scale_bar(ax):
    """The overlay's colour scale: attention weight of a cell composited over the court's grey."""
    grey = np.full(3, 87 / 255)
    w = np.linspace(0, W_FULL, 256)
    a = (np.clip(w / W_FULL, 0, 1) * 0.9)[:, None]
    colours = (1 - a) * grey + a * np.array(to_rgb(ATTN))
    ax.imshow(colours[None], aspect="auto", extent=(0, W_FULL, 0, 1), interpolation="bilinear")
    ax.set_yticks([])
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(["0", "0.2", "0.4", r"$\geq$0.6"])
    ax.tick_params(axis="x", length=1.5, pad=1, labelsize=6.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    label = ax.text(-0.04, 0.5, "attention\nper cell", transform=ax.transAxes, ha="right", va="center",
                    fontsize=6.5, color=INK_2, linespacing=0.95)
    label.set_in_layout(False)


if __name__ == "__main__":
    main()
