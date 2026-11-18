"""Figure `attention` (Fig. 5, fig:attention; results/figures/attention.pdf): the attention agent tracks the ball
until it disappears.

    uv run python scripts/paper_figures/fig_attention.py

(a) One returned flight of the curriculum Fog+Mask seed-2 model (results/analysis/attention_strip.npz): the frame
    the agent sees with its ball head's attention overlaid (green, opacity = weight); the open ring is the true
    position of the ball once the fog hides it. The fog is drawn as a faint tint (on the agent's screen it has
    the background's colour). The ball head is chosen on the even flights of the model's recording.
(b) Ball head's attention on the ball's 3x3 cells, aligned on fog entry, one line per Fog+Mask winner (mean
    return > 0 in results/evaluations/sweep_stochastic.jsonl); head chosen on even flights, curve from odd
    flights (results/analysis/attention_maps_attn_lstm_wide.json).
The attention-block experiment is in Table 8 (table_attention.py).
"""

from pathlib import Path

import numpy as np
from load import ATTN as ARCH
from load import BEFORE, attention_rows, head_curve, model_of, returns
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from style import (
    AGENT_COLOUR,
    ANALYSIS,
    FOG_TINT,
    FULL_W,
    INK,
    INK_2,
    NEUTRAL,
    panel_tag,
    plt,
    save,
)

ATTN = AGENT_COLOUR[ARCH]
STRIP_STEPS = (-9, -6, -3, 0, 3, 6)
W_FULL = 0.6          # attention weight of a cell drawn fully opaque
FOG_X = 42            # the fog starts at x >= 42 (agent's half)
COURT_ROWS = (14, 77)  # rows between the walls
X_MAX = 8              # panel (b) ends where the ball's 3x3 cells start to include the own paddle's column


def winners(att: dict, ret: dict) -> list:
    """The Fog+Mask models that win their view: scratch first, then curriculum, by seed."""
    keys = [k for k in att if k[2] == "fog_mask" and ret[k][0] > 0]
    return sorted(keys, key=lambda k: (k[1] != "scratch", k[3]))


def strip_panel(fig, gs, att):
    strip = np.load(ANALYSIS / "attention_strip.npz")
    run = "/".join(Path(str(strip["checkpoint"])).parts[1:-1])
    head, _ = head_curve(att[model_of(run)], "ball", *BEFORE)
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
        if not np.isnan(x) and x >= FOG_X:  # hidden by the fog: mark where the ball really is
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
            ax.annotate(f"curriculum s{k[3]}", xy=(-3, curve[steps == -3][0]), xytext=(-12.2, 0.05),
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


def main():
    att, ret = attention_rows(), returns()
    keys = winners(att, ret)
    fig = plt.figure(figsize=(FULL_W, 2.4))
    gs = GridSpec(3, 4, figure=fig, width_ratios=[1.3, 1.3, 1.3, 3.0], height_ratios=[1, 1, 0.06],
                  wspace=0.04, hspace=0.02)
    strip_panel(fig, gs, att)
    scale_bar(fig.add_subplot(gs[2, 1:3]))
    axb = fig.add_subplot(gs[:, 3])
    flight_panel(axb, att, keys)
    panel_tag(axb, "b")
    # (a): the strip's axes keep their aspect, so put its tag level with (b)'s
    fig.canvas.draw()
    title_y = axb.title.get_window_extent().transformed(fig.transFigure.inverted()).y0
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
