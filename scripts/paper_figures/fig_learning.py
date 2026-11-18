"""Figure `learning` (Fig. 7, appendix, fig:learning; results/figures/learning.pdf): training return on
Fog+Mask against the environment steps spent on Fog+Mask.

    uv run python scripts/paper_figures/fig_learning.py

Source: results/analysis/learning_curves.json, mean training return per 0.5M steps (from the training logs).
One panel per agent (scratch, 15M steps; one thin line per seed). The CNN and LSTM panels also show their 5M
curriculum runs (clean model at 10M steps, then 5M on Fog+Mask) dashed; the attention agent's curriculum runs get
their own panel, drawn dashed in the attention colour. All panels share the x scale (1M steps = the same width)
and the y axis.
"""

import json

from matplotlib.lines import Line2D
from style import (
    AGENT_COLOUR,
    AGENTS,
    ANALYSIS,
    FULL_W,
    INK,
    INK_2,
    NEUTRAL,
    panel_tag,
    plt,
    save,
)

MIN_BIN_EPISODES = 20  # the last bin of a run holds the few games logged after 15M (or 5M) steps: dropped
SCRATCH_M, CURRIC_M = 15.0, 5.0


def curves() -> dict:
    """{(arch, kind): [(x_M, y), ...] per seed, ordered by seed} for fog + mask runs."""
    out = {}
    for c in json.loads((ANALYSIS / "learning_curves.json").read_text()):
        if c["arch"] not in AGENTS or c["view"] != "fog_mask":
            continue
        b = c["bin_steps"] / 1e6
        pts = [((i + 0.5) * b, m) for i, (m, n) in enumerate(zip(c["mean_return"], c["episodes"]))
               if m is not None and n >= MIN_BIN_EPISODES]
        out.setdefault((c["arch"], c["kind"]), []).append((c["seed"], pts))
    return {k: [p for _, p in sorted(v)] for k, v in out.items()}


def main() -> None:
    data = curves()
    fig = plt.figure(figsize=(FULL_W, 1.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[SCRATCH_M, SCRATCH_M, SCRATCH_M, CURRIC_M])
    axes = [fig.add_subplot(gs[0, 0])]
    axes += [fig.add_subplot(gs[0, i], sharey=axes[0]) for i in range(1, 4)]

    lw = 0.9
    panels = [("cnn", "a", "CNN"), ("lstm", "b", "LSTM"), ("attn_lstm_wide", "c", "Attn")]
    for ax, (arch, tag, title) in zip(axes, panels):
        col = AGENT_COLOUR[arch]
        for pts in data[(arch, "scratch")]:
            ax.plot(*zip(*pts), color=col, lw=lw, solid_capstyle="round")
        if arch != "attn_lstm_wide":
            for pts in data.get((arch, "finetune"), []):
                ax.plot(*zip(*pts), color=col, lw=lw, ls=(0, (3, 1.6)), alpha=0.9)
        ax.set_xlim(0, SCRATCH_M)
        ax.set_xticks([0, 5, 10, 15])
        panel_tag(ax, tag, title)

    ax = axes[3]
    col = AGENT_COLOUR["attn_lstm_wide"]
    for pts in data[("attn_lstm_wide", "finetune")]:
        ax.plot(*zip(*pts), color=col, lw=lw, ls=(0, (3, 1.6)))
    ax.set_xlim(0, CURRIC_M)
    ax.set_xticks([0, 5])
    panel_tag(ax, "d", "Attn curric.")

    for i, ax in enumerate(axes):
        ax.axhline(0, color=NEUTRAL, lw=0.6, zorder=0)
        ax.set_ylim(-21.5, 21.5)
        ax.set_yticks([-20, -10, 0, 10, 20])
        if i:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("training return")
    fig.supxlabel("million steps on Fog+Mask", fontsize=7.5, color=INK)

    handles = [Line2D([], [], color=INK_2, lw=lw), Line2D([], [], color=INK_2, lw=lw, ls=(0, (3, 1.6)))]
    axes[0].legend(handles, ["scratch (one line per seed)", "curriculum (5M)"], loc="upper left",
                   handlelength=2.2, borderaxespad=0.3)
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.02, wspace=0.02)
    save(fig, "learning")


if __name__ == "__main__":
    main()
