"""Figure `memory` (Fig. 4, fig:memory; results/figures/memory.pdf): on Fog+Mask the hidden ball is stored in
memory, and used.

    uv run python scripts/paper_figures/fig_memory.py

(a) Linear probe (results/analysis/probes.jsonl): held-out R^2 for the hidden ball's current
    height, 8 or more steps after it entered the agent's half (the fog), decoded from the model's internal state
    ([h, c]; the CNN's 512 features), for the trained network and for its untrained twin (same architecture,
    random weights, fed the same frames). One line per seed joins the twin (grey, left) to the trained network
    (agent colour, right).
(b) Memory wipe (results/analysis/interventions/*.json): share of incoming balls returned when the memory is
    wiped (CNN: frame stack filled with the current frame) before the fog, at fog entry or 7 steps in. Line = mean
    over seeds that win their view; dots = seeds. Models that do not win their view
    (results/evaluations/sweep_stochastic.jsonl) are drawn lighter and are left out of the line.
The same numbers, per seed, are in Table 7 (table_memory.py).
"""

import numpy as np
from load import DEEP_BIN, WIPES, probes, returns, wipes
from matplotlib.lines import Line2D
from style import (
    AGENT_COLOUR,
    CURRICULUM_NAME,
    FULL_W,
    GRID,
    INK,
    NEUTRAL,
    panel_tag,
    plt,
    save,
)

GROUPS = ("fog", "fog_mask")
# (arch, kind) clusters, in order; the curriculum exists only for the attention agent in the paper.
CLUSTERS = (("cnn", "scratch"), ("lstm", "scratch"), ("attn_lstm_wide", "scratch"), ("attn_lstm_wide", "finetune"))
CLUSTER_TICK = {("cnn", "scratch"): "CNN", ("lstm", "scratch"): "LSTM", ("attn_lstm_wide", "scratch"): "Attn",
                ("attn_lstm_wide", "finetune"): "Attn\ncurric."}
FLOOR = 0.0          # y floor of panel (a); probes below it are drawn on it as a down triangle
LIGHT = 0.3          # alpha of models that do not win their own view
SEEDS = (1, 2, 3)


def marker_style(arch, kind, winner, neutral=False):
    colour = NEUTRAL if neutral else AGENT_COLOUR[arch]
    hollow = kind == "finetune" and not neutral
    return dict(marker="o", markersize=3.6, markeredgewidth=0.8, linestyle="none",
                markerfacecolor="white" if hollow else colour, markeredgecolor=colour,
                alpha=1.0 if winner else LIGHT)


def panel_probe(ax, P, R):
    width = 0.17
    centres = {}
    for g, view in enumerate(GROUPS):
        for c, (arch, kind) in enumerate(CLUSTERS):
            x = g * (len(CLUSTERS) + 1) + c
            centres[(view, arch, kind)] = x
            for seed in SEEDS:
                model = (arch, kind, view, seed)
                if model not in P or P[model]["untrained"] is None:
                    continue
                winner = R[model][0] > 0
                ys = [P[model]["untrained"][DEEP_BIN], P[model]["trained"][DEEP_BIN]]
                shown = [max(y, FLOOR) for y in ys]
                xs = [x - width, x + width]
                ax.plot(xs, shown, color=NEUTRAL, linewidth=0.6, alpha=1.0 if winner else LIGHT, zorder=2)
                for i, (xx, y, yy) in enumerate(zip(xs, ys, shown)):
                    style = marker_style(arch, kind, winner, neutral=(i == 0))
                    if y < FLOOR:
                        style["marker"] = "v"
                    ax.plot([xx], [yy], zorder=3, **style)
    ticks = sorted(centres.values())
    labels = [CLUSTER_TICK[(a, k)] for (v, a, k), _ in sorted(centres.items(), key=lambda kv: kv[1])]
    ax.set_xticks(ticks, labels)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.6, ticks[-1] + 0.6)
    ax.set_ylim(FLOOR - 0.02, 1.02)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.set_ylabel("probe $R^2$, hidden ball height\n(8+ steps into the fog)")
    split = len(CLUSTERS) - 0.0
    ax.axvline(split, color=GRID, linewidth=0.8, zorder=0)
    group_axis = ax.secondary_xaxis(-0.13)
    group_axis.set_xticks([(len(CLUSTERS) - 1) / 2, len(CLUSTERS) + 1 + (len(CLUSTERS) - 1) / 2],
                          ["trained on Fog", "trained on Fog+Mask"])
    group_axis.tick_params(length=0, labelsize=7.5, labelcolor=INK)
    group_axis.spines["bottom"].set_visible(False)


def panel_wipe(ax, view, W, R):
    xs = np.arange(len(WIPES))
    dodge = dict(zip(CLUSTERS, (-0.15, -0.05, 0.05, 0.15)))
    for arch, kind in CLUSTERS:
        rates = []
        for seed in SEEDS:
            model = (arch, kind, view, seed)
            if model not in W:
                continue
            rate = [W[model][b]["return_rate"] for b in WIPES]
            winner = R[model][0] > 0
            ax.plot(xs + dodge[(arch, kind)], rate, zorder=3, **marker_style(arch, kind, winner))
            if winner:
                rates.append(rate)
        if rates:
            ax.plot(xs + dodge[(arch, kind)], np.mean(rates, axis=0), color=AGENT_COLOUR[arch], linewidth=1.1,
                    linestyle=(0, (3, 1.5)) if kind == "finetune" else "-", zorder=2)
    ax.set_xticks(xs, ["no\nwipe", "before\nfog", "at fog\nentry", "7 steps\nin"])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.35, len(WIPES) - 0.65)
    ax.set_ylim(0, 1.02)
    ax.set_yticks(np.arange(0, 1.01, 0.25))


def legend(ax):
    handles = [Line2D([], [], color=AGENT_COLOUR["cnn"], marker="o", markersize=3.6, label="CNN"),
               Line2D([], [], color=AGENT_COLOUR["lstm"], marker="o", markersize=3.6, label="LSTM"),
               Line2D([], [], color=AGENT_COLOUR["attn_lstm_wide"], marker="o", markersize=3.6, label="Attn"),
               Line2D([], [], color=AGENT_COLOUR["attn_lstm_wide"], marker="o", markersize=3.6,
                      markerfacecolor="white", markeredgewidth=0.8, linestyle=(0, (3, 1.5)), label=CURRICULUM_NAME),
               Line2D([], [], color=NEUTRAL, marker="o", markersize=3.6, linestyle="none",
                      label="untrained twin"),
               Line2D([], [], color=AGENT_COLOUR["attn_lstm_wide"], marker="o", markersize=3.6, linestyle="none",
                      alpha=LIGHT, label="does not win its view")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.02), handlelength=1.8,
              labelspacing=0.3, handletextpad=0.5)


def main():
    P, W, R = probes(), wipes(), returns()
    fig = plt.figure(figsize=(FULL_W, 1.85))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.75, 1, 1])
    ax_a = fig.add_subplot(grid[0])
    ax_b1 = fig.add_subplot(grid[1])
    ax_b2 = fig.add_subplot(grid[2], sharey=ax_b1)
    panel_probe(ax_a, P, R)
    legend(ax_a)
    panel_tag(ax_a, "a", "Linear probe: trained network vs untrained twin")
    for ax, view in ((ax_b1, "fog"), (ax_b2, "fog_mask")):
        panel_wipe(ax, view, W, R)
    panel_tag(ax_b1, "b", "Memory wipe, trained on Fog")
    ax_b2.set_title("trained on Fog+Mask", loc="left", fontsize=7.5, pad=3, color=INK)
    ax_b1.set_ylabel("share of balls returned")
    plt.setp(ax_b2.get_yticklabels(), visible=False)
    save(fig, "memory")


if __name__ == "__main__":
    main()
