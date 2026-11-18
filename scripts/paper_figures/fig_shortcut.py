"""Figure `shortcut` (Fig. 3, fig:shortcut; results/figures/shortcut.pdf): the agents follow the
opponent's paddle, with or without fog.

    uv run python scripts/paper_figures/fig_shortcut.py

Source: results/analysis/enemy_shift.jsonl. Every incoming flight is replayed with the opponent paddle the model
sees moved by d px (the game is untouched). y: share of those flights whose ball the agent returns. (a) models
trained on Clean, (b) on Fog. Lines: mean over the three scratch seeds; dots: the seeds. The curriculum Fog models
are left out of the plot (their lines lie on the scratch ones and clutter panel b); numbers_text.py prints the
range over all 18 Fog models quoted in the text.
"""

import numpy as np
from style import (
    AGENT_COLOUR,
    AGENT_NAME,
    AGENTS,
    ANALYSIS,
    COL_W,
    INK,
    VIEW_NAME,
    panel_tag,
    plt,
    read_jsonl,
    save,
)

SHIFTS = (-8, -4, 0, 4, 8)
OFFSET = {"cnn": -0.55, "lstm": 0.0, "attn_lstm_wide": 0.55}  # px, so the seed dots do not sit on each other


def load():
    rates = {}
    for r in read_jsonl(ANALYSIS / "enemy_shift.jsonl"):
        if r["arch"] not in AGENTS or not r["checkpoint"].endswith("final.pt"):
            continue
        kind = "curriculum" if r["kind"] == "finetune" else "scratch"
        rates.setdefault((r["arch"], r["train_view"], kind), []).append(
            [r["return_rate"][f"shift_{d}"] for d in SHIFTS])
    return {k: np.array(v) for k, v in rates.items()}


def main():
    rates = load()
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.8), sharey=True)
    x = np.array(SHIFTS, float)
    for ax, view, tag in zip(axes, ("clean", "fog"), "ab"):
        for agent in AGENTS:
            seeds = rates[(agent, view, "scratch")]
            col = AGENT_COLOUR[agent]
            xo = x + OFFSET[agent]
            for s in seeds:
                ax.plot(xo, s, "o", ms=3.2, color=col, alpha=0.7, mec="white", mew=0.3, zorder=2)
            ax.plot(xo, seeds.mean(0), "-", color=col, lw=1.3, zorder=3, label=AGENT_NAME[agent])
        ax.set_xticks(SHIFTS, ["−8", "−4", "0", "+4", "+8"])
        ax.set_xlim(-10, 10)
        ax.set_ylim(0, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
        panel_tag(ax, tag, f"trained on {VIEW_NAME[view]}")
    axes[0].set_ylabel("share of balls returned")
    fig.supxlabel("opponent paddle shifted (px, + = down)", fontsize=7.5, color=INK)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="lower right", handlelength=1.6, labelspacing=0.25,
                   borderaxespad=0.1)
    save(fig, "shortcut")


if __name__ == "__main__":
    main()
