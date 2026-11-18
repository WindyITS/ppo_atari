"""Figure `cnn_blind`: the memoryless CNN wins Fog+Mask without tracking the ball (E17, E17b).

    uv run python scripts/paper_figures/fig_cnn.py      # -> paper/figures/cnn_blind.pdf

(a) analysis/commit_hold.jsonl: every incoming flight (<= 20 per game, 10 games, 200 flights per model) is
    replayed from a snapshot twice with the same action seed: as played (control) and with the ball erased from
    every frame the model sees for the whole flight. One line per seed, from the control's share of balls
    returned (grey dot) to the share returned blind (dot in the agent's colour). Scratch models.
(b) analysis/rally_regularity.json: share of incoming balls that arrive within 4 px of the model's median arrival
    height, in the 30 evaluation games of every Fog+Mask model, split by whether the model wins Fog+Mask (mean
    return > 0 in evaluations/sweep_stochastic.jsonl). Filled: scratch; hollow: curriculum (clean model at 10M,
    5M on Fog+Mask).
"""

import json

import numpy as np
from matplotlib.lines import Line2D

from style import *  # noqa: F403

ROWS = (  # (agent, view, label); top to bottom
    ("cnn", "fog_mask", "CNN, Fog+Mask"),
    ("lstm", "fog_mask", "LSTM, Fog+Mask"),
    ("attn_lstm_wide", "fog_mask", "Attn, Fog+Mask"),
    ("cnn", "fog", "CNN, Fog"),
    ("cnn", "clean", "CNN, Clean"),
)
ROW_Y = (0.0, 1.0, 2.0, 3.35, 4.35)
SEED_DY = {1: -0.24, 2: 0.0, 3: 0.24}
AGENT_DY = {"cnn": -0.22, "lstm": 0.0, "attn_lstm_wide": 0.22}
CONTROL = "#b5b4b0"


def seed_of(run: str) -> int:
    return int(run.rsplit("seed_", 1)[1][0])


def kind_of(run: str) -> str:
    return "curriculum" if run.startswith("finetune/") else "scratch"


def paper_run(run: str, arch: str) -> bool:
    label = run.split("/")[2]
    return arch in AGENTS and "__" not in label and (run.startswith("scratch/") or label.startswith("clean_10.0M_to_"))


def panel_blind(ax):
    hold = {}
    for r in read_jsonl(ANALYSIS / "commit_hold.jsonl"):
        if r["checkpoint"].endswith("final.pt") and paper_run(r["run"], r["arch"]) and r["kind"] == "scratch":
            hold[(r["arch"], r["train_view"], seed_of(r["run"]))] = r["branches"]
    for (agent, view, _), y0 in zip(ROWS, ROW_Y):
        col = AGENT_COLOUR[agent]
        for s, dy in SEED_DY.items():
            b = hold[(agent, view, s)]
            c, e = b["control"]["return_rate"], b["blind"]["return_rate"]
            y = y0 + dy
            ax.plot([c, e], [y, y], "-", color=col, lw=0.8, alpha=0.8, zorder=2, solid_capstyle="butt")
            ax.plot(c, y, "o", ms=3.0, color=CONTROL, mec="none", zorder=3)
            ax.plot(e, y, "o", ms=3.4, color=col, mec="none", zorder=4)
    ax.set_yticks(ROW_Y, [label for *_, label in ROWS])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(ROW_Y[-1] + 0.55, ROW_Y[0] - 0.55)
    ax.axhline((ROW_Y[2] + ROW_Y[3]) / 2, color=GRID, lw=0.6, zorder=1)
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID, lw=0.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("share of balls returned")
    handles = [Line2D([], [], ls="none", marker="o", ms=3.0, color=CONTROL, mec="none"),
               Line2D([], [], ls="none", marker="o", ms=3.4, color=INK_2, mec="none")]
    # above the axes, so it cannot sit on the rows
    ax.legend(handles, ["control", "ball erased"], loc="lower left", bbox_to_anchor=(0.12, 1.0), ncol=2,
              columnspacing=0.8, handletextpad=0.1, borderaxespad=0.15, fontsize=7)
    panel_tag(ax, "a")


def panel_regularity(ax):
    wins = {}
    for r in read_jsonl(EVALUATIONS / "sweep_stochastic.jsonl"):
        if r["checkpoint_file"] == "final.pt" and r["eval_view"] == r["train_view"] == "fog_mask" \
                and paper_run(r["run"], r["arch"]):
            wins[r["run"]] = r["summary"]["mean_return"] > 0
    rows = [r for r in json.loads((ANALYSIS / "rally_regularity.json").read_text())
            if r["view"] == "fog_mask" and r["recording"].endswith("__final.npz") and paper_run(r["run"], r["arch"])]
    for r in rows:
        y = (0.0 if wins[r["run"]] else 1.0) + AGENT_DY[r["arch"]]
        col = AGENT_COLOUR[r["arch"]]
        hollow = kind_of(r["run"]) == "curriculum"
        ax.plot(r["near_median"], y, "o", ms=3.4, mew=0.9, color=col, mfc="white" if hollow else col,
                mec=col, alpha=0.95, zorder=3)
    ax.set_yticks([0, 1], ["wins", "loses"])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(1.55, -0.55)
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID, lw=0.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("balls within 4 px\nof usual height")
    handles = [Line2D([], [], ls="none", marker="o", ms=3.4, color=INK_2, mec=INK_2),
               Line2D([], [], ls="none", marker="o", ms=3.4, mew=0.9, color=INK_2, mfc="white", mec=INK_2)]
    # no legend here: the panel is too narrow for one that stays off the dots; the caption says
    # filled = scratch, hollow = curriculum
    panel_tag(ax, "b", "Fog+Mask")


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 1.72), gridspec_kw={"width_ratios": [1.45, 1]})
    panel_blind(a)
    panel_regularity(b)
    save(fig, "cnn_blind")


if __name__ == "__main__":
    main()
