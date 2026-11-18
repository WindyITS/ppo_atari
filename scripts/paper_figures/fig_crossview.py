"""Figure `crossview`: every scratch model on every view (models are specialists).

    uv run python scripts/paper_figures/fig_crossview.py   ->  paper/figures/crossview.pdf

One 4x4 heat map per agent: rows = the view the model was trained on (15M steps from scratch), columns = the
view it is evaluated on. Cell = frozen-evaluation return (30 games per model) averaged over the 3 seeds.
Diverging colour map centred at 0 (neutral grey = a draw), one shared colour bar; the training view's own
cell (diagonal) is outlined. Source: evaluations/sweep_stochastic.jsonl, final checkpoints only.
"""

from statistics import mean

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

from style import *

LOSS, MID, WIN = "#9e3a2c", "#f0efec", "#2b5283"  # diverging poles (not agent colours) + neutral midpoint
CMAP = LinearSegmentedColormap.from_list("return", [LOSS, MID, WIN])


def matrix() -> dict:
    """{arch: 4x4 array [train view, eval view]} of the mean return over seeds, scratch final models."""
    cells = {}
    for r in read_jsonl(EVALUATIONS / "sweep_stochastic.jsonl"):
        if r["checkpoint_file"] != "final.pt" or r["arch"] not in AGENTS or r["kind"] != "scratch":
            continue
        rets = [e["episode_return"] for e in r["episodes"]]
        cells.setdefault((r["arch"], r["train_view"], r["eval_view"]), {})[r["training_seed"]] = mean(rets)
    out = {}
    for arch in AGENTS:
        m = np.zeros((4, 4))
        for i, tv in enumerate(VIEWS):
            for j, ev in enumerate(VIEWS):
                seeds = cells[(arch, tv, ev)]
                assert sorted(seeds) == [1, 2, 3], (arch, tv, ev, seeds)
                m[i, j] = mean(seeds.values())
        out[arch] = m
    return out


def text_colour(v: float) -> str:
    return "white" if abs(v) > 13 else INK


def main() -> None:
    mats = matrix()
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2))
    norm = TwoSlopeNorm(vmin=-21, vcenter=0, vmax=21)
    labels = [VIEW_NAME[v] for v in VIEWS]
    for k, (ax, arch) in enumerate(zip(axes, AGENTS)):
        m = mats[arch]
        im = ax.imshow(m, cmap=CMAP, norm=norm, aspect="equal")
        for i in range(4):
            for j in range(4):
                s = f"{m[i, j]:+.1f}".replace("-", "−")
                ax.text(j, i, s, ha="center", va="center", fontsize=7, color=text_colour(m[i, j]))
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.9, zorder=3))
        ax.set_xticks(range(4), labels)
        ax.set_yticks(range(4), labels if k == 0 else [])
        ax.tick_params(length=0, pad=2)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        if k == 0:
            ax.set_ylabel("trained on")
        panel_tag(ax, "abc"[k], AGENT_NAME[arch])
    cb = fig.colorbar(im, ax=list(axes), shrink=0.86, aspect=18, pad=0.02)
    cb.set_ticks([-20, -10, 0, 10, 20])
    cb.ax.set_yticklabels(["−20", "−10", "0", "+10", "+20"])
    cb.set_label("mean return (3 seeds)", color=INK)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, width=0.5)
    fig.supxlabel("evaluated on", fontsize=7.5, color=INK)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.06, wspace=0.03)
    save(fig, "crossview")


if __name__ == "__main__":
    main()
