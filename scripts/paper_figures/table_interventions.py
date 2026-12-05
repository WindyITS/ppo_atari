"""Table `table_interventions` (Table 4, tab:interventions): whole games played with an edited frame.

    uv run python scripts/paper_figures/table_interventions.py

Source: results/analysis/view_interventions.jsonl. Each final model plays the 30 games of the frozen evaluation
(same game seeds) on its training view while every frame it receives is edited: `none` (plain view),
`mirror_enemy` (the opponent's paddle drawn at the vertically opposite height), `erase_enemy` (the opponent's
paddle removed), `erase_ball` (the ball removed; run only for some models). Cell = mean return over 30 games,
mean of the three seeds; "--" when not run. Mask is left out (its opponent's paddle is already hidden), and so
are the paddle edits on Fog+Mask.
"""

import numpy as np
from load import SEEDS, final_rows
from style import AGENT_NAME, AGENTS, ANALYSIS, VIEW_NAME, write_table

TRANSFORMS = ("none", "mirror_enemy", "erase_enemy", "erase_ball")
BLOCKS = (("clean", "scratch", VIEW_NAME["clean"]), ("fog", "scratch", VIEW_NAME["fog"]),
          ("fog", "finetune", VIEW_NAME["fog"] + " (curric.)"), ("fog_mask", "scratch", VIEW_NAME["fog_mask"]))


def returns_by_transform() -> dict:
    """{(arch, kind, view, transform): {seed: mean return over 30 games}}."""
    out = {}
    for (arch, kind, view, seed), rows in final_rows(ANALYSIS / "view_interventions.jsonl").items():
        for r in rows:
            out.setdefault((arch, kind, view, r["transform"]), {})[seed] = r["mean_return"]
    return out


def main() -> None:
    by = returns_by_transform()

    def cell(arch, kind, view, transform):
        if view == "fog_mask" and transform in ("mirror_enemy", "erase_enemy"):
            return "--"
        seeds = by.get((arch, kind, view, transform), {})
        if len(seeds) != len(SEEDS):
            return "--"
        return f"${float(np.mean([seeds[s] for s in SEEDS])):+.1f}$"

    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{Opp.\ paddle} & Ball \\", r"\cmidrule(lr){4-5}",
             r"View & Agent & untouched & mirrored & erased & erased \\", r"\midrule"]
    for i, (view, kind, label) in enumerate(BLOCKS):
        if i:
            lines.append(r"\addlinespace")
        for j, arch in enumerate(AGENTS):
            name = label if j == 0 else ""
            lines.append(f"{name} & {AGENT_NAME[arch]} & "
                         + " & ".join(cell(arch, kind, view, t) for t in TRANSFORMS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("table_interventions", lines)


if __name__ == "__main__":
    main()
