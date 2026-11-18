"""Tables `table_returns` (Table 3, tab:returns) and `table_controls` (Table 6, appendix, tab:controls):
the return of the trained models.

    uv run python scripts/paper_figures/table_returns.py

Sources: results/evaluations/sweep_stochastic.jsonl (frozen evaluation of every checkpoint, 30 games per model
and view) and results/evaluations/controls_stochastic.jsonl (the same for the curriculum with 15M steps). The
return of a model is the mean over its 30 games of points won minus points lost (-21..+21).
- table_returns: every final model on its training view, mean over the three seeds, and how many seeds win
  (mean return > 0) when not all do.
- table_controls: the Fog+Mask return of the CNN and LSTM checkpoints after k million steps on Fog+Mask, per
  seed: scratch, the curriculum of the paper (5M on Fog+Mask) and the curriculum with 15M steps on Fog+Mask.
"""

from statistics import mean

from style import (
    AGENT_NAME,
    AGENTS,
    EVALUATIONS,
    VIEW_NAME,
    VIEWS,
    read_jsonl,
    write_table,
)

RECIPES = ("scratch", "finetune")             # finetune = the curriculum
CURRICULUM_VIEWS = ("mask", "fog", "fog_mask")
SEEDS = (1, 2, 3)
CONTROL_STEPS = (1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0)  # million steps on Fog+Mask, the columns of table_controls


def episode_returns(row: dict) -> list[float]:
    return [float(e["episode_return"]) for e in row["episodes"]]


def own_view_returns() -> dict:
    """{(arch, recipe, view): [mean return of seeds 1, 2, 3]} of the final models on their training view."""
    final = {}
    for r in read_jsonl(EVALUATIONS / "sweep_stochastic.jsonl"):
        if r["checkpoint_file"] == "final.pt" and r["eval_view"] == r["train_view"]:
            key = (r["arch"], r["kind"], r["train_view"], int(r["training_seed"]))
            assert key not in final, key
            final[key] = mean(episode_returns(r))
    return {(arch, recipe, view): [final[(arch, recipe, view, s)] for s in SEEDS]
            for arch in AGENTS for recipe in RECIPES
            for view in (VIEWS if recipe == "scratch" else CURRICULUM_VIEWS)}


def table_returns(cells: dict) -> list[str]:
    lines = [r"\setlength{\tabcolsep}{2.8pt}", r"\begin{tabular}{@{}lccc@{\hspace{8pt}}ccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{scratch} & \multicolumn{3}{c}{curriculum} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             "view & " + " & ".join(AGENT_NAME[a] for a in AGENTS) + " & "
             + " & ".join(AGENT_NAME[a] for a in AGENTS) + r" \\", r"\midrule"]
    for view in VIEWS:
        row = [VIEW_NAME[view]]
        for recipe in RECIPES:
            for arch in AGENTS:
                if (arch, recipe, view) not in cells:
                    row.append("--")
                    continue
                per_seed = cells[(arch, recipe, view)]
                m, k = mean(per_seed), sum(x > 0 for x in per_seed)
                # No plus sign here (the column is narrow); losses keep a true minus.
                row.append(f"${m:.1f}".replace("-", "{-}") + (f"_{{({k}/3)}}" if k < 3 else "") + "$")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return lines


def fog_mask_checkpoints() -> dict:
    """{(arch, recipe, seed, million steps on Fog+Mask): mean return on Fog+Mask} for every checkpoint of the CNN
    and LSTM Fog+Mask runs. recipe: scratch, finetune (the 5M curriculum) or ft15M (the 15M curriculum)."""
    out = {}
    rows = read_jsonl(EVALUATIONS / "sweep_stochastic.jsonl") + read_jsonl(EVALUATIONS / "controls_stochastic.jsonl")
    for r in rows:
        if r["arch"] not in ("cnn", "lstm") or r["train_view"] != "fog_mask" or r["eval_view"] != "fog_mask":
            continue
        run = r["run"]
        recipe = run.split("__", 1)[1].split("/")[0] if "__" in run else r["kind"]
        start = 10.0 if r["kind"] == "finetune" else 0.0  # the curriculum starts from the clean model at 10M
        if r["checkpoint_file"] == "final.pt":
            steps = r["training_target_timesteps"] / 1e6 - start
        else:
            steps = r["checkpoint_step"] / 1e6 - start
        # The 5M curriculum has both step_15.0M.pt and final.pt at 5M: keep final.pt.
        if recipe == "finetune" and r["checkpoint_file"] == "step_15.0M.pt":
            continue
        key = (r["arch"], recipe, int(r["training_seed"]), round(steps, 1))
        assert key not in out, key
        out[key] = mean(episode_returns(r))
    return out


def tex_num(x: float) -> str:
    """Signed number in math mode with a true minus sign."""
    return f"{x:+.1f}".replace("-", "{-}").replace("+", "{+}")


def table_controls() -> list[str]:
    ck = fog_mask_checkpoints()
    label = {"scratch": "scratch", "finetune": "curric.\\ 5M", "ft15M": "curric.\\ 15M"}
    lines = [r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{@{}llc" + "r" * len(CONTROL_STEPS) + "@{}}", r"\toprule",
             r" & & & \multicolumn{" + str(len(CONTROL_STEPS)) + r"}{c}{million steps on Fog+Mask} \\",
             r"\cmidrule(l){4-" + str(3 + len(CONTROL_STEPS)) + "}",
             r"agent & recipe & seed & " + " & ".join(f"{c:g}" for c in CONTROL_STEPS) + r" \\", r"\midrule"]
    for arch in ("cnn", "lstm"):
        if arch != "cnn":
            lines.append(r"\midrule")
        for recipe in ("scratch", "finetune", "ft15M"):
            if recipe != "scratch":
                lines.append(r"\addlinespace[2pt]")
            for seed in SEEDS:
                name_a = AGENT_NAME[arch] if seed == 1 and recipe == "scratch" else ""
                name_r = label[recipe] if seed == 1 else ""
                cells = []
                for c in CONTROL_STEPS:
                    v = ck.get((arch, recipe, seed, c))
                    cells.append("" if v is None else f"${tex_num(v)}$")
                lines.append(f"{name_a} & {name_r} & {seed} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return lines


def main() -> None:
    write_table("table_returns", table_returns(own_view_returns()))
    write_table("table_controls", table_controls())


if __name__ == "__main__":
    main()
