"""Performance numbers of the paper, recomputed from the raw result files.

    uv run python scripts/paper_figures/numbers_performance.py

Prints paper/numbers/performance.md and writes it, together with three LaTeX tabulars:
paper/numbers/table_returns.tex, table_controls.tex, table_scripted.tex.

Sources (see docs/data.md):
  evaluations/sweep_stochastic.jsonl    frozen evaluations, 30 games per model and view (E1, E12)
  evaluations/controls_stochastic.jsonl  fine-tune controls with the scratch budget (E6)
  analysis/learning_curves.json          training return per 0.5M steps (E14)
  analysis/scripted_baselines.jsonl      scripted reference players (E11)
  analysis/interventions/*.json          untouched ("control") branch of the memory wipes (E4)

Only the three agents of the paper (cnn, lstm, attn_lstm_wide) are read.
"""

import json
from collections import defaultdict
from statistics import mean

from style import AGENT_NAME, AGENTS, ANALYSIS, EVALUATIONS, NUMBERS, VIEW_NAME, VIEWS, read_jsonl

FT_VIEWS = ("mask", "fog", "fog_mask")
RECIPES = ("scratch", "finetune")
RECIPE_NAME = {"scratch": "scratch", "finetune": "curriculum"}
SEEDS = (1, 2, 3)
MIN_BIN_EPISODES = 20  # learning-curve bins with fewer episodes are the few games logged past the last full bin


# ---------------------------------------------------------------- loading
def episode_returns(row: dict) -> list[float]:
    return [float(e["episode_return"]) for e in row["episodes"]]


def load_final() -> dict:
    """{(arch, recipe, train_view, seed, eval_view): [30 returns]} for the final checkpoints."""
    out = {}
    for r in read_jsonl(EVALUATIONS / "sweep_stochastic.jsonl"):
        if r["checkpoint_file"] != "final.pt" or r["arch"] not in AGENTS:
            continue
        key = (r["arch"], r["kind"], r["train_view"], int(r["training_seed"]), r["eval_view"])
        assert key not in out, key
        out[key] = episode_returns(r)
    return out


def steps_on_fog_mask(row: dict) -> float | None:
    """Millions of environment steps the model had spent on fog + mask when the checkpoint was written."""
    start = 10.0 if row["kind"] == "finetune" else 0.0
    if row["checkpoint_file"] == "final.pt":
        return row["training_target_timesteps"] / 1e6 - start
    return row["checkpoint_step"] / 1e6 - start


def load_fog_mask_checkpoints() -> dict:
    """{(arch, recipe_tag, seed, steps_M): mean return on fog + mask} for every checkpoint of a fog + mask run.
    recipe_tag: scratch, finetune (the 5M curriculum), ft15M, reinit_core."""
    out = {}
    rows = [(r, "sweep") for r in read_jsonl(EVALUATIONS / "sweep_stochastic.jsonl")]
    rows += [(r, "controls") for r in read_jsonl(EVALUATIONS / "controls_stochastic.jsonl")]
    for r, src in rows:
        if r["arch"] not in ("cnn", "lstm") or r["train_view"] != "fog_mask" or r["eval_view"] != "fog_mask":
            continue
        run = r["run"]
        tag = run.split("__", 1)[1].split("/")[0] if "__" in run else r["kind"]
        s = steps_on_fog_mask(r)
        # The 5M curriculum has both step_15.0M.pt and final.pt at 5M: keep final.pt.
        if tag == "finetune" and r["checkpoint_file"] == "step_15.0M.pt":
            continue
        key = (r["arch"], tag, int(r["training_seed"]), round(s, 1))
        assert key not in out, (key, src)
        out[key] = mean(episode_returns(r))
    return out


# ---------------------------------------------------------------- formatting
def f1(x: float) -> str:
    return f"{x:+.1f}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def tex_num(x: float) -> str:
    """Signed number in math mode with a true minus sign."""
    return f"{x:+.1f}".replace("-", "{-}").replace("+", "{+}")


# ---------------------------------------------------------------- sections
def own_view(final: dict) -> tuple[str, dict]:
    """(a) every final model on its own view."""
    cells = {}
    rows = []
    for recipe in RECIPES:
        for arch in AGENTS:
            for view in (VIEWS if recipe == "scratch" else FT_VIEWS):
                per_seed = [mean(final[(arch, recipe, view, s, view)]) for s in SEEDS]
                win_rate = [mean(r > 0 for r in final[(arch, recipe, view, s, view)]) for s in SEEDS]
                k = sum(m > 0 for m in per_seed)
                cells[(arch, recipe, view)] = (mean(per_seed), k, per_seed)
                rows.append([AGENT_NAME[arch], RECIPE_NAME[recipe], VIEW_NAME[view],
                             " / ".join(f1(m) for m in per_seed), f1(mean(per_seed)), f"{k}/3",
                             " / ".join(f"{100 * w:.0f}%" for w in win_rate)])
    text = ("## (a) Own-view return of every final model\n\n"
            "Frozen evaluation, 30 games per model on its training view. Per-seed mean return (s1 / s2 / s3), "
            "mean over seeds, seeds that win (mean return > 0), per-seed share of games won.\n"
            "Curriculum = clean model at 10M steps, then 5M steps on the target view.\n\n")
    text += md_table(["agent", "recipe", "view", "return s1 / s2 / s3", "mean", "seeds > 0", "games won s1 / s2 / s3"],
                     rows)
    return text, cells


def cross_view(final: dict) -> tuple[str, dict]:
    """(b) mean return of each model family on each evaluation view."""
    matrix = {}
    rows = []
    for recipe in RECIPES:
        for arch in AGENTS:
            for tv in (VIEWS if recipe == "scratch" else FT_VIEWS):
                row = [AGENT_NAME[arch], RECIPE_NAME[recipe], VIEW_NAME[tv]]
                for ev in VIEWS:
                    per_seed = [mean(final[(arch, recipe, tv, s, ev)]) for s in SEEDS]
                    matrix[(arch, recipe, tv, ev)] = (mean(per_seed), per_seed)
                    cell = f1(mean(per_seed))
                    row.append(f"**{cell}**" if ev == tv else cell)
                rows.append(row)
    text = ("## (b) Cross-view matrix\n\n"
            "Mean return over 3 seeds of each (agent, recipe, training view) on each evaluation view; "
            "own view in bold.\n\n")
    text += md_table(["agent", "recipe", "trained on"] + [f"on {VIEW_NAME[v]}" for v in VIEWS], rows)
    # per-seed detail for the off-diagonal claims
    detail = []
    for recipe in RECIPES:
        for arch in AGENTS:
            for tv in (VIEWS if recipe == "scratch" else FT_VIEWS):
                row = [AGENT_NAME[arch], RECIPE_NAME[recipe], VIEW_NAME[tv]]
                for ev in VIEWS:
                    row.append(" / ".join(f1(m) for m in matrix[(arch, recipe, tv, ev)][1]))
                detail.append(row)
    text += "\n\nPer seed (s1 / s2 / s3):\n\n"
    text += md_table(["agent", "recipe", "trained on"] + [f"on {VIEW_NAME[v]}" for v in VIEWS], detail)
    def span(cond):
        vals = [(v[0], k) for k, v in matrix.items() if cond(*k)]
        lo, hi = min(vals), max(vals)
        return f"{lo[0]:+.1f} ({AGENT_NAME[lo[1][0]]} on {VIEW_NAME[lo[1][3]]}) to {hi[0]:+.1f} " \
               f"({AGENT_NAME[hi[1][0]]} on {VIEW_NAME[hi[1][3]]})"

    seed_off = [m for (a, r, tv, ev), v in matrix.items() if r == "scratch" and tv == "fog_mask" and ev != tv
                for m in v[1]]
    text += ("\n\nSummary (scratch models, means over seeds):\n"
             f"- Fog+Mask models on the three other views: {span(lambda a, r, tv, ev: r == 'scratch' and tv == 'fog_mask' and ev != tv)}; "
             f"per seed {min(seed_off):+.1f} to {max(seed_off):+.1f}.\n"
             f"- Clean models on Fog and Fog+Mask: {span(lambda a, r, tv, ev: r == 'scratch' and tv == 'clean' and ev in ('fog', 'fog_mask'))}.\n"
             f"- Clean models on Mask: {span(lambda a, r, tv, ev: r == 'scratch' and tv == 'clean' and ev == 'mask')}.\n"
             f"- Fog models on Fog+Mask (only the opponent's paddle removed): {span(lambda a, r, tv, ev: r == 'scratch' and tv == 'fog' and ev == 'fog_mask')}.\n"
             f"- Off-diagonal cells above 0: " + ", ".join(
                 f"{AGENT_NAME[a]} {VIEW_NAME[tv]} on {VIEW_NAME[ev]} {v[0]:+.1f}"
                 for (a, r, tv, ev), v in matrix.items() if r == "scratch" and ev != tv and v[0] > 0) + ".")
    return text, matrix


def learning() -> str:
    """(c) when training return on fog + mask turns positive and stays positive."""
    curves = json.loads((ANALYSIS / "learning_curves.json").read_text())
    rows = []
    for c in curves:
        if c["arch"] not in AGENTS or c["view"] != "fog_mask":
            continue
        b = c["bin_steps"] / 1e6
        full = [(i, m) for i, (m, n) in enumerate(zip(c["mean_return"], c["episodes"]))
                if m is not None and n >= MIN_BIN_EPISODES]
        first_pos = next((i for i, m in full if m > 0), None)
        stays = None
        for j in range(len(full)):
            if all(m > 0 for _, m in full[j:]):
                stays = full[j][0]
                break
        last_i, last_m = full[-1]
        rows.append([AGENT_NAME[c["arch"]], RECIPE_NAME[c["kind"]], str(c["seed"]),
                     "-" if first_pos is None else f"{(first_pos + 1) * b:.1f}M",
                     "never" if stays is None else f"{(stays + 1) * b:.1f}M",
                     f"{last_m:+.1f} ({last_i * b:.1f}-{(last_i + 1) * b:.1f}M)"])
    order = {(AGENT_NAME[a], RECIPE_NAME[r]): i for i, (a, r) in enumerate(
        [(a, "scratch") for a in AGENTS] + [(a, "finetune") for a in AGENTS])}
    rows.sort(key=lambda r: (order[(r[0], r[1])], r[2]))
    text = ("## (c) Learning on Fog+Mask (training return, E14)\n\n"
            "Training return averaged over the episodes that ended in each 0.5M-step bin of steps spent on "
            "Fog+Mask. A step is reported as the end of the first bin with a positive mean. \"Stays\" = the "
            f"first bin after which every later bin is positive. Bins with fewer than {MIN_BIN_EPISODES} episodes "
            "(the handful of games logged after the last full bin) are ignored. Final = the last full bin. "
            "Curriculum runs have 5M steps on Fog+Mask, scratch runs 15M.\n\n")
    text += md_table(["agent", "recipe", "seed", "first positive bin ends at", "positive for good from",
                      "final training return (bin)"], rows)
    return text


def controls() -> tuple[str, str]:
    """(d) fog + mask return of the E6 controls next to scratch and the 5M curriculum, per checkpoint."""
    ck = load_fog_mask_checkpoints()
    recipes = [("cnn", "scratch"), ("cnn", "finetune"), ("cnn", "ft15M"),
               ("lstm", "scratch"), ("lstm", "finetune"), ("lstm", "ft15M"), ("lstm", "reinit_core")]
    label = {"scratch": "scratch", "finetune": "curriculum 5M", "ft15M": "curriculum 15M",
             "reinit_core": "curriculum 15M, new LSTM"}
    steps = sorted({s for (_, _, _, s) in ck})
    rows = []
    for arch, tag in recipes:
        for seed in SEEDS:
            row = [AGENT_NAME[arch], label[tag], str(seed)]
            for s in steps:
                v = ck.get((arch, tag, seed, s))
                row.append("" if v is None else f1(v))
            rows.append(row)
        row = [AGENT_NAME[arch], label[tag], "mean"]
        for s in steps:
            vals = [ck.get((arch, tag, seed, s)) for seed in SEEDS]
            row.append("" if None in vals else f1(mean(vals)))
        rows.append(row)
    text = ("## (d) E6 controls: curriculum with the scratch budget\n\n"
            "Frozen Fog+Mask return (30 games) after k million steps on Fog+Mask. `curriculum 15M` = `ft15M` "
            "(all weights from the clean model at 10M, then 15M steps on Fog+Mask with the scratch learning-rate "
            "schedule); `curriculum 15M, new LSTM` = `reinit_core` (clean encoder, fresh LSTM and heads). "
            "`curriculum 5M` = the curriculum of the main results (its 5M column is final.pt). Empty = no "
            "checkpoint evaluated. 0M of reinit_core = the starting model.\n\n")
    text += md_table(["agent", "recipe", "seed"] + [f"{s:g}M" for s in steps], rows)

    # LaTeX: per-seed rows, columns shared by scratch and controls.
    cols = [1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0]
    lines = [r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{@{}llc" + "r" * len(cols) + "@{}}", r"\toprule",
             r" & & & \multicolumn{" + str(len(cols)) + r"}{c}{million steps on Fog+Mask} \\",
             r"\cmidrule(l){4-" + str(3 + len(cols)) + "}",
             r"agent & recipe & seed & " + " & ".join(f"{c:g}" for c in cols) + r" \\", r"\midrule"]
    tex_label = {"scratch": "scratch", "finetune": "curric.\\ 5M", "ft15M": "curric.\\ 15M",
                 "reinit_core": "curric.\\ 15M, new core"}
    prev_arch = None
    for arch, tag in recipes:
        if tag == "reinit_core":  # a side control the report does not discuss: markdown sheet only
            continue
        if prev_arch is not None and arch != prev_arch:
            lines.append(r"\midrule")
        elif prev_arch is not None:
            lines.append(r"\addlinespace[2pt]")
        prev_arch = arch
        for seed in SEEDS:
            name_a = AGENT_NAME[arch] if seed == 1 and tag == "scratch" else ""
            name_r = tex_label[tag] if seed == 1 else ""
            cells = []
            for c in cols:
                v = ck.get((arch, tag, seed, c))
                cells.append("" if v is None else f"${tex_num(v)}$")
            lines.append(f"{name_a} & {name_r} & {seed} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return text, "\n".join(lines) + "\n"


def scripted() -> tuple[str, str]:
    """(e) scripted players and the trained agents' untouched return rate."""
    sb = read_jsonl(ANALYSIS / "scripted_baselines.jsonl")
    pname = {"copy_enemy": "copy the opponent's paddle", "last_seen": "go to the ball's last seen height",
             "tracker_fog": "extrapolate the ball's seen path", "tracker_clean": "track the ball (no fog)"}
    srows = []
    by = {}
    for r in sb:
        by[(r["policy"], r["view"])] = r
        srows.append([pname[r["policy"]], VIEW_NAME[r["view"]], f"{r['return_rate']:.3f}",
                      f"{r['balls_returned']} / {r['balls_returned'] + r['balls_missed']}",
                      f"{r['mean_return']:+.1f}"])
    text = ("## (e) Scripted reference players (E11) and the agents' own return rate\n\n"
            "Scripted players on the same 30 evaluation games: share of balls returned "
            "(returned / (returned + missed)). The policies that do not look at the opponent's paddle give the "
            "same numbers on Fog and Fog+Mask (they see the same thing).\n\n")
    text += md_table(["player", "view", "share returned", "returned / balls", "mean return"], srows)

    agent_rates = {}
    arows = []
    for arch in AGENTS:
        for recipe, prefix in (("scratch", "scratch"), ("finetune", "finetune")):
            for view in ("clean", "fog", "fog_mask"):
                if recipe == "finetune" and view == "clean":
                    continue
                rates = []
                for seed in SEEDS:
                    tv = view if recipe == "scratch" else f"clean_10.0M_to_{view}"
                    p = ANALYSIS / "interventions" / f"{prefix}__{arch}__{tv}__seed_{seed}__final.json"
                    if not p.exists():
                        rates.append(None)
                        continue
                    d = json.loads(p.read_text())
                    assert d["view"] == view, p
                    rates.append(d["totals"]["control"]["return_rate"])
                agent_rates[(arch, recipe, view)] = rates
                have = [x for x in rates if x is not None]
                arows.append([AGENT_NAME[arch], RECIPE_NAME[recipe], VIEW_NAME[view],
                              " / ".join("n/a" if x is None else f"{x:.3f}" for x in rates),
                              f"{mean(have):.3f}" if have else "n/a"])
    text += ("\n\nTrained agents on their own view: share of incoming balls returned in the untouched (`control`) "
             "branch of the memory-wipe experiment E4 (up to 20 incoming flights per game, 30 games, the same "
             "evaluation seeds). n/a = no file (E4 was not run on that model).\n\n")
    text += md_table(["agent", "recipe", "view", "share returned s1 / s2 / s3", "mean"], arows)

    # LaTeX
    def rng(rates):
        have = [x for x in rates if x is not None]
        if not have:
            return "--"
        if len(have) == 1:
            return f"{have[0]:.2f}"
        return f"{mean(have):.2f}\\,{{\\scriptsize({min(have):.2f}--{max(have):.2f})}}".replace("(0.", "(.").replace("--0.", "--.")

    lines = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"player & Clean & Fog & Fog+Mask \\", r"\midrule",
             r"\multicolumn{4}{@{}l}{\emph{scripted}} \\"]
    for pol, label in (("tracker_clean", "track the ball"), ("copy_enemy", "copy opponent paddle"),
                       ("last_seen", "last seen height"), ("tracker_fog", "extrapolate seen path")):
        c = f"{by[(pol, 'clean')]['return_rate']:.2f}" if (pol, "clean") in by else "--"
        f = f"{by[(pol, 'fog')]['return_rate']:.2f}" if (pol, "fog") in by else "--"
        fm = f"{by[(pol, 'fog_mask')]['return_rate']:.2f}" if (pol, "fog_mask") in by else "--"
        lines.append(f"{label} & {c} & {f} & {fm} \\\\")
    lines += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{trained, own view: mean (min--max of 3 seeds)}} \\"]
    for recipe in RECIPES:
        for arch in AGENTS:
            cells = []
            for view in ("clean", "fog", "fog_mask"):
                cells.append(rng(agent_rates.get((arch, recipe, view), [None])))
            lines.append(f"{AGENT_NAME[arch]} {RECIPE_NAME[recipe]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return text, "\n".join(lines) + "\n"


def table_returns(cells: dict) -> str:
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
                m, k, _ = cells[(arch, recipe, view)]
                # No plus sign here (the column is narrow); losses keep a true minus.
                row.append(f"${m:.1f}".replace("-", "{-}") + (f"_{{({k}/3)}}" if k < 3 else "") + "$")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    final = load_final()
    a, cells = own_view(final)
    b, _ = cross_view(final)
    c = learning()
    d, tex_controls = controls()
    e, tex_scripted = scripted()
    md = ("# Performance numbers (recomputed from raw files)\n\n"
          "Written by `scripts/paper_figures/numbers_performance.py`; do not edit by hand. Agents: CNN = `cnn`, "
          "LSTM = `lstm`, Attn = `attn_lstm_wide`. Return = points won minus lost (-21..+21). Final checkpoints "
          "unless stated.\n\n" + "\n\n".join([a, b, c, d, e]) + "\n")
    NUMBERS.mkdir(parents=True, exist_ok=True)
    (NUMBERS / "performance.md").write_text(md)
    (NUMBERS / "table_returns.tex").write_text(table_returns(cells))
    (NUMBERS / "table_controls.tex").write_text(tex_controls)
    (NUMBERS / "table_scripted.tex").write_text(tex_scripted)
    print(md)


if __name__ == "__main__":
    main()
