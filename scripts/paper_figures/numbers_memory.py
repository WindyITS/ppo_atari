"""Numbers behind figure `memory` (E3 / E3b probes, E4 wipes, E9 timescales, own-view returns), recomputed from
the raw result files.

    uv run python scripts/paper_figures/numbers_memory.py    # prints paper/numbers/memory.md, writes it and
                                                             # paper/numbers/table_memory.tex
"""

import numpy as np

from style import *  # noqa: F401,F403
from memory_data import DEEP_BIN, WIPES, mean, probes, returns, timescales, wipes

KIND_NAME = {"scratch": "scratch", "finetune": "curriculum"}
SEEDS = (1, 2, 3)
ORDER = [(arch, kind) for arch in AGENTS for kind in ("scratch", "finetune")]
TABLE_CLUSTERS = (("cnn", "scratch"), ("lstm", "scratch"), ("attn_lstm_wide", "scratch"),
                  ("attn_lstm_wide", "finetune"))


def f2(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.2f}"


def ret(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.1f}"


def model_name(arch, kind):
    return f"{AGENT_NAME[arch]} {KIND_NAME[kind]}"


def groups(keys):
    """(arch, kind, view) cells present in keys, in a fixed order."""
    present = {(a, k, v) for a, k, v, _ in keys}
    return [(a, k, v) for v in VIEWS for a, k in ORDER if (a, k, v) in present]


def probe_section(P, R):
    hidden = [p["hidden"] for m, p in P.items() if m[2] in ("fog", "fog_mask")]
    out = ["## (a) Linear probe of the ball's height in the agent's half (E3 trained, E3b untrained twin)", "",
           "- Target: `probes.now` = the ball's *current* height at every step of every incoming pass through the "
           "agent's half (columns 42-71, exactly the fog). On Fog and Fog+Mask the ball is hidden on "
           f"{min(hidden):.3f}-{max(hidden):.3f} of the probed steps (field `hidden_fraction`); on "
           "Clean and Mask it is visible, so those rows are a reference, not a memory test. The exit-height probe "
           "(`probes.exit`) is not used (unstable for Attn scratch Fog+Mask s3 in the twin file).",
           "- Input: `memory` = LSTM state [h, c] (256 values) for LSTM and Attn, the 512 features of the 4-frame "
           "stack for the CNN; `random` = the same quantity from an untrained twin (same architecture, torch "
           "seed 0, random weights) fed the same frames and carrying its own memory (`random_control.py`).",
           "- Fields: `r2` (all steps of the pass) and `r2_8_99` (steps 8 and later since the ball entered the "
           "agent's half; on the fogged views 8+ steps since it disappeared).",
           "- Probe: ridge regression on standardised inputs, 5-fold cross-validation over games (30 games, 6 per "
           "fold), ridge penalty chosen from {0.1, 1, 10, 100, 1e3, 1e4} by an inner 4-fold split of the training "
           "games; R^2 of the out-of-fold predictions pooled over the 5 folds. Trained and twin probes draw their "
           "own fold split from the same seeded generator (different splits, same scheme).",
           "- Rows: trained and twin from `analysis/probes_random.jsonl` where the model has a twin (its trained "
           "current-height probe is identical, to the last digit, to `analysis/probes.jsonl` for every such "
           "model); trained only from `analysis/probes.jsonl` otherwise (no twin for CNN/LSTM Clean and Mask "
           "models). `n` = probed steps (= all steps of all passes, 30 games); the size of the 8+ bin is not "
           "stored in the rows (the recordings are on the host only).",
           "- Return = frozen own-view mean return, 30 games (`evaluations/sweep_stochastic.jsonl`, "
           "`checkpoint_file == final.pt`).", "",
           "| model | view | seed | return | R^2 trained | R^2 trained 8+ | R^2 twin | R^2 twin 8+ | n steps | passes |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for arch, kind, view in groups(P):
        rows = []
        for seed in SEEDS:
            m = (arch, kind, view, seed)
            if m not in P:
                continue
            p = P[m]
            tw = p["untrained"] or {}
            rows.append((R.get(m, (np.nan,))[0], p["trained"]["r2"], p["trained"].get(DEEP_BIN), tw.get("r2"),
                         tw.get(DEEP_BIN)))
            out.append(f"| {model_name(arch, kind)} | {VIEW_NAME[view]} | s{seed} | {ret(rows[-1][0])} | "
                       f"{f2(rows[-1][1])} | {f2(rows[-1][2])} | {f2(rows[-1][3])} | {f2(rows[-1][4])} | "
                       f"{p['steps']} | {p['passes']} |")
        cols = list(zip(*rows))
        out.append(f"| **{model_name(arch, kind)}** | **{VIEW_NAME[view]}** | mean | {ret(mean(cols[0]))} | "
                   + " | ".join(f2(mean(c)) for c in cols[1:]) + " | | |")
        winners = [r for r in rows if r[0] > 0]
        if 0 < len(winners) < len(rows):
            cols = list(zip(*winners))
            out.append(f"| **{model_name(arch, kind)}** | **{VIEW_NAME[view]}** | mean of winning seeds "
                       f"({len(winners)}) | {ret(mean(cols[0]))} | " + " | ".join(f2(mean(c)) for c in cols[1:])
                       + " | | |")
    return out


def wipe_section(W, R):
    diffs = {m: abs(t["control"]["return_rate"] - t["control_b"]["return_rate"]) for m, t in W.items()}
    events = sorted({t[b]["events"] for t in W.values() for b in t})
    undecided = sum(t[b]["undecided"] for t in W.values() for b in t)
    worst = max(diffs, key=diffs.get)
    shown = {m: d for m, d in diffs.items() if (m[0], m[1]) in TABLE_CLUSTERS and m[2] in ("fog", "fog_mask")}
    out = ["## (b) Memory wipe (E4)", "",
           "- Source: `analysis/interventions/<run>__final.json`, field `totals[branch].return_rate` = returned / "
           "(returned + missed). Each incoming ball of the 30 evaluation games (own view) is replayed from an "
           "emulator snapshot taken when it first reaches x >= 30, under each branch.",
           "- Branches: `control` (no wipe); `wipe_before` (at the snapshot, ball still visible in the enemy half); "
           "`wipe_entry` (when the ball first reaches x >= 42, the fog's first column); `wipe_mid` (7 steps "
           "later). Recurrent agents: LSTM state set to zero once. CNN: every frame of its 4-frame stack replaced "
           "by the newest frame for 4 consecutive steps.",
           f"- Replays per model and branch: {', '.join(map(str, events))} (20 incoming balls per game, the cap, "
           f"x 30 games); undecided replays: {undecided} in all files.",
           f"- Noise floor: `control_b` replays the control with a different action seed. Max |control - control_b| "
           f"= {max(diffs.values()):.3f} over all {len(diffs)} models ({worst[0]} {KIND_NAME[worst[1]]} "
           f"{VIEW_NAME[worst[2]]} s{worst[3]}); {max(shown.values()):.3f} over the {len(shown)} models of the "
           f"figure (Fog and Fog+Mask; CNN, LSTM, Attn scratch, Attn curriculum).",
           "- No wipe file exists for the CNN and LSTM fine-tunes on Fog and Mask, nor for any Clean fine-tune "
           "(none was trained).", "",
           "| model | view | seed | return | no wipe | 2nd untouched | abs. diff | before fog | at fog entry | 7 steps in |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    branches = ("control", "control_b", None, "wipe_before", "wipe_entry", "wipe_mid")
    for arch, kind, view in groups(W):
        rows = []
        for seed in SEEDS:
            m = (arch, kind, view, seed)
            if m not in W:
                continue
            t = W[m]
            rows.append([R.get(m, (np.nan,))[0]] + [diffs[m] if b is None else t[b]["return_rate"] for b in branches])
            out.append(f"| {model_name(arch, kind)} | {VIEW_NAME[view]} | s{seed} | {ret(rows[-1][0])} | "
                       + " | ".join(f2(v) for v in rows[-1][1:]) + " |")
        cols = list(zip(*rows))
        out.append(f"| **{model_name(arch, kind)}** | **{VIEW_NAME[view]}** | mean | {ret(mean(cols[0]))} | "
                   + " | ".join(f2(mean(c)) for c in cols[1:]) + " |")
        winners = [r for r in rows if r[0] > 0]
        if 0 < len(winners) < len(rows):
            cols = list(zip(*winners))
            out.append(f"| **{model_name(arch, kind)}** | **{VIEW_NAME[view]}** | mean of winning seeds "
                       f"({len(winners)}) | {ret(mean(cols[0]))} | " + " | ".join(f2(mean(c)) for c in cols[1:])
                       + " |")
    return out


def timescale_section(T, R):
    out = ["## (c) LSTM memory timescales (E9)", "",
           "- Source: `analysis/rollout_summary.jsonl`, block `gates` (own-view recordings of the final "
           "checkpoints). Forget gates f are recomputed from the checkpoint's LSTM weights on the recorded encoder "
           "features and the previous step's h; per unit, mean f over the steps, half-life = ln 0.5 / ln(mean f) "
           "steps. `top10` = mean half-life of the 10 slowest of the 128 units; `f>0.9` = number of units whose "
           "mean f exceeds 0.9. Field `all` = every recorded step; `window` = only steps with the ball in the "
           "agent's half.",
           "- **Attn: not available.** The attn_lstm_wide recordings hold no encoder features (its LSTM input is "
           "the attention read-out), so `summarize_rollouts.py` computed no `gates` block for any Attn model.", "",
           "| model | view | seed | return | top10 half-life, all steps | top10 half-life, ball in agent's half | units f>0.9 | median half-life |",
           "|---|---|---|---|---|---|---|---|"]

    def hl(x):
        return f"{x:.1f}" if x < 1000 else f"{x:.3g}"
    for arch, kind, view in groups(T):
        for seed in SEEDS:
            m = (arch, kind, view, seed)
            if m not in T:
                continue
            g = T[m]
            out.append(f"| {model_name(arch, kind)} | {VIEW_NAME[view]} | s{seed} | {ret(R.get(m, (np.nan,))[0])} | "
                       f"{hl(g['all']['top10_half_life'])} | {hl(g['window']['top10_half_life'])} | "
                       f"{g['all']['units_f_over_0.9']} | {g['all']['median_half_life']:.2f} |")
    return out


def returns_section(R):
    out = ["## (d) Own-view returns of every model above", "",
           "Frozen evaluation, 30 games, stochastic policy, environment seeds 10000-10029 "
           "(`evaluations/sweep_stochastic.jsonl`, rows with `checkpoint_file == final.pt` and `eval_view == "
           "train_view`). 'Wins' = games won of 30. A model *wins its view* here if its mean return is > 0. The "
           "returns are also in the `return` column of every table above.", "",
           "| model | view | s1 | s2 | s3 | mean | games won (s1/s2/s3) |", "|---|---|---|---|---|---|---|"]
    for arch, kind, view in groups(R):
        vals = [R.get((arch, kind, view, s)) for s in SEEDS]
        out.append(f"| {model_name(arch, kind)} | {VIEW_NAME[view]} | "
                   + " | ".join(ret(v[0]) if v else "-" for v in vals)
                   + f" | {ret(mean([v[0] for v in vals if v]))} | "
                   + "/".join(str(v[1]) if v else "-" for v in vals) + " |")
    return out


def tex_table(P, W, R):
    def num(x, sign=False):
        if x is None or not np.isfinite(x):
            return "--"
        s = f"{x:+.1f}" if sign else f"{x:.2f}"
        return s.replace("-", "$-$").replace("+", "$+$")
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r" & & & \multicolumn{2}{c}{probe $R^2$, 8+ steps in} & \multicolumn{4}{c}{balls returned, memory wiped} \\",
             r"\cmidrule(lr){4-5} \cmidrule(lr){6-9}",
             r"model & seed & return & trained & untrained & no wipe & before fog & at fog entry & 7 steps in \\",
             r"\midrule"]
    for v, view in enumerate(("fog", "fog_mask")):
        if v:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{9}}{{l}}{{\emph{{trained on {VIEW_NAME[view]}}}}} \\")
        for arch, kind in TABLE_CLUSTERS:
            name = AGENT_NAME[arch] + (" (curriculum)" if kind == "finetune" else "")
            for seed in SEEDS:
                m = (arch, kind, view, seed)
                p, w = P.get(m), W.get(m)
                cells = [name if seed == 1 else "", str(seed), num(R[m][0], sign=True) if m in R else "--",
                         num(p["trained"].get(DEEP_BIN)) if p else "--",
                         num((p["untrained"] or {}).get(DEEP_BIN)) if p else "--"]
                cells += [num(w[b]["return_rate"]) if w else "--" for b in WIPES]
                lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    P, W, R, T = probes(), wipes(), returns(), timescales()
    text = ["# Numbers of figure `memory` (E3, E3b, E4, E9)", "",
            "Written by `scripts/paper_figures/numbers_memory.py` from the raw result files; do not edit by hand. "
            "Agents: cnn, lstm, attn_lstm_wide (\"Attn\"); final checkpoints only; 'curriculum' = fine-tune from "
            "the clean model at 10M steps, 5M steps on the view (for CNN and LSTM these are the original 5M "
            "fine-tunes, which fail on Fog+Mask; the paper's curriculum is the attention agent's). R^2 and return "
            "rates to two decimals, returns to one. 'mean' = mean over the seeds listed.", ""]
    text += probe_section(P, R) + [""] + wipe_section(W, R) + [""] + timescale_section(T, R) + [""] \
        + returns_section(R) + [""]
    text = "\n".join(text)
    NUMBERS.mkdir(parents=True, exist_ok=True)
    (NUMBERS / "memory.md").write_text(text)
    (NUMBERS / "table_memory.tex").write_text(tex_table(P, W, R))
    print(text)


if __name__ == "__main__":
    main()
