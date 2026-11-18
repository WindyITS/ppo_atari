"""Numbers behind the attention figure, recomputed from the raw result files (attention agent only).

    uv run python scripts/paper_figures/numbers_attention.py     # prints, and writes paper/numbers/attention.md
                                                                  # and paper/numbers/table_attention.tex

Sources (wide attention agent `attn_lstm_wide` only, final checkpoints only)
- analysis/attention_maps_attn_lstm_wide.json (E13): per recording (30 frozen-evaluation games on the model's own
  view), returned flights aligned on the step the ball enters the agent's half (x >= 42, where the fog starts),
  steps -12..+14; attention on the ball's 3x3 cells and on the opponent paddle's cells, mean over heads and per
  head on even- and odd-numbered flights.
- analysis/attention_block.jsonl (E10) and analysis/attention_block_controls.jsonl (E16): 200 incoming flights
  per model replayed from a snapshot (10 games, env seeds 20000-20009) under each branch.
- evaluations/sweep_stochastic.jsonl (E1/E12): own-view return of each model (30 games, final.pt rows).

Cross-validated heads: a head is chosen on the even-numbered flights and its value is read on the odd-numbered
flights, so choosing the best of eight heads does not flatter it. Ball head = the head with the most weight on
the ball 8-4 steps before fog entry; paddle head = the head with the most weight on the opponent paddle in steps
1-8 after fog entry.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *  # noqa: E402,F401,F403

ARCH = "attn_lstm_wide"
BEFORE = (-8, -4)   # steps relative to fog entry, inclusive: "8-4 steps before the fog"
INSIDE = (1, 8)     # steps 1-8 inside the fog
KIND_NAME = {"scratch": "scratch", "finetune": "curriculum"}
ORDER_KIND = ("scratch", "finetune")


# ----- model identity -----

def model_id(run: str) -> tuple[str, str, int]:
    """(view, kind, seed) of a run path such as finetune/attn_lstm_wide/clean_10.0M_to_fog_mask/seed_2."""
    parts = run.strip("/").split("/")
    i = parts.index(ARCH)
    kind, view, seed = parts[i - 1], parts[i + 1], int(parts[i + 2].split("_")[1])
    if kind == "finetune":
        view = view.split("_to_")[1]
    return view, kind, seed


def model_label(kind: str, seed: int, short: bool = False) -> str:
    if short:
        return f"{'scr.' if kind == 'scratch' else 'cur.'} s{seed}"
    return f"{KIND_NAME[kind]} s{seed}"


def sort_key(key: tuple[str, str, int]):
    view, kind, seed = key
    return VIEWS.index(view), ORDER_KIND.index(kind), seed


# ----- E13 attention over a flight -----

def window(steps: list[int], lo: int, hi: int) -> np.ndarray:
    s = np.asarray(steps)
    return (s >= lo) & (s <= hi)


def attention_rows() -> dict:
    rows = json.loads((ANALYSIS / f"attention_maps_{ARCH}.json").read_text())
    out = {}
    for r in rows:
        assert r["recording"].endswith("__final.npz") and r["view"] == r["train_view"]
        out[model_id(r["run"])] = r
    return out


def chosen_head(row: dict, target: str, lo: int, hi: int, half: str = "even") -> int:
    curves = np.asarray(row["heads"][half][target])  # (heads, steps)
    return int(curves[:, window(row["steps"], lo, hi)].mean(1).argmax())


def head_curve(row: dict, target: str, lo: int, hi: int) -> tuple[int, np.ndarray]:
    """Head chosen on even flights over steps lo..hi; its curve on odd flights (all steps)."""
    head = chosen_head(row, target, lo, hi)
    return head, np.asarray(row["heads"]["odd"][target])[head]


def e13_summary(row: dict) -> dict:
    steps = row["steps"]
    wb, wi = window(steps, *BEFORE), window(steps, *INSIDE)
    bh, bc = head_curve(row, "ball", *BEFORE)
    ph, pc = head_curve(row, "enemy_paddle", *INSIDE)
    mean_ball, mean_pad = np.asarray(row["mean"]["ball"]), np.asarray(row["mean"]["enemy_paddle"])
    n = row["flights"]
    return {"flights": n, "even": (n + 1) // 2, "odd": n // 2,
            "ball_head": bh, "ball_before": bc[wb].mean(), "ball_inside": bc[wi].mean(),
            "paddle_head": ph, "paddle_before": pc[wb].mean(), "paddle_inside": pc[wi].mean(),
            "mean_ball_before": mean_ball[wb].mean(), "mean_ball_inside": mean_ball[wi].mean(),
            "mean_paddle_before": mean_pad[wb].mean(), "mean_paddle_inside": mean_pad[wi].mean(),
            "uniform_ball": row["uniform"]["ball"], "uniform_paddle": row["uniform"]["enemy_paddle"]}


# ----- E10 / E16 attention block -----

def block_rows() -> dict:
    """{model: {"e10": row, "e16": row or None}} for the attention agent's final checkpoints."""
    out = {}
    for name, tag in (("attention_block.jsonl", "e10"), ("attention_block_controls.jsonl", "e16")):
        for r in read_jsonl(ANALYSIS / name):
            if r["arch"] != ARCH or not r["checkpoint"].endswith("final.pt"):
                continue
            run = "/".join(Path(r["checkpoint"]).parts[1:-1])
            key = model_id(run)
            assert key[0] == r["view"] == r["train_view"]
            out.setdefault(key, {"e10": None, "e16": None})[tag] = r
    return out


BRANCHES = (  # (name in the files, label); E10 has control_b and block_sham, E16 block_matched and erase_block
    ("control", "control"), ("control_b", "control, 2nd action seed"), ("block_ball", "ball blocked"),
    ("block_sham", "sham (mirrored height)"), ("block_matched", "matched block elsewhere"),
    ("erase_ball", "ball erased"), ("erase_block", "erased + blocked"))


def branch(rows: dict, name: str) -> dict | None:
    """A branch's numbers; branches in both files (control, block_ball, erase_ball) are taken from E16 when it
    exists so that every condition of the figure comes from the same replays (they are identical anyway)."""
    for tag in ("e16", "e10"):
        r = rows[tag]
        if r is not None and name in r["branches"]:
            return r["branches"][name]
    return None


def check_shared(rows: dict) -> list[str]:
    """Branches present in both files must agree (same flights, same action seeds)."""
    issues = []
    if rows["e10"] is None or rows["e16"] is None:
        return issues
    for name in ("control", "block_ball", "erase_ball"):
        a, b = rows["e10"]["branches"][name], rows["e16"]["branches"][name]
        for k in ("return_rate", "probe_mae"):
            if abs(a[k] - b[k]) > 1e-9:
                issues.append(f"{name}.{k}: E10 {a[k]:.3f} vs E16 {b[k]:.3f}")
    return issues


# ----- own-view return -----

def own_returns() -> dict:
    out = {}
    for r in read_jsonl(EVALUATIONS / "sweep_stochastic.jsonl"):
        if r.get("arch") != ARCH or r.get("checkpoint_file") != "final.pt" or r["eval_view"] != r["train_view"]:
            continue
        key = model_id(r["run"])
        assert key not in out, f"duplicate evaluation row for {key}"
        out[key] = (r["summary"]["mean_return"], len(r["episodes"]))
    return out


# ----- output -----

def f(v, d=2, signed=False):
    if v is None:
        return "n/a"
    v = v + (1e-9 if v >= 0 else -1e-9)  # round halves away from zero (195/200 = 0.975 -> 0.98)
    return f"{v:+.{d}f}" if signed else f"{v:.{d}f}"


def build() -> tuple[str, str]:
    att, blk, ret = attention_rows(), block_rows(), own_returns()
    md = ["# Attention agent (attn_lstm_wide): numbers behind Figure `attention` and Table `table_attention`",
          "", "Written by `scripts/paper_figures/numbers_attention.py`; every number is recomputed from the raw "
          "files named there. Models: final checkpoints; scratch = 15M steps on the view, curriculum = clean "
          "model at 10M then 5M on the view. 'Fog entry' = the step the ball enters the agent's half "
          "(x >= 42); on Clean and Mask there is no fog and the same alignment marks the midline.", ""]

    # c. own-view return (first: identifies winners and unfinished learners)
    md += ["## Own-view frozen return (30 games, `evaluations/sweep_stochastic.jsonl`, final.pt)", "",
           "| view | model | return | games |", "|---|---|---|---|"]
    for key in sorted(ret, key=sort_key):
        md.append(f"| {VIEW_NAME[key[0]]} | {model_label(key[1], key[2])} | {ret[key][0]:+.1f} | {ret[key][1]} |")

    # a. E13
    md += ["", "## E13 attention over a flight (`analysis/attention_maps_attn_lstm_wide.json`)", "",
           f"Ball head: chosen on even flights by its weight on the ball's 3x3 cells {-BEFORE[0]}-{-BEFORE[1]} "
           f"steps before fog entry; values on odd flights. Paddle head: chosen on even flights by its weight on "
           f"the opponent paddle's cells in steps {INSIDE[0]}-{INSIDE[1]} after entry; values on odd flights. "
           "'Before' = steps -8..-4, 'inside' = steps +1..+8 (for the ball the weight is on the cells of its true, "
           "hidden position). Mean = mean over the 8 heads, all returned flights. Head indices are 0-7.", "",
           "| view | model | flights (even/odd) | ball head | ball head on ball: before / inside | "
           "mean heads on ball: before / inside | uniform ball | paddle head | paddle head on opp. paddle: "
           "before / inside | mean heads on opp. paddle: before / inside | uniform paddle |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    e13 = {}
    for key in sorted(att, key=sort_key):
        s = e13[key] = e13_summary(att[key])
        md.append(f"| {VIEW_NAME[key[0]]} | {model_label(key[1], key[2])} | {s['flights']} ({s['even']}/{s['odd']}) "
                  f"| {s['ball_head']} | {f(s['ball_before'])} / {f(s['ball_inside'])} | "
                  f"{f(s['mean_ball_before'])} / {f(s['mean_ball_inside'])} | {f(s['uniform_ball'])} | "
                  f"{s['paddle_head']} | {f(s['paddle_before'])} / {f(s['paddle_inside'])} | "
                  f"{f(s['mean_paddle_before'])} / {f(s['mean_paddle_inside'])} | {f(s['uniform_paddle'])} |")

    def rng(keys, field):
        v = [e13[k][field] for k in keys]
        return f"{min(v):.2f}-{max(v):.2f}"
    winners = [k for k in e13 if k[0] == "fog_mask" and ret[k][0] > 0]
    fog = [k for k in e13 if k[0] == "fog"]
    md += ["", f"Fog+Mask winners ({', '.join(model_label(k[1], k[2]) for k in sorted(winners, key=sort_key))}): "
           f"ball head on the ball before the fog {rng(winners, 'ball_before')}, inside {rng(winners, 'ball_inside')}. "
           f"Fog models: paddle head on the opponent paddle inside the fog {rng(fog, 'paddle_inside')}, before "
           f"{rng(fog, 'paddle_before')}; mean over heads inside {rng(fog, 'mean_paddle_inside')}."]

    # b. E10 / E16
    md += ["", "## E10 / E16 attention block (`analysis/attention_block.jsonl`, `analysis/attention_block_controls.jsonl`)",
           "", "Each incoming flight is replayed from a snapshot; the block acts only while the ball is visible before "
           "the fog. Return rate = share of decided flights in which the ball is returned. Probe = ridge probe of "
           "the hidden ball's height from [h, c], fit on the model's own recorded games, error = mean absolute error "
           "(px) over the steps the ball is hidden in the agent's half. Mass = mean attention weight (mean over heads) "
           "the block removed per blocked step. control, ball blocked and ball erased are identical in the two files "
           "(checked); sham and the 2nd-seed control exist only in E10, matched block and erased+blocked only in "
           "E16 (run on Fog+Mask only).", "",
           "| view | model | flights | " + " | ".join(lbl for _, lbl in BRANCHES) + " | mass removed: ball / sham / "
           "matched | probe px: " + " / ".join(lbl for _, lbl in BRANCHES) + " | probe CV R^2 |",
           "|---|---|---|" + "---|" * len(BRANCHES) + "---|---|---|"]
    notes = []
    for key in sorted(blk, key=sort_key):
        rows = blk[key]
        notes += [f"{model_label(key[1], key[2])} {key[0]}: {i}" for i in check_shared(rows)]
        events = {rows[t]["events"] for t in ("e10", "e16") if rows[t] is not None}
        cells = [f(branch(rows, b)["return_rate"]) if branch(rows, b) else "n/a" for b, _ in BRANCHES]
        mass = [f(branch(rows, b).get("removed_attention")) if branch(rows, b) else "n/a"
                for b in ("block_ball", "block_sham", "block_matched")]
        probe = [f(branch(rows, b)["probe_mae"], 1) if branch(rows, b) else "n/a" for b, _ in BRANCHES]
        md.append(f"| {VIEW_NAME[key[0]]} | {model_label(key[1], key[2])} | {'/'.join(map(str, sorted(events)))} | "
                  + " | ".join(cells) + " | " + " / ".join(mass) + " | " + " / ".join(probe)
                  + f" | {f(rows['e10']['probe_cv_r2'])} |")
    md += ["", "Notes: " + ("; ".join(notes) if notes else "branches shared by E10 and E16 agree exactly for every model.")
           + " The sham block's removed mass is not stored in E10 (n/a). The matched block takes at least one cell, "
           "so when the ball's block holds little attention it removes more than the ball block (scratch s2), and "
           "when few attended cells are allowed it removes less (curriculum s1: 0.13 against 0.42). "
           "Removed mass is measured in each branch's own replay, so it can differ between branches."]

    # table
    tex = [r"\begin{tabular}{@{}l r cc cccc cc@{}}", r"\toprule",
           r" & & \multicolumn{2}{c}{ball head on ball} & \multicolumn{4}{c}{balls returned} "
           r"& \multicolumn{2}{c}{memory error (px)} \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-8}\cmidrule(l){9-10}",
           r"Attn on Fog+Mask & return & before & inside & control & ball blocked & matched block & ball erased "
           r"& control & ball blocked \\", r"\midrule"]
    for key in sorted([k for k in blk if k[0] == "fog_mask"], key=sort_key):
        rows, s = blk[key], e13[key]
        rr = [f(branch(rows, b)["return_rate"]) for b in ("control", "block_ball", "block_matched", "erase_ball")]
        pe = [f(branch(rows, b)["probe_mae"], 1) for b in ("control", "block_ball")]
        tex.append(f"{model_label(key[1], key[2])} & ${ret[key][0]:+.1f}$ & {f(s['ball_before'])} & "
                   f"{f(s['ball_inside'])} & " + " & ".join(rr) + " & " + " & ".join(pe) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(md) + "\n", "\n".join(tex) + "\n"


def main():
    md, tex = build()
    NUMBERS.mkdir(parents=True, exist_ok=True)
    (NUMBERS / "attention.md").write_text(md)
    (NUMBERS / "table_attention.tex").write_text(tex)
    print(md)
    print(tex)


if __name__ == "__main__":
    main()
