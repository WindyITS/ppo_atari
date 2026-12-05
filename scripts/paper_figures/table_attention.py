"""Table `table_attention` (Table 8, appendix, tab:attention): the attention agent on Fog+Mask, per model.

    uv run python scripts/paper_figures/table_attention.py

Sources (attention agent, final models trained on Fog+Mask, on their training view):
- return: results/evaluations/sweep_stochastic.jsonl, mean of the 30 evaluation games;
- ball head on ball: results/analysis/attention_maps_attn_lstm_wide.json, the returned flights of the 30
  evaluation games aligned on the step the ball enters the agent's half (fog entry). Ball head = the head with
  the most weight on the ball's 3x3 cells 8-4 steps before fog entry, chosen on the even-numbered flights; its
  weight on those cells (the ball's true, hidden position once in the fog) is read on the odd-numbered flights,
  8-4 steps before fog entry ("before") and 1-8 steps after ("inside");
- balls returned and memory error: results/analysis/attention_block_controls.jsonl, 200 incoming flights
  replayed from a snapshot under each branch: control; the ball's cells removed from every head's attention
  while the ball is visible before the fog (ball blocked); the same attention mass removed elsewhere (matched
  block); the ball erased from the frames. Attention removed = the attention the ball block and the matched
  block take away (`removed_attention`), averaged over heads and over the blocked steps. Memory error = mean
  absolute error (px) of a linear probe of the hidden ball's height from the LSTM state, over the steps the
  ball is hidden.
"""

from load import (
    ATTN,
    BEFORE,
    INSIDE,
    attention_rows,
    head_curve,
    model_of,
    returns,
    window,
)
from style import ANALYSIS, read_jsonl, write_table

BRANCHES = ("control", "block_ball", "block_matched", "erase_ball")


def f(v: float, d: int = 2) -> str:
    v = v + (1e-9 if v >= 0 else -1e-9)  # round halves away from zero (195/200 = 0.975 -> 0.98)
    return f"{v:.{d}f}"


def main() -> None:
    att, ret = attention_rows(), returns()
    block = {}
    for r in read_jsonl(ANALYSIS / "attention_block_controls.jsonl"):
        if r["arch"] == ATTN and r["checkpoint"].endswith("final.pt"):
            block[model_of(r["run"])] = r["branches"]
    models = sorted((m for m in block if m[2] == "fog_mask"), key=lambda m: (m[1] != "scratch", m[3]))

    lines = [r"\begin{tabular}{@{}l r cc cccc cc cc@{}}", r"\toprule",
             (r" & & \multicolumn{2}{c}{ball head on ball} & \multicolumn{4}{c}{balls returned} "
              r"& \multicolumn{2}{c}{attention removed} & \multicolumn{2}{c}{memory error (px)} \\"),
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-8}\cmidrule(lr){9-10}\cmidrule(l){11-12}",
             (r"Attn on Fog+Mask & return & before & inside & untouched & ball blocked & matched block & ball erased "
              r"& ball & matched & untouched & ball blocked \\"), r"\midrule"]
    for m in models:
        _, kind, _, seed = m
        row = att[m]
        _, curve = head_curve(row, "ball", *BEFORE)
        before, inside = curve[window(row["steps"], *BEFORE)].mean(), curve[window(row["steps"], *INSIDE)].mean()
        returned = [f(block[m][b]["return_rate"]) for b in BRANCHES]
        removed = [f(block[m][b]["removed_attention"]) for b in ("block_ball", "block_matched")]
        error = [f(block[m][b]["probe_mae"], 1) for b in ("control", "block_ball")]
        name = f"{'scratch' if kind == 'scratch' else 'curriculum'} s{seed}"
        lines.append(f"{name} & ${ret[m][0]:+.1f}$ & {f(before)} & {f(inside)} & " + " & ".join(returned)
                     + " & " + " & ".join(removed) + " & " + " & ".join(error) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("table_attention", lines)


if __name__ == "__main__":
    main()
