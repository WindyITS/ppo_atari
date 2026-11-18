"""Table `table_fog_memory` (Table 5, tab:fogmemory): three interventions on replayed flights, per seed.

    uv run python scripts/paper_figures/table_fog_memory.py

Hit rate = share of the replayed incoming flights whose ball the agent returns; scratch models unless noted.
- Top (results/analysis/interventions/*.json, 600 flights per model): the LSTM with its memory untouched and
  wiped as the ball enters the agent's half, by training view.
- Middle (results/analysis/commit_hold.jsonl, 200 flights per model): the models trained on Fog with the ball
  untouched and erased from the agent's frames for the whole flight.
- Bottom (same file): the Fog+Mask CNN untouched and with its paddle held still from the start of the flight
  until its frames no longer show the ball.
"""

from load import SEEDS, final_rows, wipes
from style import AGENT_NAME, ANALYSIS, VIEW_NAME, write_table


def f(v: float) -> str:
    return f"{v:.2f}"  # same rounding as table_memory, which shows some of the same numbers


def main() -> None:
    w = wipes()                                        # {(arch, kind, view, seed): totals}
    hold = final_rows(ANALYSIS / "commit_hold.jsonl")  # {(arch, kind, view, seed): [row]}
    lines = [r"\setlength{\tabcolsep}{3.2pt}",
             r"\begin{tabular}{@{}l ccc @{\hspace{10pt}} ccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{untouched} & \multicolumn{3}{c}{after the change} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"seed & 1 & 2 & 3 & 1 & 2 & 3 \\", r"\midrule",
             r"\multicolumn{7}{@{}l}{\emph{LSTM: memory wiped at fog entry}} \\"]
    for view in ("mask", "fog", "fog_mask"):
        rows = [w[("lstm", "scratch", view, s)] for s in SEEDS]
        lines.append(f"trained on {VIEW_NAME[view]} & "
                     + " & ".join(f(r["control"]["return_rate"]) for r in rows) + " & "
                     + " & ".join(f(r["wipe_entry"]["return_rate"]) for r in rows) + r" \\")
    lines += [r"\midrule",
              r"\multicolumn{7}{@{}l}{\emph{Fog models: ball erased for the flight}} \\"]
    for arch, kind, name in (("cnn", "scratch", AGENT_NAME["cnn"]), ("lstm", "scratch", AGENT_NAME["lstm"]),
                             ("attn_lstm_wide", "scratch", AGENT_NAME["attn_lstm_wide"]),
                             ("attn_lstm_wide", "finetune", AGENT_NAME["attn_lstm_wide"] + " (curriculum)")):
        br = [hold[(arch, kind, "fog", s)][0]["branches"] for s in SEEDS]
        lines.append(f"{name} & " + " & ".join(f(b["control"]["return_rate"]) for b in br) + " & "
                     + " & ".join(f(b["blind"]["return_rate"]) for b in br) + r" \\")
    lines += [r"\midrule",
              r"\multicolumn{7}{@{}l}{\emph{Fog+Mask CNN: paddle held still}} \\"]
    br = [hold[("cnn", "scratch", "fog_mask", s)][0]["branches"] for s in SEEDS]
    lines.append("CNN & " + " & ".join(f(b["control"]["return_rate"]) for b in br) + " & "
                 + " & ".join(f(b["hold_stack"]["return_rate"]) for b in br) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("table_fog_memory", lines)


if __name__ == "__main__":
    main()
