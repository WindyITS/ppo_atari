"""Table of the report's Section 5.3: how much the agents rely on a remembered ball when only part of the
screen is hidden. Written to paper/numbers/table_fog_memory.tex (per seed, scratch models unless noted).

    uv run python scripts/paper_figures/numbers_fog_memory.py

Block 1 (analysis/interventions/*.json, 600 replayed flights per model): hit rate of the LSTM with its memory
untouched and wiped as the ball enters the agent's half, by training view.
Block 2 (analysis/commit_hold.jsonl, 200 replayed flights per model): hit rate of the models trained on Fog
with the ball untouched and erased from the agent's frames for the whole flight.
"""

from memory_data import wipes
from numbers_shortcut_cnn import final_rows
from style import AGENT_NAME, ANALYSIS, NUMBERS, VIEW_NAME

SEEDS = (1, 2, 3)


def f(v: float) -> str:
    return f"{v:.2f}"  # same rounding as table_memory.tex, which shows some of the same numbers


def main() -> None:
    w = wipes()                                        # {(arch, kind, view, seed): totals}
    hold = final_rows(ANALYSIS / "commit_hold.jsonl")  # {(arch, view, kind, seed): [row]}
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
                             ("attn_lstm_wide", "curriculum", AGENT_NAME["attn_lstm_wide"] + " (curriculum)")):
        br = [hold[(arch, "fog", kind, s)][0]["branches"] for s in SEEDS]
        lines.append(f"{name} & " + " & ".join(f(b["control"]["return_rate"]) for b in br) + " & "
                     + " & ".join(f(b["blind"]["return_rate"]) for b in br) + r" \\")
    lines += [r"\midrule",
              r"\multicolumn{7}{@{}l}{\emph{Fog+Mask CNN: paddle held still}} \\"]
    br = [hold[("cnn", "fog_mask", "scratch", s)][0]["branches"] for s in SEEDS]
    lines.append("CNN & " + " & ".join(f(b["control"]["return_rate"]) for b in br) + " & "
                 + " & ".join(f(b["hold_stack"]["return_rate"]) for b in br) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = NUMBERS / "table_fog_memory.tex"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
