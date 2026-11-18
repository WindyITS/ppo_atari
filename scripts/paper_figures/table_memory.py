"""Table `table_memory` (Table 7, appendix, tab:memory): probes and memory wipes per model, the numbers of
Figure `memory` (fig_memory.py).

    uv run python scripts/paper_figures/table_memory.py

Sources (final models trained on Fog and Fog+Mask, on their training view):
- return: results/evaluations/sweep_stochastic.jsonl, mean of the 30 evaluation games;
- probe R^2: results/analysis/probes.jsonl, held-out R^2 of a linear probe for the hidden ball's height, 8 or
  more steps into the fog, from the trained model ("trained") and from its untrained twin ("untrained"; "--" for
  a model without a twin);
- balls returned: results/analysis/interventions/*.json, share of 600 replayed flights returned with the memory
  untouched or wiped before the fog, at fog entry or 7 steps in.
"""

import numpy as np

from load import DEEP_BIN, SEEDS, WIPES, probes, returns, wipes
from style import AGENT_NAME, VIEW_NAME, write_table

CLUSTERS = (("cnn", "scratch"), ("lstm", "scratch"), ("attn_lstm_wide", "scratch"), ("attn_lstm_wide", "finetune"))


def num(x, sign=False):
    if x is None or not np.isfinite(x):
        return "--"
    s = f"{x:+.1f}" if sign else f"{x:.2f}"
    return s.replace("-", "$-$").replace("+", "$+$")


def main() -> None:
    P, W, R = probes(), wipes(), returns()
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r" & & & \multicolumn{2}{c}{probe $R^2$, 8+ steps in} & \multicolumn{4}{c}{balls returned, memory wiped} \\",
             r"\cmidrule(lr){4-5} \cmidrule(lr){6-9}",
             r"model & seed & return & trained & untrained & no wipe & before fog & at fog entry & 7 steps in \\",
             r"\midrule"]
    for v, view in enumerate(("fog", "fog_mask")):
        if v:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{9}}{{l}}{{\emph{{trained on {VIEW_NAME[view]}}}}} \\")
        for arch, kind in CLUSTERS:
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
    write_table("table_memory", lines)


if __name__ == "__main__":
    main()
