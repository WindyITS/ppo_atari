"""Regenerate every figure and table of the paper, and print the numbers its text quotes.

    uv run python scripts/paper_figures/make_all.py

Figures go to results/figures/ (<name>.pdf for LaTeX, <name>.png for viewing), tables to results/tables/
(<name>.tex); the paper (paper/main.tex) includes them from there. Every script reads only the result files in
results/analysis/ and results/evaluations/, except fig_views.py and fig_agents.py, which need no result file:
they run the game and the model code of src/pong_rl. Each script runs in its own process, so it can also be run
alone.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = (
    # figures, in the order of the paper
    "fig_views.py",          # Fig. 1  views.pdf          the four views
    "fig_agents.py",         # Fig. 2  agents.pdf         the three agents
    "fig_shortcut.py",       # Fig. 3  shortcut.pdf       opponent's paddle shifted
    "fig_memory.py",         # Fig. 4  memory.pdf         probes and memory wipes
    "fig_attention.py",      # Fig. 5  attention.pdf      attention on Fog+Mask
    "fig_cnn_blind.py",      # Fig. 6  cnn_blind.pdf      ball erased, rally regularity
    "fig_learning.py",       # Fig. 7  learning.pdf       training return on Fog+Mask
    # tables
    "table_returns.py",      # Tab. 3 and 6  table_returns.tex, table_controls.tex
    "table_interventions.py",  # Tab. 4  table_interventions.tex
    "table_fog_memory.py",   # Tab. 5  table_fog_memory.tex
    "table_memory.py",       # Tab. 7  table_memory.tex
    "table_attention.py",    # Tab. 8  table_attention.tex
    # numbers quoted in the text only
    "numbers_fog_exposure.py",
    "numbers_text.py",
)


def main() -> None:
    for script in SCRIPTS:
        print(f"== {script}", flush=True)
        subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
