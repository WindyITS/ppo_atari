"""Shared look of every figure of the report (paper/main.tex, CVPR two-column template).

Each figure script in this folder imports this module, so that all figures read as one system:

    from style import *            # run as: uv run python scripts/paper_figures/<name>.py

Rules the figures follow
- Width is exactly one column (COL_W) or the full text width (FULL_W), so the PDF is included at scale 1 and
  the 7.5 pt labels stay 7.5 pt on the page.
- One colour per agent everywhere (AGENT_COLOUR); the curriculum variant of the attention agent keeps the
  attention colour and is drawn hollow / dashed. Text is always ink, never the series colour.
- Seeds are shown as individual dots whenever there are only three of them; no error bars over 3 points.
- No titles inside figures (the caption carries them); panel tags "(a)", "(b)" at the top-left via panel_tag().
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "analysis"
EVALUATIONS = ROOT / "evaluations"
OUT = ROOT / "paper" / "figures"
NUMBERS = ROOT / "paper" / "numbers"

# Page geometry of the CVPR template (inches).
COL_W = 3.25
FULL_W = 6.875

# Agents. Keys are the `arch` values of the result files.
AGENTS = ("cnn", "lstm", "attn_lstm_wide")
AGENT_NAME = {"cnn": "CNN", "lstm": "LSTM", "attn_lstm_wide": "Attn"}
AGENT_COLOUR = {"cnn": "#2a78d6", "lstm": "#eb6834", "attn_lstm_wide": "#1baf7a"}
CURRICULUM_NAME = "Attn (curriculum)"

# Views. Keys are the `train_view` / `view` values of the result files.
VIEWS = ("clean", "mask", "fog", "fog_mask")
VIEW_NAME = {"clean": "Clean", "mask": "Mask", "fog": "Fog", "fog_mask": "Fog+Mask"}

INK = "#0b0b0b"       # text, axis labels
INK_2 = "#52514e"     # ticks, secondary text
NEUTRAL = "#8a8985"   # reference lines, untrained baselines, "other" marks
GRID = "#e4e3df"
BAD = "#c8362b"       # only for marking an intervention / damage, never for an agent
# The game's own colours, for drawings of the screen.
COURT, FOG_TINT, BALL = "#904a14", "#c39876", "#ececec"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "lines.linewidth": 1.3, "lines.markersize": 3.5,
    "legend.frameon": False, "legend.handlelength": 1.4, "legend.borderaxespad": 0.2,
    "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.constrained_layout.use": True,
})


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSON-lines file. Blank, NUL or torn lines (power cuts mid-write) are skipped."""
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip().strip("\x00")
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def panel_tag(ax, tag: str, title: str = "") -> None:
    """'(a) title' above the top-left corner of an axis."""
    ax.set_title(f"({tag}) {title}".rstrip(), loc="left", fontsize=7.5, pad=3, color=INK)


def save(fig, name: str) -> None:
    """Write paper/figures/<name>.pdf (for LaTeX) and .png (for a quick look). No tight bbox: the figure
    keeps the exact width it was created with."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf")
