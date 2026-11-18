"""Loaders shared by the figure and table scripts, so that a figure and a table showing the same quantity read
the same rows.

A model of the paper is the final checkpoint (final.pt) of one plain run, named by its run folder:
    scratch/<arch>/<view>/seed_<n>                    15M steps on the view
    finetune/<arch>/clean_10.0M_to_<view>/seed_<n>    the curriculum: the clean model at 10M, then 5M on the view
model_of() turns a run name into the key (arch, kind, view, seed), kind = "scratch" or "finetune"; runs of the
curriculum-with-15M control (folder suffix "__ft15M") are not models and give None.
"""

import json
import re

import numpy as np

from style import AGENTS, ANALYSIS, EVALUATIONS, VIEWS, read_jsonl

RUN = re.compile(r"^(scratch|finetune)/([a-z_]+)/(?:clean_10\.0M_to_)?([a-z_]+)/seed_(\d+)$")
KIND_NAME = {"scratch": "scratch", "finetune": "curriculum"}
SEEDS = (1, 2, 3)

WIPES = ("control", "wipe_before", "wipe_entry", "wipe_mid")
PROBE_TARGET = "now"          # the ball's current height
DEEP_BIN = "r2_8_99"          # steps 8+ since the ball entered the agent's half (= the fog)


def model_of(run: str):
    """(arch, kind, view, seed) of a model's run name, or None (control runs)."""
    match = RUN.match(run or "")
    if not match:
        return None
    kind, arch, view, seed = match.groups()
    if arch not in AGENTS or view not in VIEWS:
        return None
    return arch, kind, view, int(seed)


def final_rows(path) -> dict:
    """{model: [rows]} of a JSON-lines result file, final checkpoints only."""
    out = {}
    for row in read_jsonl(path):
        model = model_of(row["run"])
        if model is not None and row["checkpoint"].endswith("final.pt"):
            out.setdefault(model, []).append(row)
    return out


def returns() -> dict:
    """{model: (mean return, games won, games)} of the frozen evaluation on the model's own view (30 games)."""
    out = {}
    for row in read_jsonl(EVALUATIONS / "sweep_stochastic.jsonl"):
        if row.get("checkpoint_file") != "final.pt" or row["eval_view"] != row["train_view"]:
            continue
        model = model_of(row["run"])
        if model is not None and model[2] == row["train_view"]:
            out[model] = (row["summary"]["mean_return"], row["summary"]["wins"], row["summary"]["episodes"])
    return out


def probes() -> dict:
    """{model: {"trained": {...}, "untrained": {...} or None, ...}}: probe of the ball's current height from the
    model's state ("trained") and from its untrained twin on the same frames ("untrained", when it has one)."""
    out = {}
    for row in read_jsonl(ANALYSIS / "probes.jsonl"):
        if not row["checkpoint"].endswith("/final.pt") or row["view"] != row["train_view"]:
            continue
        model = model_of(row["run"])
        if model is None:
            continue
        probe = row["probes"][PROBE_TARGET]
        out[model] = {"trained": probe["memory"], "untrained": probe.get("random"),
                      "steps": row["steps"], "passes": row["passes"], "hidden": row["hidden_fraction"]}
    return out


def wipes() -> dict:
    """{model: totals of results/analysis/interventions/<run>__final.json} (memory wipes, own view)."""
    out = {}
    for path in sorted((ANALYSIS / "interventions").glob("*__final.json")):
        row = json.loads(path.read_text())
        model = model_of(row["run"])
        if model is None or row["view"] != row["train_view"]:
            continue
        out[model] = row["totals"]
    return out


def mean(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


# ---------------------------------------------------------------- the attention agent
ATTN = "attn_lstm_wide"
BEFORE = (-8, -4)   # steps relative to fog entry, inclusive: "8-4 steps before the fog"
INSIDE = (1, 8)     # steps 1-8 inside the fog


def attention_rows() -> dict:
    """{model: row of attention_maps_attn_lstm_wide.json}: attention over the returned flights of the model's
    30 evaluation games, aligned on the step the ball enters the agent's half (x >= 42, where the fog starts)."""
    out = {}
    for row in json.loads((ANALYSIS / f"attention_maps_{ATTN}.json").read_text()):
        assert row["recording"].endswith("__final.npz") and row["view"] == row["train_view"]
        out[model_of(row["run"])] = row
    return out


def window(steps, lo: int, hi: int) -> np.ndarray:
    s = np.asarray(steps)
    return (s >= lo) & (s <= hi)


def head_curve(row: dict, target: str, lo: int, hi: int) -> tuple[int, np.ndarray]:
    """Cross-validated head: the head with the most weight on `target` over steps lo..hi on the even-numbered
    flights, and its curve (all steps) on the odd-numbered flights, so choosing the best of eight heads does not
    flatter it."""
    even = np.asarray(row["heads"]["even"][target])  # (heads, steps)
    head = int(even[:, window(row["steps"], lo, hi)].mean(1).argmax())
    return head, np.asarray(row["heads"]["odd"][target])[head]
