"""Data of the memory figure and its numbers file (E3 / E3b probes, E4 wipes, E9 timescales, own-view returns).

Shared by fig_memory.py and numbers_memory.py, so the figure and the numbers come from the same rows.
Only final checkpoints, only the three agents of the paper (cnn, lstm, attn_lstm_wide), only the plain runs
(`<kind>/<arch>/<view or clean_10.0M_to_<view>>/seed_<n>`; control runs with a `__<tag>` are left out).
"""

import json
import re

import numpy as np

from style import AGENTS, ANALYSIS, EVALUATIONS, VIEWS, read_jsonl

RUN = re.compile(r"^(scratch|finetune)/([a-z_]+)/(?:clean_10\.0M_to_)?([a-z_]+)/seed_(\d+)$")
WIPES = ("control", "wipe_before", "wipe_entry", "wipe_mid")
WIPE_LABEL = {"control": "no wipe", "wipe_before": "before fog", "wipe_entry": "at fog entry",
              "wipe_mid": "7 steps in"}
PROBE_TARGET = "now"          # the ball's current height (the exit-height probe is unstable for one model)
DEEP_BIN = "r2_8_99"          # steps 8+ since the ball entered the agent's half (= the fog)


def model_of(run: str):
    """(arch, kind, train_view, seed) of a plain run name, or None (control runs, other agents)."""
    match = RUN.match(run or "")
    if not match:
        return None
    kind, arch, view, seed = match.groups()
    if arch not in AGENTS or view not in VIEWS:
        return None
    return arch, kind, view, int(seed)


def returns() -> dict:
    """Frozen own-view mean return (30 games) of each final checkpoint: {model: (mean_return, wins)}."""
    out = {}
    for row in read_jsonl(EVALUATIONS / "sweep_stochastic.jsonl"):
        if row.get("checkpoint_file") != "final.pt" or row["eval_view"] != row["train_view"]:
            continue
        model = model_of(row["run"])
        if model is not None and model[2] == row["train_view"]:
            out[model] = (row["summary"]["mean_return"], row["summary"]["wins"], row["summary"]["episodes"])
    return out


def probes() -> dict:
    """{model: {"trained": {...}, "untrained": {...} or None, "source": file, "steps", "passes", "hidden"}}.

    The trained probe is read from probes_random.jsonl when the model has an untrained twin there (its
    current-height trained probe is identical to probes.jsonl: same fold split), else from probes.jsonl."""
    out = {}
    for name in ("probes.jsonl", "probes_random.jsonl"):  # the second overrides the first
        for row in read_jsonl(ANALYSIS / name):
            if not row["checkpoint"].endswith("/final.pt") or row["view"] != row["train_view"]:
                continue
            model = model_of(row["run"])
            if model is None:
                continue
            probe = row["probes"][PROBE_TARGET]
            out[model] = {"trained": probe["memory"], "untrained": probe.get("random"), "source": name,
                          "frame": probe.get("frame"),
                          "steps": row["steps"], "passes": row["passes"], "hidden": row["hidden_fraction"]}
    return out


def wipes() -> dict:
    """{model: totals of analysis/interventions/<run>__final.json} (own view)."""
    out = {}
    for path in sorted((ANALYSIS / "interventions").glob("*__final.json")):
        row = json.loads(path.read_text())
        model = model_of(row["run"])
        if model is None or row["view"] != row["train_view"]:
            continue
        out[model] = row["totals"]
    return out


def timescales() -> dict:
    """{model: gates block of rollout_summary.jsonl} for models whose recording had the encoder features."""
    out = {}
    for row in read_jsonl(ANALYSIS / "rollout_summary.jsonl"):
        if "gates" not in row or not row["checkpoint"].endswith("/final.pt") or row["view"] != row["train_view"]:
            continue
        model = model_of(row["run"])
        if model is not None:
            out[model] = row["gates"]
    return out


def mean(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")
