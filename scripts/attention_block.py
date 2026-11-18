"""Attention block (Sec. 3.4, Table tools; Table attention, Sec. 5.4): does the attention agent remember only
what it looked at?

    uv run python scripts/attention_block.py                         # the paper's models, see below

Run it after scripts/record_rollouts.py: the memory probe below is fit on each model's recording. Each model
plays games on its own view (Player; env seeds --seed, --seed + 1, ..., chosen apart from the frozen
evaluation's 10000-10029 so that the probe is tested on games it was not fit on). Every time the ball starts
towards the agent, the game is saved and the flight is replayed from the save in four branches with the same
action seed:
    control        no intervention
    block_ball     while the ball is visible on its way to the fog (from the save until it reaches x >= 42),
                   no attention head may attend to the 3x3 block of cells around the ball (columns limited to
                   1-5, between the paddles, so neither paddle's cells are ever blocked): the softmax of
                   Eq. (1) runs over the other cells only
    block_matched  the control block: at each of those steps, the cells with the most attention outside the
                   ball's block and the paddles' columns are blocked instead, taken in order until they hold at
                   least as much attention as the ball's block: the same attention removed, not from the ball
    erase_ball     over the same steps, the ball painted out of the frame the model sees: nothing about the
                   ball reaches the network at all (the reference for what block_ball can at most remove)
Per branch: the hit rate (returned / decided flights, as in scripts/memory_interventions.py), the attention
mass the block removed (removed_attention, from a side-effect-free forward pass before each blocked step), and
how well a linear probe reads the hidden ball's height from the LSTM state while the ball is hidden in the
agent's half (probe_mae in pixels: the "memory error" of Table attention; probe_r2). The probe (ridge regression
of the ball's height on [h, c], penalty chosen by game-grouped cross-validation) is fit on the hidden steps of
the model's own recording. "paired": each branch minus control over the same flights (probe error, hit rate),
with a bootstrap 95% interval.
Default models: the attention agent's scratch and curriculum models on Fog+Mask (200 flights each).
Output: results/analysis/attention_block_controls.jsonl, one row per model, appended as each finishes; models
already in the file are skipped.
"""

import argparse
import functools
import os
from pathlib import Path
import sys
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pong_rl.analysis import scene  # noqa: E402
from pong_rl.analysis.batch import run_all  # noqa: E402
from pong_rl.analysis.player import Player  # noqa: E402
from pong_rl.analysis.rollouts import WINDOW_END, WINDOW_START, incoming_passes, load  # noqa: E402

GRID, CELL = 7, 12      # the encoder's 7x7 map, read as 12-pixel cells of the 84x84 frame
BLOCK_COLUMNS = (1, 5)  # attention-grid columns strictly between the paddles (opponent: 0, agent: 6)
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
PADDLE_X, RETURN_X, MAX_STEPS = 70.0, 40.0, 150  # paddle line, return line, longest branch (as in enemy_shift.py)
BRANCHES = ("control", "block_ball", "block_matched", "erase_ball")


def block_around(row: int, col: int) -> np.ndarray:
    """bool (49,): the 3x3 block of cells centred on (row, col), clipped to the grid and to BLOCK_COLUMNS."""
    mask = np.zeros((GRID, GRID), bool)
    rows = slice(max(0, row - 1), min(GRID, row + 2))
    cols = slice(max(BLOCK_COLUMNS[0], col - 1), min(BLOCK_COLUMNS[1] + 1, col + 2))
    mask[rows, cols] = True
    return mask.reshape(-1)


def matched_block(weights: np.ndarray, ball_block: np.ndarray) -> np.ndarray:
    """bool (49,): the highest-attention cells outside the ball's block and the paddles' columns, taken in order
    until they hold at least the attention mass of the ball's block (weights: (49,), mean over heads)."""
    allowed = np.zeros((GRID, GRID), bool)
    allowed[:, BLOCK_COLUMNS[0]:BLOCK_COLUMNS[1] + 1] = True
    allowed = allowed.reshape(-1) & ~ball_block
    target = weights[ball_block].sum()
    mask = np.zeros(GRID * GRID, bool)
    for cell in np.argsort(-np.where(allowed, weights, -np.inf)):
        if not allowed[cell] or (mask.any() and weights[mask].sum() >= target):
            break
        mask[cell] = True
    return mask


def ball_cell(x: float, y: float) -> tuple[int, int]:
    return int(np.clip(y // CELL, 0, GRID - 1)), int(np.clip(x // CELL, 0, GRID - 1))


# ----- the memory probe -----

def fit(X, y, alpha):
    """Ridge regression on standardised inputs; returns the prediction function."""
    mean, std = X.mean(0), X.std(0)
    std = np.where(std < 1e-4, np.inf, std)  # features constant on the training games (dead units) are dropped
    Z = (X - mean) / std
    ym = y.mean()
    beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ((np.atleast_2d(Xn) - mean) / std) @ beta + ym


def r2(y, p):
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def train_probe(recording: Path) -> tuple:
    """Ridge probe [h, c] -> ball height on the hidden steps of the recording's incoming passes, its penalty
    chosen by 5-fold cross-validation over games; returns (predict, cross-validated R^2)."""
    arrays, _ = load(recording)
    passes = incoming_passes(arrays)
    rows = np.concatenate([p.rows[p.hidden] for p in passes])
    X = np.concatenate([arrays["h"], arrays["c"]], axis=1)[rows].astype(float)
    y = arrays["ball_y"][rows].astype(float)
    groups = arrays["game"][rows]
    keep = np.isfinite(y)
    X, y, groups = X[keep], y[keep], groups[keep]
    games = np.unique(groups)
    folds = np.array_split(np.random.default_rng(0).permutation(games), 5)
    best, best_score = ALPHAS[0], -np.inf
    for alpha in ALPHAS:
        predictions = np.full(len(y), np.nan)
        for fold in folds:
            test = np.isin(groups, fold)
            predictions[test] = fit(X[~test], y[~test], alpha)(X[test])
        score = r2(y, predictions)
        if score > best_score:
            best, best_score = alpha, score
    return fit(X, y, best), best_score


# ----- the experiment -----

def play_branch(player: Player, branch: str, probe) -> dict:
    """From the save: apply the branch's intervention while the ball is visible before the fog, read the probe
    while it is hidden in the agent's half, and play the point out."""
    previous_x, reached = None, False
    errors, truth, preds, removed = [], [], [], []

    def result(outcome):
        return {"outcome": outcome, "errors": errors, "truth": truth, "preds": preds, "removed": removed}

    for k in range(MAX_STEPS):
        if player.done:
            return result("undecided")
        where = player.scene_now()
        x, y = where["ball_x"], where["ball_y"]
        blocked, transform = None, None
        before_fog = x == x and x < WINDOW_START  # x == x: the ball is on the court (not NaN)
        if before_fog and branch == "erase_ball":
            transform = scene.erase_ball
        if before_fog and branch in ("block_ball", "block_matched"):
            ball_block = block_around(*ball_cell(x, y))
            weights = player.forward(player.obs, player.state)[2]["attention"].mean(0)  # no side effects
            blocked = ball_block if branch == "block_ball" else matched_block(weights, ball_block)
            removed.append(float(weights[blocked].sum()))
        if not reached and x == x and x >= PADDLE_X:
            reached = True
        if reached and x == x and previous_x is not None and x < previous_x and x < RETURN_X:
            return result("returned")
        step = player.step(transform=transform, blocked=blocked)
        inside = x == x and WINDOW_START <= x < WINDOW_END and not where["visible"] and not reached
        if inside:  # the ball is hidden in the agent's half: what does the memory say about its height?
            p = float(probe(np.concatenate([step.internals["h"], step.internals["c"]]))[0])
            preds.append(p)
            truth.append(float(y))
            errors.append(abs(p - y))
        if step.reward != 0:
            return result("returned" if step.reward > 0 else "missed")
        previous_x = x if x == x else previous_x
    return result("undecided")


def recording_for(checkpoint: Path, rollouts: Path) -> Path:
    """The recording of a checkpoint (scripts/record_rollouts.py names it after the run path and file stem)."""
    parts = checkpoint.parts
    i = parts.index("checkpoints")
    name = "__".join(parts[i + 1:-1]) + "__" + checkpoint.stem
    return rollouts / f"{name}.npz"


def run(path: Path, episodes: int, seed: int, max_events: int, rollouts: Path) -> dict:
    torch.set_num_threads(1)
    recording = recording_for(path, rollouts)
    probe, probe_r2 = train_probe(recording)
    player = Player(path)
    events = []
    try:
        for game in range(episodes):
            player.reset(seed + game)
            previous_x, armed, count = None, True, 0
            while not player.done:
                where = player.scene_now()
                x = where["ball_x"]
                if x != x or (previous_x is not None and x < previous_x):
                    armed = True  # ball gone or heading to the opponent: the next flight our way may trigger
                incoming = x == x and previous_x is not None and x > previous_x and x < WINDOW_START
                if armed and incoming and count < max_events:
                    armed, count = False, count + 1
                    saved = player.save()
                    branch_seed = zlib.crc32(f"{seed + game}:{player.t}".encode())
                    outcomes = {}
                    for branch in BRANCHES:
                        player.load(saved, reseed=branch_seed)
                        outcomes[branch] = play_branch(player, branch, probe)
                    player.load(saved)  # back to the original game, unperturbed
                    events.append({"game": game, "t": player.t, "outcomes": outcomes})
                player.step()
                previous_x = x if x == x else previous_x
    finally:
        player.close()
    return summarize(path, player, events, probe_r2, recording, episodes, seed)


def summarize(path, player, events, probe_r2, recording, episodes, seed) -> dict:
    per_branch = {}
    for b in BRANCHES:
        outcomes = [e["outcomes"][b]["outcome"] for e in events]
        decided = [o for o in outcomes if o != "undecided"]
        truth = np.concatenate([e["outcomes"][b]["truth"] for e in events]) if events else np.array([])
        preds = np.concatenate([e["outcomes"][b]["preds"] for e in events]) if events else np.array([])
        per_branch[b] = {"return_rate": sum(o == "returned" for o in decided) / len(decided) if decided else None,
                         "probe_mae": float(np.mean(np.abs(preds - truth))) if len(truth) else None,
                         "probe_r2": r2(truth, preds) if len(truth) > 20 else None, "hidden_steps": int(len(truth))}
        removed = [v for e in events for v in e["outcomes"][b]["removed"]]
        if removed:
            per_branch[b]["removed_attention"] = float(np.mean(removed))
    # paired per-flight differences against control (flights where both have hidden steps / were decided)
    paired = {}
    for b in BRANCHES[1:]:
        d = [np.mean(e["outcomes"][b]["errors"]) - np.mean(e["outcomes"]["control"]["errors"])
             for e in events if e["outcomes"][b]["errors"] and e["outcomes"]["control"]["errors"]]
        r = [(e["outcomes"][b]["outcome"] == "returned") - (e["outcomes"]["control"]["outcome"] == "returned")
             for e in events if "undecided" not in (e["outcomes"][b]["outcome"], e["outcomes"]["control"]["outcome"])]
        paired[b] = {"mae_change": bootstrap(np.asarray(d, float)), "return_change": bootstrap(np.asarray(r, float))}
    return {"checkpoint": str(path), "arch": player.arch, "train_view": player.train_view, "view": player.view,
            "kind": player.checkpoint.get("kind", "scratch"), "run": player.checkpoint.get("run"),
            "episodes": episodes, "seed": seed, "events": len(events), "recording": str(recording),
            "probe_cv_r2": probe_r2, "branches": per_branch, "paired": paired}


def bootstrap(d: np.ndarray, n: int = 2000) -> list | None:
    """[mean, 2.5th, 97.5th percentile of the bootstrapped mean], or None with fewer than 5 values."""
    if len(d) < 5:
        return None
    rng = np.random.default_rng(0)
    boots = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def default_checkpoints(root: Path) -> list[Path]:
    """The attention agent's scratch and curriculum models on Fog+Mask."""
    found = list(root.glob("scratch/attn_lstm_wide/fog_mask/seed_*/final.pt"))
    found += root.glob("finetune/attn_lstm_wide/clean_10.0M_to_fog_mask/seed_*/final.pt")
    return sorted(p for p in found if ".aborted_" not in str(p))


def describe(row: dict) -> str:
    b = row["branches"]

    def f(v, d=2):
        return "-" if v is None else f"{v:.{d}f}"
    return (f"{row['events']} events, probe cv R2 {f(row['probe_cv_r2'])}; return " +
            " ".join(f"{k}:{f(v['return_rate'])}" for k, v in b.items()) + "; probe MAE " +
            " ".join(f"{k}:{f(v['probe_mae'], 1)}" for k, v in b.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--checkpoints", nargs="+", type=Path, default=None)
    parser.add_argument("--rollouts", type=Path, default=Path("results/analysis/rollouts"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20_000)
    parser.add_argument("--max-events", type=int, default=20, help="per game")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results/analysis/attention_block_controls.jsonl"))
    args = parser.parse_args()
    # Paths relative to the repository root, so that rows match on resume and recording_for() finds the run.
    paths = [p.resolve().relative_to(Path.cwd()) if p.is_absolute() else p
             for p in (args.checkpoints or default_checkpoints(args.root))]
    failures = run_all(functools.partial(run, episodes=args.episodes, seed=args.seed, max_events=args.max_events,
                                         rollouts=args.rollouts), paths, args.output, "checkpoint", args.workers,
                       describe)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
