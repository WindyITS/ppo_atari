"""Linear probes: can the hidden ball's height be read from a model's internal state? (Sec. 3.4, "Reading the
state"; Figure memory a, Table memory, Sec. 5.3).

    uv run python scripts/probe_memory.py                       # every recording in results/analysis/rollouts
    uv run python scripts/probe_memory.py --match fog_mask

Run it after scripts/record_rollouts.py and scripts/random_control.py. For every incoming pass of the ball
through the agent's half (pong_rl.analysis.rollouts.incoming_passes; under fog this is where the ball is
hidden), the ball's current height is decoded at each step of the pass from these inputs:
    memory   LSTM and attention agent: the LSTM state [h, c]; CNN: its last hidden layer (512 features,
             computed from its 4 stacked frames)
    frame    LSTM only: the encoder's 512 features of the current frame, before the LSTM (no memory)
    random   when the recording has an untrained twin (<name>.random.npz, scripts/random_control.py): the same
             state of the twin, fed the same frames. Only the gap between memory and random is evidence of
             something learned.
The probes are ridge regressions, scored by 5-fold cross-validation over the 30 games (the ridge penalty is
picked by an inner 4-fold split of the training games). Reported per input: R^2 and mean absolute error in
pixels, over all steps of the passes and by steps since the ball entered the agent's half (r2_0_3: the CNN's
stack may still show the ball under fog; r2_4_7; r2_8_99: 8 or more steps into the fog, the paper's measure).
Output: results/analysis/probes.jsonl, one row per recording (field probes.now.<input>), appended as each
finishes; recordings already in the output are skipped (pong_rl.analysis.batch).
"""

import argparse
from pathlib import Path
import sys

import numpy as np

from pong_rl.analysis.batch import run_all
from pong_rl.analysis.rollouts import incoming_passes, load

ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
BUCKETS = ((0, 3), (4, 7), (8, 99))  # steps since the ball entered the agent's half
FOLDS = 5


def fit(X, y, alpha):
    """Ridge regression on standardised inputs; returns the prediction function."""
    mean, std = X.mean(0), X.std(0)
    std = np.where(std < 1e-4, np.inf, std)  # features constant on the training games (dead units) are dropped
    Z = (X - mean) / std
    ym = y.mean()
    beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ((Xn - mean) / std) @ beta + ym


def r2(y, p):
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def cross_validated(X, y, groups, rng):
    """Out-of-fold predictions, folds over groups (games); alpha chosen on an inner split of the training games."""
    games = np.unique(groups)
    rng.shuffle(games)
    outer = np.array_split(games, FOLDS)
    prediction = np.full(len(y), np.nan)
    for test_games in outer:
        test = np.isin(groups, test_games)
        train_games = np.setdiff1d(games, test_games)
        inner = np.array_split(train_games, 4)
        scores = []
        for alpha in ALPHAS:
            s = []
            for val_games in inner:
                val = np.isin(groups, val_games)
                tr = ~test & ~val
                if tr.sum() < 10 or val.sum() < 5:
                    continue
                s.append(r2(y[val], fit(X[tr], y[tr], alpha)(X[val])))
            scores.append(np.mean(s) if s else -np.inf)
        alpha = ALPHAS[int(np.argmax(scores))]
        prediction[test] = fit(X[~test], y[~test], alpha)(X[test])
    return prediction


def summarize(y, p, tau):
    out = {"r2": r2(y, p), "mae": float(np.abs(y - p).mean()), "n": int(len(y))}
    for lo, hi in BUCKETS:
        m = (tau >= lo) & (tau <= hi)
        if m.sum() > 20:
            out[f"r2_{lo}_{hi}"] = r2(y[m], p[m])
            out[f"mae_{lo}_{hi}"] = float(np.abs(y[m] - p[m]).mean())
    return out


def probe(path: Path, seed: int = 0) -> dict:
    arrays, meta = load(path)
    passes = incoming_passes(arrays)
    rows = np.concatenate([p.rows for p in passes])
    tau = np.concatenate([np.arange(len(p.rows)) for p in passes])  # steps since the ball entered the half
    groups = arrays["game"][rows]
    y = arrays["ball_y"][rows].astype(float)
    hidden = np.concatenate([p.hidden for p in passes])
    # The inputs are probed in this order with one random generator, so each gets its own fold split: the
    # order is part of the protocol. The trained state always comes first, so its split does not depend on
    # which other inputs a recording has.
    inputs = {}
    if "h" in arrays:
        inputs["memory"] = np.concatenate([arrays["h"], arrays["c"]], axis=1)[rows].astype(float)
        if "features" in arrays:
            inputs["frame"] = arrays["features"][rows].astype(float)
    else:
        inputs["memory"] = arrays["features"][rows].astype(float)
    twin = path.with_name(path.stem + ".random.npz")
    if twin.exists():
        with np.load(twin) as data:
            inputs["random"] = data["memory"][rows].astype(float)
    # Steps used: the ball and the agent's paddle located, and the ball seen just before the pass (its entry
    # speed known).
    entry_vy = np.concatenate([np.full(len(p.rows), p.entry_vy) for p in passes])
    keep = np.isfinite(y) & np.isfinite(arrays["agent_y"][rows]) & np.isfinite(entry_vy)
    rng = np.random.default_rng(seed)
    result = {"recording": str(path), **{k: meta[k] for k in ("arch", "train_view", "view", "kind", "run",
                                                              "checkpoint", "mean_return")},
              "passes": len(passes), "steps": int(keep.sum()), "hidden_fraction": float(hidden[keep].mean()),
              "probes": {"now": {}}}
    for name, X in inputs.items():
        prediction = cross_validated(X[keep], y[keep], groups[keep], rng)
        result["probes"]["now"][name] = summarize(y[keep], prediction, tau[keep])
    return result


def describe(row: dict) -> str:
    m = row["probes"]["now"]
    return "R2 8+ steps in: " + ", ".join(f"{k} {v.get('r2_8_99', float('nan')):.2f}" for k, v in m.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollouts", type=Path, default=Path("results/analysis/rollouts"))
    parser.add_argument("--match", default="", help="only recordings whose name contains this")
    parser.add_argument("--output", type=Path, default=Path("results/analysis/probes.jsonl"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    paths = sorted(p for p in args.rollouts.glob("*.npz")
                   if args.match in p.name and not p.name.endswith((".tmp.npz", ".random.npz")))
    if not paths:
        sys.exit(f"no recordings found in {args.rollouts}")
    failures = run_all(probe, paths, args.output, "recording", args.workers, describe)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
