"""Whole games with an edited frame (Table interventions, Sec. 5.2 and 5.5): what does an agent win when the
opponent's paddle is mirrored or erased, or the ball erased, in every frame it sees?

    uv run python scripts/view_interventions.py                      # the paper's models and edits, see below

Each model plays the 30 games of the frozen evaluation on its own view (Player: same env and action seeds),
once per edit of what the model sees (the game itself is untouched):
    none          the plain view
    mirror_enemy  the opponent's (enemy) paddle drawn at the vertically opposite height: a wrong but realistic cue
    erase_enemy   the opponent's paddle removed (as the Mask view does)
    erase_ball    the ball removed from every frame for the whole game, the agent's own returns included: what a
                  policy wins with no sight of the ball at all
The three paddle edits (none, mirror_enemy, erase_enemy) are played by every final model of the three agents;
erase_ball by the models of ERASE_BALL_RUNS.
Output: results/analysis/view_interventions.jsonl, one row per model and edit (field "transform"; mean_return,
win_rate, returns of the 30 games); rows already in the file are skipped.
"""

import argparse
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pong_rl.analysis import scene  # noqa: E402
from pong_rl.analysis.player import Player  # noqa: E402

AGENTS = ("cnn", "lstm", "attn_lstm_wide")
TRANSFORMS = {
    "none": None,
    "mirror_enemy": scene.mirror_enemy,
    "erase_enemy": lambda obs: scene.erase(obs, slice(scene.COURT_Y_MIN, scene.COURT_Y_MAX), scene.ENEMY_REGION),
    "erase_ball": scene.erase_ball,
}
PADDLE_TRANSFORMS = ("none", "mirror_enemy", "erase_enemy")
# Run folders (globs under --root) whose models also play with the ball erased: every agent on Fog+Mask (scratch,
# and the attention agent's curriculum), and the CNN on Clean and Fog for comparison.
ERASE_BALL_RUNS = ("scratch/*/fog_mask/seed_*", "finetune/attn_lstm_wide/clean_10.0M_to_fog_mask/seed_*",
                   "scratch/cnn/clean/seed_*", "scratch/cnn/fog/seed_*")


def run(path: str, transform: str, episodes: int, seed: int) -> dict:
    torch.set_num_threads(1)
    player = Player(path)
    returns, lengths = [], []
    try:
        for game in range(episodes):
            player.reset(seed + game)
            while not player.done:
                player.step(transform=TRANSFORMS[transform])
            returns.append(player.episode_return)
            lengths.append(player.t)
    finally:
        player.close()
    wins = sum(r > 0 for r in returns)
    return {"checkpoint": path, "arch": player.arch, "train_view": player.train_view, "view": player.view,
            "kind": player.checkpoint.get("kind", "scratch"), "run": player.checkpoint.get("run"),
            "transform": transform, "episodes": episodes, "seed": seed, "mean_return": float(np.mean(returns)),
            "win_rate": wins / episodes, "returns": returns, "mean_length": float(np.mean(lengths))}


def finals(root: Path, pattern: str) -> list[Path]:
    """final.pt of the finished runs matching a run-folder glob, agents of the paper only."""
    return sorted(p for p in root.glob(f"{pattern}/final.pt")
                  if p.relative_to(root).parts[1] in AGENTS and ".aborted_" not in str(p))


def default_jobs(root: Path) -> list[tuple[str, str]]:
    """(checkpoint, transform) pairs of the paper (see the module docstring)."""
    models = finals(root, "scratch/*/*/seed_*") + finals(root, "finetune/*/clean_10.0M_to_*/seed_*")
    models = [p for p in models if "__" not in p.parent.parent.name]  # no control runs
    jobs = [(str(p), t) for p in models for t in PADDLE_TRANSFORMS]
    erase = sorted({p for pattern in ERASE_BALL_RUNS for p in finals(root, pattern)})
    return jobs + [(str(p), "erase_ball") for p in erase]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--checkpoints", nargs="+", type=Path, default=None,
                        help="play these instead of the default models, with --transforms")
    parser.add_argument("--transforms", nargs="+", choices=list(TRANSFORMS), default=list(TRANSFORMS))
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results/analysis/view_interventions.jsonl"))
    args = parser.parse_args()
    if args.checkpoints:
        candidates = [(str(p), t) for p in args.checkpoints for t in args.transforms]
    else:
        candidates = [(p, t) for p, t in default_jobs(args.root) if t in args.transforms]
    done = set()
    if args.output.is_file():
        for line in args.output.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # a torn last line from an interrupted run: that job runs again
                continue
            done.add((row["checkpoint"], row["transform"], row["episodes"], row["seed"]))
    jobs = [(p, t) for p, t in candidates if (p, t, args.episodes, args.seed) not in done]
    print(f"{len(candidates)} jobs, {len(jobs)} to run, {args.workers} workers", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_file() and args.output.stat().st_size and not args.output.read_bytes().endswith(b"\n"):
        with args.output.open("a") as stream:  # close a torn last line so the next row starts on its own
            stream.write("\n")
    failures = 0
    started = time.time()
    context = multiprocessing.get_context("spawn")
    with args.output.open("a", encoding="utf-8") as stream, \
            concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        futures = {pool.submit(run, p, t, args.episodes, args.seed): (p, t) for p, t in jobs}
        for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
            p, t = futures[future]
            try:
                row = future.result()
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(f"[{count}/{len(jobs)}] {p} {t}: {row['mean_return']:+.1f}, wins {row['win_rate']:.0%} "
                      f"({time.time() - started:.0f} s)", flush=True)
            except Exception as exc:  # report and carry on; a rerun retries it
                failures += 1
                print(f"[{count}/{len(jobs)}] {p} {t}: FAILED {exc!r}", file=sys.stderr, flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
