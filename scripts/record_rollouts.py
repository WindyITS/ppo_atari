"""Record the evaluation games of every model, with what the agent held inside and where the objects really were
(Sec. 4, evaluation data). The recordings are the input of the probes (probe_memory.py, random_control.py),
of the attention curves (attention_maps.py), of the memory probe of attention_block.py and of the rally
regularity (rally_regularity.py).

    uv run python scripts/record_rollouts.py                         # every final model of the paper
    uv run python scripts/record_rollouts.py --runs scratch/lstm/fog_mask/seed_1

Each model (final.pt of every scratch and curriculum run of the three agents) plays the 30 games of the frozen
evaluation on its own view (env and action seeds --seed, --seed + 1, ...), through
pong_rl.analysis.player.Player, which plays exactly the evaluation's games. One compressed .npz per model in
--out-dir (default results/analysis/rollouts/, kept out of git; name: the run folder with / -> __, then the
file stem, e.g. scratch__lstm__fog_mask__seed_1__final.npz) holds one row per agent step:
    game, t, action, reward, value, probs (6 actions), done
    ball_x, ball_y, enemy_y, agent_y   positions on the unoccluded frame (NaN when absent; enemy = opponent)
    visible                            the ball is on the frame the agent sees
    features   CNN: its last hidden layer (512); LSTM: the encoder's 512 features fed to the LSTM
    h, c       the LSTM state (LSTM and attention agent)
    attention  the attention weights (attention agent: 8 heads x 49 cells)
The internal states are stored as float16. A .json next to it holds the checkpoint's identity and the
per-game returns. Models whose .npz already exists are skipped.
"""

import argparse
import concurrent.futures
import hashlib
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

from pong_rl.analysis.player import Player  # noqa: E402

AGENTS = ("cnn", "lstm", "attn_lstm_wide")
POSITIONS = ("ball_x", "ball_y", "enemy_y", "agent_y")


def record(path: str, episodes: int, seed: int) -> dict:
    """The model's games on its own view: {"arrays": one row per agent step, "meta": identity and returns}."""
    player = Player(path)
    rows = {key: [] for key in ("game", "t", "action", "reward", "value", "done", "visible", *POSITIONS)}
    probs, internals = [], {}
    returns = []
    try:
        for game in range(episodes):
            player.reset(seed + game)
            while not player.done:
                step = player.step()
                rows["game"].append(game)
                rows["t"].append(step.t)
                rows["action"].append(step.action)
                rows["reward"].append(step.reward)
                rows["value"].append(step.value)
                rows["done"].append(step.done)
                rows["visible"].append(step.scene["visible"])
                for key in POSITIONS:
                    rows[key].append(step.scene[key])
                probs.append(step.probs)
                for key, value in step.internals.items():
                    internals.setdefault(key, []).append(value)
            returns.append(player.episode_return)
    finally:
        player.close()
    arrays = {
        "game": np.array(rows["game"], np.int16), "t": np.array(rows["t"], np.int32),
        "action": np.array(rows["action"], np.int8), "reward": np.array(rows["reward"], np.int8),
        "value": np.array(rows["value"], np.float32), "done": np.array(rows["done"], bool),
        "visible": np.array(rows["visible"], bool), "probs": np.array(probs, np.float16),
        **{key: np.array(rows[key], np.float32) for key in POSITIONS},
        **{key: np.array(values, np.float16) for key, values in internals.items()},
    }
    meta = {"checkpoint": str(Path(path)), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "arch": player.arch, "train_view": player.train_view, "view": player.view,
            "kind": player.checkpoint.get("kind", "scratch"), "run": player.checkpoint.get("run"),
            "global_step": player.checkpoint.get("global_step"), "episodes": episodes, "seed": seed,
            "policy": "stochastic", "returns": returns, "mean_return": float(np.mean(returns)),
            "steps": len(rows["t"])}
    return {"arrays": arrays, "meta": meta}


def output_name(root: Path, path: Path) -> str:
    """checkpoints/scratch/lstm/fog/seed_1/final.pt -> scratch__lstm__fog__seed_1__final."""
    return "__".join(path.parent.relative_to(root).parts) + "__" + path.stem


def default_checkpoints(root: Path) -> list[Path]:
    """final.pt of every finished scratch and curriculum run of the three agents (control runs excluded)."""
    found = []
    for arch in AGENTS:
        found += root.glob(f"scratch/{arch}/*/seed_*/final.pt")
        found += root.glob(f"finetune/{arch}/clean_10.0M_to_*/seed_*/final.pt")
    return sorted(p for p in found if "__" not in p.parent.parent.name and ".aborted_" not in str(p))


def work(job):
    path, out, episodes, seed = job
    torch.set_num_threads(1)
    started = time.time()
    result = record(path, episodes, seed)
    temporary = Path(str(out) + ".tmp.npz")  # written whole, then renamed: an interrupted job leaves no .npz
    np.savez_compressed(temporary, **result["arrays"])
    os.replace(temporary, Path(str(out) + ".npz"))
    result["meta"]["seconds"] = round(time.time() - started, 1)
    Path(str(out) + ".json").write_text(json.dumps(result["meta"], indent=1) + "\n")
    return result["meta"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--runs", nargs="+", default=None,
                        help="run folders under --root to record (their final.pt); default every model")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("results/analysis/rollouts"))
    args = parser.parse_args()
    if args.runs:
        paths = [args.root / run / "final.pt" for run in args.runs]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            parser.error("missing checkpoints: " + ", ".join(missing))
    else:
        paths = default_checkpoints(args.root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for path in paths:
        out = args.out_dir / output_name(args.root, path)
        if not Path(str(out) + ".npz").is_file():
            jobs.append((str(path), out, args.episodes, args.seed))
    print(f"{len(paths)} checkpoints, {len(jobs)} to record, {args.workers} workers", flush=True)
    failures = 0
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(work, job): job for job in jobs}
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            job = futures[future]
            try:
                meta = future.result()
                print(f"[{done}/{len(jobs)}] {job[0]}: mean return {meta['mean_return']:+.1f}, {meta['steps']} steps, "
                      f"{meta['seconds']:.0f} s", flush=True)
            except Exception as exc:  # report and carry on with the others; a rerun retries it
                failures += 1
                print(f"[{done}/{len(jobs)}] {job[0]}: FAILED {exc!r}", file=sys.stderr, flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
