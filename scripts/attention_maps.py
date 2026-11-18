"""Where the attention agent looks while a ball comes towards it (Figure 5, Table 8, Sec. 5.4).

    uv run python scripts/attention_maps.py summary      # panel (b) and the "ball head" columns of the table
    uv run python scripts/attention_maps.py strip        # panel (a): one flight of one model

summary  For every recording of the attention agent on its own view (scripts/record_rollouts.py: the 30
         frozen-evaluation games), each flight towards the agent is aligned on the step the ball enters the
         agent's half (x >= 42, where the fog starts), from STEPS_BEFORE steps before to STEPS_AFTER after.
         At each step it measures the attention weight on two targets, located on the unoccluded frame:
           ball          the 3x3 attention cells around the ball, clipped to the grid only (the block of
                         scripts/attention_block.py is also limited to columns 1-5, so it can include fewer
                         cells near a paddle), also while the ball is hidden by the fog
           enemy_paddle  the opponent's paddle: its column (0), the paddle's row and its neighbours
         and, as a reference, the share of the 49 cells each target covers (what uniform attention would give).
         Only flights the agent returns are kept, so every step is a moment of a successful play.
         Output (results/analysis/attention_maps_attn_lstm_wide.json): per recording, the curves averaged over
         the 8 heads ("mean", with flight counts "count") and per head ("heads"), the latter separately on the
         even- and the odd-numbered flights ("even", "odd"), so that the ball-tracking head can be chosen on
         one half of the flights and shown on the other (choosing the best of eight heads on the same flights
         would flatter it).
strip    Plays one frozen-evaluation game (env seed --seed, exactly as pong_rl.evaluate) with --checkpoint
         (default: the curriculum Fog+Mask model, seed 2) and saves the first returned flight after --after
         steps: per step the frame the model saw, the unoccluded frame, every head's attention (heads, 49) and
         the ball's position (results/analysis/attention_strip.npz).
Cells: the 84x84 frame is read as a 7x7 grid of 12-pixel cells (row = y // 12, column = x // 12), the convention
of scripts/attention_block.py; each cell of the encoder's 7x7 map actually sees an overlapping 36x36 patch.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from pong_rl.analysis.rollouts import WINDOW_END, WINDOW_START, load

GRID, CELL = 7, 12
STEPS_BEFORE, STEPS_AFTER = 12, 14
RETURN_WITHIN = 30  # steps after fog entry in which the ball must be seen moving back left to count as returned
STRIP_CHECKPOINT = Path("checkpoints/finetune/attn_lstm_wide/clean_10.0M_to_fog_mask/seed_2/final.pt")
TARGETS = ("ball", "enemy_paddle")
ARCH = "attn_lstm_wide"


def cell_row(y: float) -> int:
    return int(np.clip(y // CELL, 0, GRID - 1))


def target_mask(target: str, ball_x: float, ball_y: float, enemy_y: float) -> np.ndarray | None:
    """bool (49,) cells of the target, or None if its position is unknown (NaN) at this step."""
    mask = np.zeros((GRID, GRID), bool)
    if target == "ball":
        if np.isnan(ball_x) or np.isnan(ball_y):
            return None
        row, col = cell_row(ball_y), int(np.clip(ball_x // CELL, 0, GRID - 1))
        mask[max(0, row - 1):row + 2, max(0, col - 1):col + 2] = True
    else:
        if np.isnan(enemy_y):
            return None
        row = cell_row(enemy_y)
        mask[max(0, row - 1):row + 2, 0] = True
    return mask.reshape(-1)


def returned_flights(arrays: dict) -> list[int]:
    """Row index of each fog entry (ball first at x >= WINDOW_START, moving right) whose ball is then seen
    moving left again within RETURN_WITHIN steps, in the same game (the agent hit it back)."""
    x, game = arrays["ball_x"], arrays["game"]
    entries = []
    for i in range(1, len(x)):
        if np.isnan(x[i]) or np.isnan(x[i - 1]) or game[i] != game[i - 1]:
            continue
        if x[i - 1] < WINDOW_START <= x[i] < WINDOW_END and x[i] > x[i - 1]:
            end = min(len(x), i + RETURN_WITHIN)
            for j in range(i + 1, end - 1):
                if game[j + 1] != game[i]:
                    break
                if not np.isnan(x[j]) and not np.isnan(x[j + 1]) and x[j + 1] < x[j] and x[j] >= WINDOW_START:
                    entries.append(i)
                    break
    return entries


def summarize_recording(path: Path) -> dict:
    arrays, meta = load(path)
    per_head = arrays["attention"].astype(np.float32)  # (steps, heads, 49)
    attention = per_head.mean(axis=1)  # (steps, 49), mean over heads
    heads = per_head.shape[1]
    steps = range(-STEPS_BEFORE, STEPS_AFTER + 1)
    sums = {t: np.zeros(len(steps)) for t in TARGETS}
    counts = {t: np.zeros(len(steps), int) for t in TARGETS}
    head_sums = {half: {t: np.zeros((heads, len(steps))) for t in TARGETS} for half in ("even", "odd")}
    head_counts = {half: {t: np.zeros(len(steps), int) for t in TARGETS} for half in ("even", "odd")}
    covered = {t: [] for t in TARGETS}
    entries = returned_flights(arrays)
    for n, entry in enumerate(entries):
        half = "even" if n % 2 == 0 else "odd"
        for k, offset in enumerate(steps):
            i = entry + offset
            if not (0 <= i < len(attention)) or arrays["game"][i] != arrays["game"][entry]:
                continue
            for target in TARGETS:
                mask = target_mask(target, arrays["ball_x"][i], arrays["ball_y"][i], arrays["enemy_y"][i])
                if mask is None:
                    continue
                sums[target][k] += attention[i][mask].sum()
                counts[target][k] += 1
                head_sums[half][target][:, k] += per_head[i][:, mask].sum(axis=1)
                head_counts[half][target][k] += 1
                covered[target].append(mask.sum() / mask.size)
    return {"recording": Path(path).name, "run": meta["run"], "kind": meta["kind"], "view": meta["view"],
            "train_view": meta["train_view"], "flights": len(entries), "steps": list(steps),
            "mean": {t: (sums[t] / np.maximum(counts[t], 1)).round(4).tolist() for t in TARGETS},
            "count": {t: counts[t].tolist() for t in TARGETS},
            "heads": {half: {t: (head_sums[half][t] / np.maximum(head_counts[half][t], 1)).round(4).tolist()
                             for t in TARGETS} for half in ("even", "odd")},
            "uniform": {t: round(float(np.mean(covered[t])), 4) if covered[t] else None for t in TARGETS}}


def summary(rollouts: Path, out: Path):
    rows = []
    for path in sorted(rollouts.glob(f"*__{ARCH}__*__final.npz")):
        if path.name.endswith(".random.npz"):
            continue
        _, meta = load(path)
        if meta["view"] != meta["train_view"]:
            continue
        row = summarize_recording(path)
        rows.append(row)
        ball = row["mean"]["ball"]
        print(f"{row['run']}: {row['flights']} flights; on the ball 8 steps before / at / 8 after fog entry "
              f"{ball[STEPS_BEFORE - 8]:.2f} / {ball[STEPS_BEFORE]:.2f} / {ball[STEPS_BEFORE + 8]:.2f} "
              f"(uniform {row['uniform']['ball']:.2f})", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"wrote {len(rows)} recordings to {out}")


def strip(checkpoint: Path, out: Path, seed: int, after: int):
    from pong_rl.analysis.player import (
        Player,  # imports torch and the environment; summary needs neither
    )
    player = Player(checkpoint)
    player.reset(seed)
    frames, clean, attention, ball, entry = [], [], [], [], None
    while not player.done:
        seen, unoccluded = player.obs[-1].copy(), player.clean_frame()
        step = player.step()
        frames.append(seen)
        clean.append(unoccluded)
        attention.append(step.internals["attention"])
        ball.append((step.scene.get("ball_x", np.nan), step.scene.get("ball_y", np.nan)))
        t = len(frames) - 1
        x = np.array(ball, dtype=float)[:, 0]
        if entry is None and t >= after and t >= 1 and x[t - 1] < WINDOW_START <= x[t] and x[t] > x[t - 1]:
            entry = t
        if entry is not None:
            xs = x[entry:t + 1]
            returned = any(b < a for a, b in itertools.pairwise(xs) if not np.isnan(a) and not np.isnan(b))
            if returned and t >= entry + STEPS_AFTER:
                break
            if (returned and t < entry + STEPS_AFTER) or t >= entry + RETURN_WITHIN:
                entry = None  # too short a flight to show, or missed: look for the next one
    player.close()
    if entry is None:
        raise SystemExit("no returned flight found; try another --seed or --after")
    rows = slice(entry - STEPS_BEFORE, entry + STEPS_AFTER + 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, seen=np.array(frames[rows]), clean=np.array(clean[rows]),
                        attention=np.array(attention[rows], dtype=np.float32), ball=np.array(ball[rows]),
                        steps=np.arange(-STEPS_BEFORE, STEPS_AFTER + 1), checkpoint=str(checkpoint),
                        seed=seed, entry=entry)
    print(f"saved steps {entry - STEPS_BEFORE}..{entry + STEPS_AFTER} of game seed {seed} to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("summary", help="attention curves of every recording of the attention agent")
    s.add_argument("--rollouts", type=Path, default=Path("results/analysis/rollouts"))
    s.add_argument("--out", type=Path, default=Path(f"results/analysis/attention_maps_{ARCH}.json"))
    t = sub.add_parser("strip", help="one flight of one model, frame by frame")
    t.add_argument("--checkpoint", type=Path, default=STRIP_CHECKPOINT,
                   help="a checkpoint path relative to the repository root (the figure reads the run from it)")
    t.add_argument("--out", type=Path, default=Path("results/analysis/attention_strip.npz"))
    t.add_argument("--seed", type=int, default=10000)
    t.add_argument("--after", type=int, default=200, help="skip the game's first steps (serve, warm-up)")
    args = parser.parse_args()
    if args.command == "summary":
        summary(args.rollouts, args.out)
    else:
        strip(args.checkpoint, args.out, args.seed, args.after)


if __name__ == "__main__":
    main()
