"""Frozen evaluation of the paper's models: each checkpoint plays 30 games, spread over CPU worker processes.

    uv run python scripts/evaluate_sweep.py                    # Table returns: every final model on every view
    uv run python scripts/evaluate_sweep.py --set milestones   # Table controls: scratch and 5M curriculum
    uv run python scripts/evaluate_sweep.py --set controls     # Table controls: the 15M curriculum
    uv run python scripts/evaluate_sweep.py --dry-run          # list the jobs without playing

Each (checkpoint, view) job plays --episodes games with env and action seeds --seed, --seed + 1, ... and the
stochastic policy (pong_rl.evaluate.evaluate_checkpoint), on CPU. The same seeds are used for every model.
Three sets of checkpoints (under --root, default checkpoints/):
    final       final.pt of every scratch run (scratch/<arch>/<view>/seed_<n>/) and every curriculum run
                (finetune/<arch>/clean_10.0M_to_<view>/seed_<n>/) of the three agents, on each of the four
                views -> results/evaluations/sweep_stochastic.jsonl. The paper uses the own-view rows (Table
                returns; the return of each model quoted throughout).
    milestones  CNN and LSTM on Fog+Mask, own view, after k = 0..5 M steps on Fog+Mask: scratch step_0k.0M.pt
                and curriculum step_1k.0M.pt (a curriculum run's step_10.0M.pt holds the clean model it starts
                from) -> appended to results/evaluations/sweep_stochastic.jsonl (Table controls).
    controls    CNN and LSTM on Fog+Mask, own view: the curriculum with the full 15M-step budget (run folders
                finetune/<arch>/clean_10.0M_to_fog_mask__ft15M/, trained by run_all.sh) at its milestones, and
                the scratch runs at 7.5M and 10M steps -> results/evaluations/controls_stochastic.jsonl (Table
                controls).
Only runs that finished (final.pt present) are used. Before any game is played, every checkpoint is checked
against its folder (architecture, training view, scratch or curriculum, and for a curriculum run the hash of
the clean model it started from); any mismatch stops the run.

Each result is appended as one JSON line to the output as soon as it finishes. Rerunning with the same output
skips the jobs already in it (same checkpoint bytes, view and protocol), so an interrupted run resumes. If a
checkpoint changes, its old rows stay in the file: readers keep the row whose sha256 matches.
"""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import multiprocessing
import os
import signal
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROLES = ("scratch", "finetune")  # scratch run, curriculum run
AGENTS = ("cnn", "lstm", "attn_lstm_wide")
VIEW_NAMES = ("clean", "mask", "fog", "fog_mask")
PARENT_CHECKPOINT = "step_10.0M.pt"  # the clean scratch milestone every curriculum run starts from
OUTPUT_DIR = Path("results/evaluations")
# Bump when evaluate.py changes in a way that changes results, so old rows are not reused on resume.
PROTOCOL_VERSION = 1


def step_file(millions: float) -> str:
    """5 -> step_05.0M.pt, as train.py names its milestone checkpoints."""
    return f"step_{millions:04.1f}M.pt"


# The checkpoint sets (see the module docstring). finetune_tag selects the curriculum folders tagged by
# train.py --run-tag (<parent>_to_<view>__<tag>); untagged folders are used when it is None.
SETS = {
    "final": {"archs": AGENTS, "train_views": VIEW_NAMES, "views": VIEW_NAMES,
              "scratch_files": ["final.pt"], "finetune_files": ["final.pt"], "finetune_tag": None,
              "output": OUTPUT_DIR / "sweep_stochastic.jsonl"},
    "milestones": {"archs": ("cnn", "lstm"), "train_views": ("fog_mask",), "views": ("own",),
                   "scratch_files": [step_file(k) for k in range(6)],
                   "finetune_files": [step_file(10 + k) for k in range(6)], "finetune_tag": None,
                   "output": OUTPUT_DIR / "sweep_stochastic.jsonl"},
    "controls": {"archs": ("cnn", "lstm"), "train_views": ("fog_mask",), "views": ("own",),
                 "scratch_files": [step_file(7.5), step_file(10)],
                 "finetune_files": [step_file(m) for m in (11, 12, 13, 14, 15, 17.5, 20, 22.5)] + ["final.pt"],
                 "finetune_tag": "ft15M", "output": OUTPUT_DIR / "controls_stochastic.jsonl"},
}

# Worker processes inherit these; set before torch/OpenCV are imported anywhere in this process tree.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch  # noqa: E402

from pong_rl.evaluate import VIEWS, evaluate_checkpoint, software_versions, view_name  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover(root: Path, archs, roles, scratch_files=("final.pt",), finetune_files=("final.pt",),
             train_views=None, finetune_tag=None) -> list[tuple[str, Path]]:
    """(role, checkpoint path) for every finished run, sorted for a stable job order.

    Curriculum folders tagged by train.py --run-tag (<parent>_to_<view>__<tag>) are skipped unless
    finetune_tag names their tag, in which case only those are taken."""
    found = []
    label = PARENT_CHECKPOINT.removeprefix("step_").removesuffix(".pt")  # 10.0M, as in the folder names
    for arch in archs:
        for name in scratch_files if "scratch" in roles else ():
            found += [("scratch", p) for p in root.glob(f"scratch/{arch}/*/seed_*/{name}")]
        for name in finetune_files if "finetune" in roles else ():
            found += [("finetune", p) for p in root.glob(f"finetune/{arch}/clean_{label}_to_*/seed_*/{name}")]
    return sorted({(role, p) for role, p in found
                   if (p.parent / "final.pt").is_file()  # only runs that finished
                   and not any(".aborted_" in part for part in p.parts)  # set aside by hand: never evaluated
                   and (role != "finetune" or tag_of(p) == finetune_tag)
                   and (train_views is None or train_view_from_path(role, p) in train_views)})


def tag_of(path: Path) -> str | None:
    """finetune/<arch>/<parent>_to_<view>__<tag>/seed_<n>/<file> -> <tag> (None when untagged)."""
    folder = path.parent.parent.name
    return folder.split("__", 1)[1] if "__" in folder else None


def train_view_from_path(role: str, path: Path) -> str:
    folder = path.parent.parent.name.split("__", 1)[0]  # scratch: <view>; finetune: <parent>_to_<view>[__<tag>]
    return folder.split("_to_")[-1] if role == "finetune" else folder


def expected_parent(root: Path, path: Path) -> Path:
    """finetune/<arch>/<...>/seed_<n>/<file> -> scratch/<arch>/clean/seed_<n>/step_10.0M.pt."""
    arch, seed_folder = path.relative_to(root).parts[1], path.parent.name
    return root / "scratch" / arch / "clean" / seed_folder / PARENT_CHECKPOINT


def check_checkpoint(root: Path, role: str, path: Path, hashes: dict) -> list[str]:
    """Problems with a checkpoint's metadata compared with the folder it sits in (empty when consistent)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    args = checkpoint.get("args", {})
    arch = path.relative_to(root).parts[1]
    problems = []
    saved_arch = checkpoint.get("arch", args.get("arch", "cnn"))
    if saved_arch != arch:
        problems.append(f"architecture {saved_arch}, folder says {arch}")
    saved_view = view_name(bool(args.get("use_fog")), bool(args.get("mask_enemy")))
    if saved_view != train_view_from_path(role, path):
        problems.append(f"training view {saved_view}, folder says {train_view_from_path(role, path)}")
    kind = checkpoint.get("kind", "scratch")
    if kind != ("finetune" if role == "finetune" else "scratch"):
        problems.append(f"kind {kind} in a {role} folder")
    if role == "finetune":
        parent = expected_parent(root, path)
        recorded = (checkpoint.get("init_from") or {}).get("sha256")
        if not parent.is_file():
            problems.append(f"parent {parent} is missing")
        else:
            hashes.setdefault(str(parent), sha256(parent))
            if recorded != hashes[str(parent)]:
                problems.append(f"recorded parent hash does not match {parent}")
    return problems


def plan_jobs(checkpoints, views, root: Path) -> list[dict]:
    jobs = []
    for role, path in checkpoints:
        own = train_view_from_path(role, path)
        if own not in VIEWS:
            raise ValueError(f"cannot tell the training view of {path}")
        targets = []
        for view in views:
            target = own if view == "own" else view
            if target not in targets:
                targets.append(target)
        for target in targets:
            jobs.append({"role": role, "path": str(path), "run": str(path.parent.relative_to(root)),
                         "checkpoint_file": path.name, "eval_view": target})
    return jobs


def job_key(run: str, checkpoint_file: str, sha: str, view: str, protocol: dict) -> tuple:
    return (run, checkpoint_file, sha, view, protocol.get("version"), protocol.get("episodes"),
            protocol.get("seed"), protocol.get("policy"))


def repair_and_load_done(output: Path) -> set:
    """Keys of the jobs already in output. A last line cut short by an interruption is removed, so the next
    row starts on its own line; that job simply runs again."""
    done = set()
    if not output.exists():
        return done
    data = output.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        with output.open("r+b") as stream:
            stream.truncate(cut)
        print(f"Removed an incomplete last line from {output}", flush=True)
        data = data[:cut]
    for line in data.decode("utf-8").splitlines():
        try:
            row = json.loads(line)
            done.add(job_key(row["run"], row["checkpoint_file"], row["sha256"], row["eval_view"], row["protocol"]))
        except (json.JSONDecodeError, KeyError, TypeError):
            continue  # not a result row: ignored
    return done


def run_job(job: dict, protocol: dict):
    start = time.time()
    try:
        result = evaluate_checkpoint(job["path"], episodes=protocol["episodes"], seed=protocol["seed"],
                                     device="cpu", view=job["eval_view"], quiet=True)
    except Exception:  # reported by the parent; the other jobs continue
        return None, traceback.format_exc(), time.time() - start
    return result, None, time.time() - start


def init_worker():
    # The parent stops the workers itself on Ctrl-C / SIGTERM; no tracebacks from every worker.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def exit_on_signal(signum, _frame):
    raise SystemExit(128 + signum)  # runs the finally blocks, which stop the workers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=list(SETS), default="final", help="which checkpoints (see above)")
    parser.add_argument("--root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--archs", nargs="+", default=None, help="a subset of the set's agents")
    parser.add_argument("--roles", nargs="+", choices=ROLES, default=list(ROLES),
                        help="scratch and/or finetune (curriculum) runs")
    parser.add_argument("--train-views", nargs="+", choices=VIEWS, default=None,
                        help="only checkpoints trained on these views (default: the set's)")
    parser.add_argument("--views", nargs="+", choices=("own", *VIEWS), default=None,
                        help="views to play each checkpoint on; own = its training view (default: the set's)")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=4, help="CPU processes; 0 runs in this process")
    parser.add_argument("--output", type=Path, default=None, help="JSON lines file (default: the set's)")
    parser.add_argument("--dry-run", action="store_true", help="list the jobs and exit")
    args = parser.parse_args()
    if args.episodes <= 0 or args.seed < 0 or args.workers < 0:
        parser.error("--episodes must be positive, --seed and --workers nonnegative")
    chosen = SETS[args.set]
    archs = args.archs or list(chosen["archs"])
    train_views = args.train_views or list(chosen["train_views"])
    views = args.views or list(chosen["views"])
    output = args.output or chosen["output"]
    # "policy" stays in the protocol so that the rows written so far keep matching on resume.
    protocol = {"version": PROTOCOL_VERSION, "episodes": args.episodes, "seed": args.seed,
                "policy": "stochastic", "device": "cpu"}

    checkpoints = discover(args.root, archs, args.roles, chosen["scratch_files"], chosen["finetune_files"],
                           train_views, chosen["finetune_tag"])
    if not checkpoints:
        parser.error(f"no finished checkpoints of set '{args.set}' found under {args.root} for {' '.join(archs)}")
    hashes = {str(path): sha256(path) for _, path in checkpoints}
    problems = [f"  {path}: {problem}" for role, path in checkpoints
                for problem in check_checkpoint(args.root, role, path, hashes)]
    if problems:
        parser.error("checkpoints that do not match their folders:\n" + "\n".join(problems))
    jobs = plan_jobs(checkpoints, views, args.root)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a+", encoding="utf-8") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another evaluate_sweep.py is writing {output}")
        done = repair_and_load_done(output)
        stream.seek(0, os.SEEK_END)
        todo = [job for job in jobs
                if job_key(job["run"], job["checkpoint_file"], hashes[job["path"]], job["eval_view"], protocol)
                not in done]
        counts = {role: sum(r == role for r, _ in checkpoints) for role in ROLES}
        print(f"{len(checkpoints)} checkpoints ({', '.join(f'{n} {r}' for r, n in counts.items() if n)}), "
              f"{len(jobs)} jobs, {len(jobs) - len(todo)} already in {output}, {len(todo)} to run "
              f"with {args.workers} workers", flush=True)
        if args.dry_run:
            for job in todo:
                print(f"  {job['run']}/{job['checkpoint_file']} on {job['eval_view']}")
            return
        if not todo:
            return
        failures = run_all(todo, protocol, hashes, args.workers, stream)
    print(f"Finished: {len(todo) - failures} written to {output}, {failures} failed", flush=True)
    if failures:
        sys.exit(1)


def run_all(todo, protocol, hashes, workers, stream) -> int:
    versions = software_versions()
    failures, written, started = 0, 0, time.time()

    def record(index, job, result, error, seconds):
        nonlocal failures, written
        label = f"[{index}/{len(todo)}] {job['run']}/{job['checkpoint_file']} on {job['eval_view']}"
        train_view = train_view_from_path(job["role"], Path(job["path"]))
        if error is None and result["sha256"] != hashes[job["path"]]:
            error = "checkpoint changed during the evaluation"
        if error is None and (result["eval_view"], result["train_view"]) != (job["eval_view"], train_view):
            error = (f"played {result['eval_view']} / trained on {result['train_view']}, "
                     f"expected {job['eval_view']} / {train_view}")
        if error is not None:
            failures += 1
            print(f"{label}: FAILED {error}", file=sys.stderr, flush=True)
            return
        # The runner's fields come last so the checkpoint's own metadata can never overwrite them;
        # the checkpoint's saved "run" (None for older checkpoints) is kept as checkpoint_run.
        row = {**{k: v for k, v in result.items() if k not in ("run", "eval_view", "train_view")},
               "checkpoint_run": result.get("run"),
               "role": job["role"], "run": job["run"], "checkpoint_file": job["checkpoint_file"],
               "eval_view": job["eval_view"], "train_view": train_view,
               "protocol": protocol, "software_versions": versions,
               "evaluated_at": datetime.now(timezone.utc).isoformat(), "seconds": round(seconds, 1)}
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        written += 1
        summary, win = result["summary"], result["summary"]["completed_win_rate"]
        eta = (time.time() - started) / index * (len(todo) - index)
        print(f"{label}: return {summary['mean_return']:+.1f}, win rate {'n/a' if win is None else f'{win:.0%}'}, "
              f"{seconds / 60:.1f} min (ETA {eta / 3600:.1f} h)", flush=True)

    if workers == 0:
        for index, job in enumerate(todo, 1):
            record(index, job, *run_job(job, protocol))
        return failures

    previous = {sig: signal.signal(sig, exit_on_signal) for sig in (signal.SIGTERM, signal.SIGHUP)}
    executor = concurrent.futures.ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker)
    futures = {}
    try:
        futures = {executor.submit(run_job, job, protocol): job for job in todo}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                result, error, seconds = future.result()
            except concurrent.futures.process.BrokenProcessPool:
                # A worker died (e.g. killed by the OOM killer): every job not yet written fails, so a rerun
                # resumes exactly them.
                lost = len(todo) - written - failures
                print(f"A worker process died; {lost} unfinished jobs are counted as failed. "
                      "Rerun the same command to resume them.", file=sys.stderr, flush=True)
                return failures + lost
            record(index, futures[future], result, error, seconds)
        return failures
    finally:
        for future in futures:
            future.cancel()
        # shutdown() alone waits for running jobs; stop the workers outright instead.
        for process in list(getattr(executor, "_processes", {}).values()):
            process.terminate()
        executor.shutdown(wait=True, cancel_futures=True)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
