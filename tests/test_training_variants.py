"""Training variants: --run-tag folders (the 15M-step curriculum control), the finished-run guard,
long-run milestones and --resume of an interrupted run."""

import io
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import pong_rl.train
from pong_rl.train import LONG_RUN_CHECKPOINT_STEPS, Args, parse_args
from tests.helpers import inside_temporary_directory, load, run_training


class TrainingVariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def parent(self, arch="lstm"):
        run_training(Args(num_steps=2, arch=arch, total_timesteps=4, num_envs=1), (0, 3))
        return Path("checkpoints", "scratch", arch, "clean", "seed_1", "step_3.pt")

    def test_run_tag_gets_its_own_folder_and_keeps_the_original_untouched(self):
        with inside_temporary_directory():
            parent = self.parent()
            args = dict(num_steps=2, arch="lstm", use_fog=True, mask_enemy=True, total_timesteps=8, num_envs=1,
                        init_from=str(parent))
            run_training(Args(**args), (0, 3, 5))
            original = Path("checkpoints", "finetune", "lstm", "clean_3_to_fog_mask", "seed_1")
            before = {p.name: p.read_bytes() for p in original.glob("*.pt")}
            run_training(Args(**args, run_tag="ft15M"), (0, 3, 5))
            tagged = Path("checkpoints", "finetune", "lstm", "clean_3_to_fog_mask__ft15M", "seed_1")
            self.assertEqual(sorted(p.name for p in tagged.glob("*.pt")), ["final.pt", "step_3.pt", "step_5.pt"])
            self.assertEqual(load(tagged / "final.pt")["run"], "finetune/lstm/clean_3_to_fog_mask__ft15M/seed_1")
            self.assertEqual({p.name: p.read_bytes() for p in original.glob("*.pt")}, before)

    def test_a_finished_run_is_never_overwritten(self):
        with inside_temporary_directory():
            parent = self.parent()
            final = parent.parent / "final.pt"
            before = final.read_bytes()
            with self.assertRaisesRegex(ValueError, "already holds a finished run"):
                run_training(Args(num_steps=2, arch="lstm", total_timesteps=4, num_envs=1), (0, 3))
            self.assertEqual(final.read_bytes(), before)

    def test_long_runs_save_the_extra_milestones(self):
        self.assertEqual(LONG_RUN_CHECKPOINT_STEPS, (17_500_000, 20_000_000, 22_500_000, 25_000_000))
        with inside_temporary_directory(), patch("pong_rl.train.LONG_RUN_CHECKPOINT_STEPS", (7, 9, 11)):
            run_training(Args(num_steps=2, total_timesteps=10, num_envs=1), (0, 3, 5))
            folder = Path("checkpoints", "scratch", "cnn", "clean", "seed_1")
            self.assertEqual(sorted(p.name for p in folder.glob("*.pt")),
                             ["final.pt", "step_00.0M.pt", "step_3.pt", "step_5.pt", "step_7.pt", "step_9.pt"])

    def finetune(self, parent, crash_at=None, learning_rates=None):
        """Fine-tune to 12 steps (updates at 6, 8, 10, 12; milestones 5 and 9); optionally crash in an update."""
        args = Args(num_steps=2, arch="lstm", use_fog=True, mask_enemy=True, total_timesteps=12, num_envs=1,
                    init_from=str(parent), run_tag="ft")
        calls = []
        original = pong_rl.train.save_checkpoint

        def crashing_save(*a, **k):  # crash right after the run's crash_at-th checkpoint is written
            original(*a, **k)
            calls.append(k.get("checkpoint_step"))
            if crash_at is not None and len(calls) == crash_at:
                raise KeyboardInterrupt("simulated crash")
        with patch("pong_rl.train.save_checkpoint", crashing_save):
            try:
                run_training(args, (0, 3, 5, 9), learning_rates)
            except KeyboardInterrupt:
                pass
        return Path("checkpoints", "finetune", "lstm", "clean_3_to_fog_mask__ft", "seed_1")

    def resume(self, path, learning_rates=None):
        with patch("sys.argv", ["pong-rl", "--resume", str(path)]):
            args = parse_args()
        self.assertEqual((args.arch, args.total_timesteps, args.resume), ("lstm", 12, str(path)))
        run_training(args, (0, 3, 5, 9), learning_rates)

    def test_resume_continues_an_interrupted_run_on_its_schedule_without_touching_its_files(self):
        with inside_temporary_directory():
            parent = self.parent()
            full_rates = []
            folder = self.finetune(parent, learning_rates=full_rates)
            reference = load(folder / "final.pt")
            self.assertIn("optimizer_state_dict", reference)
            stored = folder.with_name("seed_reference")
            folder.rename(stored)

            cut_rates = []
            self.finetune(parent, crash_at=2, learning_rates=cut_rates)  # crash after step_5.pt
            self.assertEqual(sorted(p.name for p in folder.glob("*.pt")), ["step_3.pt", "step_5.pt"])
            before = {p.name: p.read_bytes() for p in folder.glob("*.pt")}
            with self.assertRaisesRegex(ValueError, "final.pt"):
                self.resume(stored / "final.pt")
            resumed_rates = []
            self.resume(folder / "step_5.pt", resumed_rates)
            self.assertEqual(sorted(p.name for p in folder.glob("*.pt")),
                             ["final.pt", "step_3.pt", "step_5.pt", "step_9.pt"])
            self.assertEqual({n: (folder / n).read_bytes() for n in before}, before)  # untouched
            self.assertEqual(cut_rates + resumed_rates, full_rates)  # same learning-rate schedule
            final = load(folder / "final.pt")
            self.assertEqual((final["global_step"], final["updates"], final["start_step"]),
                             (reference["global_step"], reference["updates"], reference["start_step"]))
            self.assertEqual(final["resumed_from"]["checkpoint"], "step_5.pt")
            self.assertFalse(final["resumed_from"]["fresh_optimizer"])
            self.assertEqual(final["init_from"]["path"], reference["init_from"]["path"])
            # The fake update adds 1 to the actor bias per update: same number of updates as uninterrupted.
            torch.testing.assert_close(final["model_state_dict"]["actor.bias"],
                                       reference["model_state_dict"]["actor.bias"])
            with self.assertRaisesRegex(ValueError, "already holds a finished run"):
                self.resume(folder / "step_5.pt")

    def test_cli_parses_and_validates_the_fine_tune_options(self):
        with inside_temporary_directory():
            torch.save({"arch": "lstm", "args": {"arch": "lstm"}}, "p.pt")
            argv = ["pong-rl", "--arch", "lstm", "--init-from", "p.pt", "--run-tag", "ft15M"]
            with patch("sys.argv", argv):
                args = parse_args()
            self.assertEqual((args.arch, args.init_from, args.run_tag), ("lstm", "p.pt", "ft15M"))
            # A parent of another architecture, or a missing one, is a usage error, not a traceback.
            for bad, message in ((["--run-tag", "a/b"], "--run-tag"), (["--arch", "transformer"], "invalid choice"),
                                 (["--arch", "cnn", "--init-from", "p.pt"], "holds a lstm model"),
                                 (["--init-from", "missing.pt"], "is not a file")):
                with self.subTest(bad=bad), patch("sys.argv", ["pong-rl", *bad]), \
                        patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit):
                    parse_args()
                self.assertIn(message, err.getvalue())


if __name__ == "__main__":
    unittest.main()
