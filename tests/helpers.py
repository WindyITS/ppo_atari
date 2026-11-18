"""Shared by the training tests: a tiny game and a short pong_rl.train.main run inside a temporary folder."""

import contextlib
import io
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
import torch._dynamo  # imported here because Adam.load_state_dict imports it lazily and the tests mock torch.backends

from pong_rl.train import main

# PyTorch sets up its optimizer and device registry lazily: do it before any test mocks the device probes.
torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])


class ShortGame(gym.Env):
    """Blank frames, reward 1 every step, game over after two steps."""

    def __init__(self, channels):
        self.observation_space = gym.spaces.Box(0, 255, (channels, 84, 84), np.uint8)
        self.action_space = gym.spaces.Discrete(6)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.zeros(self.observation_space.shape, np.uint8), {}

    def step(self, action):
        self.steps += 1
        return np.zeros(self.observation_space.shape, np.uint8), 1.0, self.steps == 2, False, {}


@contextlib.contextmanager
def inside_temporary_directory():
    """Run inside an empty folder, so checkpoints/ and logs/ are written there."""
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        try:
            yield
        finally:
            os.chdir(previous)


def load(path):
    return torch.load(path, weights_only=True)


def run_training(args, milestones, learning_rates=None):
    """pong_rl.train.main with args on ShortGame, milestones as CHECKPOINT_STEPS, on the CPU.

    The PPO update is replaced by adding 1 to the actor bias, so a checkpoint shows how many updates preceded
    it; learning_rates (a list) collects the learning rate of every update.
    """
    def factory(*unused, **kwargs):
        return lambda: gym.wrappers.RecordEpisodeStatistics(ShortGame(kwargs["frame_stack"]))

    def update(agent, optimizer, *unused):
        if learning_rates is not None:
            learning_rates.append(optimizer.param_groups[0]["lr"])
        with torch.no_grad():
            agent.actor.bias.add_(1)
        return {"charts/optimizer_steps": 1}

    with (patch("pong_rl.train.parse_args", return_value=args),
          patch("pong_rl.train.CHECKPOINT_STEPS", milestones),
          patch("pong_rl.train.make_env", factory),
          patch("pong_rl.train.update_policy", update),
          patch("pong_rl.train.torch.cuda.is_available", return_value=False),
          patch("pong_rl.train.torch.backends.mps.is_available", return_value=False),
          contextlib.redirect_stdout(io.StringIO())):
        main()
