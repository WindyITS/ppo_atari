"""Episode records (win, loss, draw or timeout) for training logs and evaluation reports, and their summary."""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class Episode:
    global_step: int
    episode_return: float
    episode_length: int
    terminated: bool
    truncated: bool

    def __post_init__(self):
        if self.global_step < 0 or self.episode_length <= 0:
            raise ValueError("episode steps must be nonnegative and length must be positive")
        if not math.isfinite(self.episode_return):
            raise ValueError("episode return must be finite")
        if not (self.terminated or self.truncated):
            raise ValueError("an episode record must have an end flag")

    @property
    def outcome(self) -> str:
        # ALE can report both flags on the last frame. A genuine game over takes precedence.
        if self.terminated:
            return "win" if self.episode_return > 0 else "loss" if self.episode_return < 0 else "draw"
        return "timeout"

    def to_dict(self) -> dict:
        return {**asdict(self), "outcome": self.outcome}


def summarize_episodes(episodes) -> dict:
    episodes = list(episodes)
    count = len(episodes)
    outcomes = [ep.outcome for ep in episodes]
    wins, losses, draws, timeouts = (outcomes.count(name) for name in ("win", "loss", "draw", "timeout"))
    completed = wins + losses + draws
    return {
        "episodes": count,
        "completed_games": completed,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "timeouts": timeouts,
        "positive_timeouts": sum(ep.outcome == "timeout" and ep.episode_return > 0 for ep in episodes),
        "mean_return": sum(ep.episode_return for ep in episodes) / count if count else None,
        "mean_episode_length": sum(ep.episode_length for ep in episodes) / count if count else None,
        "completed_win_rate": wins / completed if completed else None,
        "timeout_fraction": timeouts / count if count else None,
        "positive_return_fraction": sum(ep.episode_return > 0 for ep in episodes) / count if count else None,
    }

