"""How long the fog hides an incoming ball (Section 3: "an incoming ball is hidden for about 14 consecutive agent
steps"), recomputed from results/evaluations/fog_exposure.jsonl.

    uv run python scripts/paper_figures/numbers_fog_exposure.py

The file holds the 30 evaluation games of the CNN and LSTM scratch models trained on Fog and Fog+Mask. Each game
lists its hidden runs: maximal stretches of consecutive agent steps in which the ball is on the court but hidden
by the fog, with their direction (incoming = moving towards the agent). Prints the median and interquartile range
of the length of the incoming runs, pooled over all games and models, and per model (writes no file).
"""

import numpy as np

from style import EVALUATIONS, read_jsonl


def describe(lengths) -> str:
    q1, median, q3 = np.percentile(lengths, [25, 50, 75])
    return f"median {median:g}, IQR {q1:g}-{q3:g} steps (n = {len(lengths)} runs)"


def main() -> None:
    pooled = []
    for row in read_jsonl(EVALUATIONS / "fog_exposure.jsonl"):
        lengths = [run["length"] for game in row["games"] for run in game["runs"] if run["direction"] == "incoming"]
        pooled += lengths
        print(f"{row['run']:28s} {describe(lengths)}")
    print(f"{'all models':28s} {describe(pooled)}")


if __name__ == "__main__":
    main()
