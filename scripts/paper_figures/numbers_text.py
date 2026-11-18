"""Numbers quoted in the paper's text that no table or figure shows exactly, recomputed from results/.

    uv run python scripts/paper_figures/numbers_text.py

Prints one line per sentence of the paper, in the order of the paper (writes no file). The number of
consecutive steps an incoming ball is hidden by the fog (Section 3) is printed by numbers_fog_exposure.py.
"""

import json

from load import final_rows, model_of, probes, returns, wipes
from style import ANALYSIS

SHIFTS = (-8, -4, 4, 8)
MIN_BIN_EPISODES = 20  # the last bin of a training run holds the few games logged after its last full bin


def fmt(v: float, d: int = 2) -> str:
    """Rounded half up, as in the paper (171/200 = 0.855 -> 0.86)."""
    return f"{v + 1e-9:.{d}f}"


def span(values, d=2) -> str:
    return f"{fmt(min(values), d)}-{fmt(max(values), d)}"


def replay_noise() -> None:
    """Section 3: two untouched replays of the same flights with different action seeds."""
    wipe = [abs(t["control"]["return_rate"] - t["control_b"]["return_rate"]) for t in wipes().values()]
    shift = [abs(rows[0]["return_rate"]["shift_0"] - rows[0]["return_rate"]["control_b"])
             for rows in final_rows(ANALYSIS / "enemy_shift.jsonl").values()]
    print(f"[3 Method] two untouched replays differ by at most {max(wipe + shift):.3f} "
          f"(memory wipes: {max(wipe):.3f} over {len(wipe)} models; paddle shift: {max(shift):.3f} over "
          f"{len(shift)} models)")


def data_sizes() -> None:
    """Section 4: recorded flights per model and replayed flights per intervention."""
    passes = [p["passes"] for p in probes().values()]
    print(f"[4 Datasets] recorded flights per model: {min(passes)}-{max(passes)} ({len(passes)} models)")
    sizes = {"memory wipes": {t["control"]["events"] for t in wipes().values()}}
    for name, file in (("paddle shift", "enemy_shift.jsonl"), ("hold / ball erased", "commit_hold.jsonl"),
                       ("attention block", "attention_block_controls.jsonl")):
        sizes[name] = {rows[0]["events"] for rows in final_rows(ANALYSIS / file).values()}
    print("[4 Datasets] replayed flights per model: "
          + "; ".join(f"{name} {sorted(n)}" for name, n in sizes.items()))


def fog_shortcut() -> None:
    """Section 5.2: the 18 models trained on Fog (3 agents x scratch / curriculum x 3 seeds)."""
    plain, edited = [], []
    for (arch, kind, view, seed), rows in final_rows(ANALYSIS / "view_interventions.jsonl").items():
        if view == "fog":
            for r in rows:
                if r["transform"] == "none":
                    plain.append(r["mean_return"])
                elif r["transform"] in ("mirror_enemy", "erase_enemy"):
                    edited.append(r["mean_return"])
    print(f"[5.2] whole games, {len(plain)} Fog models: return {min(plain):+.1f} to {max(plain):+.1f} plain, "
          f"{min(edited):+.1f} to {max(edited):+.1f} with the opponent's paddle mirrored or erased")
    unshifted, worst = [], []
    for (arch, kind, view, seed), rows in final_rows(ANALYSIS / "enemy_shift.jsonl").items():
        if view == "fog":
            rate = rows[0]["return_rate"]
            unshifted.append(rate["shift_0"])
            worst.append(min(rate[f"shift_{d}"] for d in SHIFTS))
    print(f"[5.2] paddle shifted, {len(worst)} Fog models: hit rate {span(unshifted)} unshifted, "
          f"{span(worst)} at the worst shift of 4 or 8 px")


def cnn_blind() -> None:
    """Section 5.5: ball erased for one flight, rally regularity, learning onset (Fig. 6 and 7 show them)."""
    hold = final_rows(ANALYSIS / "commit_hold.jsonl")

    def rates(archs, branch):
        return [rows[0]["branches"][branch]["return_rate"] for (arch, kind, view, seed), rows in hold.items()
                if arch in archs and kind == "scratch" and view == "fog_mask"]
    print(f"[5.5] ball erased for one flight, Fog+Mask scratch: recurrent agents {span(rates(('lstm', 'attn_lstm_wide'), 'blind'))}, "
          f"CNN {span(rates(('cnn',), 'blind'))} (untouched {span(rates(('cnn',), 'control'))})")

    ret = returns()
    near = []
    for r in json.loads((ANALYSIS / "rally_regularity.json").read_text()):
        model = model_of(r["run"])
        if model and model[2] == "fog_mask" and r["recording"].endswith("__final.npz") and ret[model][0] > 0:
            near.append(r["near_median"])
    print(f"[5.5] models that win Fog+Mask ({len(near)}): share of balls arriving within 4 px of the usual "
          f"height {span(near)}")

    onset = {"cnn": [], "lstm": []}
    for c in json.loads((ANALYSIS / "learning_curves.json").read_text()):
        if c["arch"] in onset and c["kind"] == "scratch" and c["view"] == "fog_mask":
            b = c["bin_steps"] / 1e6
            full = [(i, m) for i, (m, n) in enumerate(zip(c["mean_return"], c["episodes"]))
                    if m is not None and n >= MIN_BIN_EPISODES]
            # end of the first 0.5M-step bin after which the training return stays positive
            first = next(i for j, (i, _) in enumerate(full) if all(m > 0 for _, m in full[j:]))
            onset[c["arch"]].append((first + 1) * b)
    print(f"[5.5] training return on Fog+Mask positive for good after: CNN {span(onset['cnn'], 1)}M, "
          f"LSTM {span(onset['lstm'], 1)}M steps (scratch)")


def main() -> None:
    replay_noise()
    data_sizes()
    fog_shortcut()
    cnn_blind()


if __name__ == "__main__":
    main()
