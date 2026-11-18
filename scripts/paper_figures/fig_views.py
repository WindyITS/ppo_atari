"""Figure `views` (Fig. 1, fig:views; results/figures/views.pdf): the four views of one Pong flight, as the agent
receives them (84x84 frames).

    uv run python scripts/paper_figures/fig_views.py

Four games run in lockstep (same seed, same actions), one per view, with the occlusion wrappers of the
training code (src/pong_rl/envs.py, wrappers.py). A scripted player moves its paddle towards the ball's true
height until one flight goes from a hit by the opponent's paddle, off one wall, to a return by the agent's
paddle. Every panel shows that view's frame at the moment of the opponent's hit (the ball at the opponent's
paddle) and the flight that follows on top of it: one dot per agent step (4 emulator frames), filled where the
view shows the ball, hollow where it does not; the line is solid where the ball is visible and dashed where it
is hidden. A faint outline marks the agent's paddle when the ball reaches it. Hidden regions are tinted and
hatched. Needs no result file: it runs the game (ALE) and the training code's wrappers.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *  # noqa: E402,F401,F403

import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.legend_handler import HandlerPatch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import ale_py  # noqa: E402
import gymnasium as gym  # noqa: E402

from pong_rl.analysis import scene  # noqa: E402
from pong_rl.envs import make_env  # noqa: E402
from pong_rl.wrappers import COURT_Y_MAX, COURT_Y_MIN  # noqa: E402

gym.register_envs(ale_py)

FLAGS = {"clean": (False, False), "mask": (False, True), "fog": (True, False), "fog_mask": (True, True)}
SUBTITLE = {"clean": "nothing is hidden", "mask": "opponent paddle hidden",
            "fog": "ball hidden in agent's half", "fog_mask": "ball and opponent hidden"}
FOG_X = (42, 72)    # FogWrapper columns [42, 72)
MASK_X = (6, 12)    # EnemyMaskWrapper columns [6, 12)
AGENT_X = (73, 76)  # the agent's paddle columns
ROWS = (11, 80)     # crop: the court, both wall edges and a sliver of each wall; drops the score digits
SEED = 3
# Grayscale frame drawn in the game's colours: background (87) is the court brown, bright pixels go to white.
FRAME_CMAP = LinearSegmentedColormap.from_list(
    "pong", [(0.0, "#1e0f04"), (87 / 255, COURT), (125 / 255, "#e3cdb6"), (1.0, "#f7f2ec")])


def record_flight(seed: int = SEED, max_steps: int = 4000):
    """Lockstep games, one per view. Returns, for each agent step of one flight (from the opponent's hit to the
    agent's paddle, plus the first step of the return): the ball's and paddles' positions on the clean 84x84
    frame, whether each view shows the ball, and every view's frame."""
    envs = {v: make_env("ALE/Pong-v5", use_fog=f, mask_enemy=m, frame_stack=1,
                        tap_clean_frame=True)() for v, (f, m) in FLAGS.items()}
    seen = {v: np.asarray(env.reset(seed=seed)[0])[-1] for v, env in envs.items()}
    steps = []  # dicts: x, y, where (scene.locate on the clean frame), visible{view}, frames{view}
    try:
        for _ in range(max_steps):
            clean = np.asarray(envs["clean"].get_wrapper_attr("clean_frame"))
            where = scene.locate(clean)
            steps.append({"x": where["ball_x"], "y": where["ball_y"], "where": where,
                          "visible": {v: scene.locate(clean, seen[v])["visible"] for v in FLAGS},
                          "frames": {v: seen[v].copy() for v in FLAGS}})
            target = where["ball_y"] if where["ball_y"] == where["ball_y"] else 46.0
            agent = where["agent_y"]
            action = 0 if agent != agent or abs(target - agent) < 1.5 else (2 if target < agent else 3)
            for v, env in envs.items():
                obs, _, terminated, truncated, _ = env.step(action)
                seen[v] = np.asarray(obs)[-1]
                if terminated or truncated:
                    raise RuntimeError("game ended before a suitable flight")
            flight = complete_flight(steps)
            if flight is not None:
                return flight
    finally:
        for env in envs.values():
            env.close()
    raise RuntimeError("no suitable flight found")


def complete_flight(steps):
    """The last flight once it is complete, if it reads well; None otherwise. The flight starts at the opponent's
    hit: the ball, having come from the right, is at the opponent's paddle (x <= 13, within the paddle's rows)
    and then moves right. It bounces off one wall exactly once, in mid-court, and ends at the agent's paddle,
    which returns it (the ball is within the paddle's rows and then moves left)."""
    xs = np.array([s["x"] for s in steps], float)
    n = len(xs)
    if n < 4 or xs[-1] != xs[-1]:
        return None
    arrive = n - 2 if xs[n - 2] == xs[n - 2] else n - 3   # the ball touching a paddle can be missed for a step
    if not (xs[arrive] > 70 and xs[-1] < xs[arrive]):
        return None
    start = arrive
    while start > 0 and xs[start - 1] == xs[start - 1] and xs[start - 1] < xs[start]:
        start -= 1
    before = xs[start - 1] if start > 0 else float("nan")
    hit, ret = steps[start]["where"], steps[arrive]["where"]
    if not (xs[start] <= 13 and (before != before or before >= xs[start])
            and hit["enemy_top"] - 2 <= steps[start]["y"] <= hit["enemy_bottom"] + 2
            and ret["agent_top"] - 2 <= steps[arrive]["y"] <= ret["agent_bottom"] + 2):
        return None
    ys = np.array([s["y"] for s in steps[start:arrive + 1]])
    turns = np.flatnonzero(np.diff(np.sign(np.diff(ys))) != 0) + 1
    if len(turns) != 1 or not 25 <= xs[start + turns[0]] <= 62:
        return None
    return steps[start:n]


def hidden_at(view: str, x: float) -> bool:
    fog, mask = FLAGS[view]
    return (fog and FOG_X[0] - 0.5 <= x < FOG_X[1] - 0.5) or (mask and MASK_X[0] - 0.5 <= x < MASK_X[1] - 0.5)


def draw_path(ax, view, xs, ys):
    """Line through the ball's per-step positions, cut at the hidden region's edges: solid where the view
    shows the ball, dashed where it does not."""
    ts = np.linspace(0, len(xs) - 1, 40 * len(xs))
    px, py = np.interp(ts, np.arange(len(xs)), xs), np.interp(ts, np.arange(len(ys)), ys)
    gone = np.array([hidden_at(view, x) for x in px])
    cuts = np.flatnonzero(np.diff(gone.astype(int))) + 1
    for run in np.split(np.arange(len(ts)), cuts):
        run = np.append(run, min(run[-1] + 1, len(ts) - 1))
        g = gone[run[0]]
        ax.plot(px[run], py[run], color=BALL, linewidth=0.8 if g else 1.0,
                linestyle=(0, (2.4, 1.6)) if g else "-", dash_capstyle="butt", solid_capstyle="round",
                zorder=4)


def main():
    flight = record_flight()
    # The flight from the opponent's hit (path[0], the moment every panel shows) to the agent's paddle.
    xs_all = np.array([s["x"] for s in flight], float)
    hit = int(np.nanargmax(xs_all))
    path = [s for s in flight[:hit + 1] if s["x"] == s["x"]]
    xs = np.array([s["x"] for s in path])
    ys = np.array([s["y"] for s in path])
    n_hidden = {v: sum(not s["visible"][v] for s in path) for v in FLAGS}
    print(f"flight: {len(path)} steps; hidden steps per view: {n_hidden}")
    arrival = path[-1]["where"]

    top, bottom = ROWS
    fig_h = 1.75
    fig = plt.figure(figsize=(FULL_W, fig_h))
    fig.set_constrained_layout(False)
    # Layout in inches: legend strip at the bottom, two title lines above each panel.
    legend_h, title_h, gap = 0.16, 0.29, 0.09
    panel_h = fig_h - legend_h - title_h - 0.02
    panel_w = panel_h * 84 / (bottom - top)
    x_start = (FULL_W - 4 * panel_w - 3 * gap) / 2
    for k, view in enumerate(VIEWS):
        ax = fig.add_axes(((x_start + k * (panel_w + gap)) / FULL_W, legend_h / fig_h,
                           panel_w / FULL_W, panel_h / fig_h))
        frame = path[0]["frames"][view]
        ax.imshow(frame, cmap=FRAME_CMAP, vmin=0, vmax=255, interpolation="nearest",
                  extent=(-0.5, 83.5, 83.5, -0.5))
        fog, mask = FLAGS[view]
        regions = ([FOG_X] if fog else []) + ([MASK_X] if mask else [])
        for x0, x1 in regions:
            box = dict(xy=(x0 - 0.5, COURT_Y_MIN - 0.5), width=x1 - x0, height=COURT_Y_MAX - COURT_Y_MIN)
            ax.add_patch(Rectangle(**box, facecolor=FOG_TINT, alpha=0.30, edgecolor="none", zorder=2))
            ax.add_patch(Rectangle(**box, fill=False, hatch="//////", edgecolor=FOG_TINT, linewidth=0,
                                   alpha=0.55, zorder=2))
            ax.add_patch(Rectangle(**box, fill=False, edgecolor=FOG_TINT, linewidth=0.7,
                                   linestyle=(0, (2, 1.2)), zorder=3))
        draw_path(ax, view, xs, ys)
        vis = np.array([s["visible"][view] for s in path])
        ax.scatter(xs[vis], ys[vis], s=4.5, facecolor=BALL, edgecolor="none", zorder=5)
        ax.scatter(xs[~vis], ys[~vis], s=4.5, facecolor=COURT, edgecolor=BALL, linewidth=0.5, zorder=5)
        # The agent's paddle when the ball reaches it (the frame shows it at the opponent's hit).
        ax.add_patch(Rectangle((AGENT_X[0] - 0.5, arrival["agent_top"] - 0.5), AGENT_X[1] - AGENT_X[0],
                               arrival["agent_bottom"] - arrival["agent_top"] + 1, fill=False, edgecolor=BALL,
                               linewidth=0.6, linestyle=(0, (1.5, 1.0)), alpha=0.85, zorder=3))
        # Arrow head at the end of the flight.
        ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]),
                    arrowprops=dict(arrowstyle="-|>", color=BALL, lw=0, mutation_scale=6), zorder=6)
        if view == "clean":
            locate = path[0]["where"]
            ey, ay = locate["enemy_y"], locate["agent_y"]
            below = ys[1] < ys[0]   # the label goes on the side of the paddle the flight leaves free
            ax.annotate("opponent", xy=(11.5, ey), xytext=(15, ey + (10 if below else -10)),
                        color=BALL, fontsize=6.5, va="center", ha="left",
                        arrowprops=dict(arrowstyle="-", color=BALL, lw=0.5, shrinkA=0.5, shrinkB=0.5))
            ax.annotate("agent", xy=(74, ay - 4), xytext=(83, ay - 13 if ay > 40 else ay + 13),
                        color=BALL, fontsize=6.5, va="center", ha="right",
                        arrowprops=dict(arrowstyle="-", color=BALL, lw=0.5, shrinkA=0.5, shrinkB=0.5))
        ax.set_xlim(-0.5, 83.5)
        ax.set_ylim(bottom - 0.5, top - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(0.0, 1.0 + 0.135, VIEW_NAME[view], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7.5, fontweight="bold", color=INK)
        ax.text(0.0, 1.0 + 0.025, SUBTITLE[view], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7.5, color=INK_2)

    # Legend under the panels (dark marks on white, matching the light marks on the court).
    handles = [plt.Line2D([], [], color=INK_2, linewidth=1.0, marker="o", markersize=2.6,
                          markerfacecolor=INK_2, markeredgecolor="none"),
               plt.Line2D([], [], color=INK_2, linewidth=0.8, linestyle=(0, (2.4, 1.6)), marker="o",
                          markersize=2.6, markerfacecolor="white", markeredgecolor=INK_2, markeredgewidth=0.5),
               Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK_2, linewidth=0.6, linestyle=(0, (1.5, 1.0))),
               Rectangle((0, 0), 1, 1, facecolor=FOG_TINT, alpha=0.6, hatch="//////", edgecolor=FOG_TINT,
                         linewidth=0.0)]
    labels = ["ball visible (one dot per agent step)", "ball hidden from the agent", "agent's paddle at the ball's arrival",
              "region painted over"]
    paddle = HandlerPatch(patch_func=lambda legend, orig_handle, xdescent, ydescent, width, height, fontsize:
                          Rectangle((0.7 * width - 0.12 * height - xdescent, -0.35 * height - ydescent),
                                    0.24 * height, 1.7 * height))
    fig.legend(handles, labels, handler_map={handles[2]: paddle}, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.025), fontsize=7,
               handlelength=2.4, columnspacing=1.8, handletextpad=0.5, frameon=False)
    save(fig, "views")


if __name__ == "__main__":
    main()
