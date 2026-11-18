# Hiding the Ball Is Not Enough: Shortcuts, Memory and Attention in Occluded Pong

**Giulio Sighieri, Giovanni Ciaramella, Ion Babin** · Bocconi University · course project for *Deep Learning for
Computer Vision* · **Paper: [`paper/main.pdf`](paper/main.pdf)**

When does a visual agent remember an object it can no longer see? In Atari Pong the built-in opponent tracks
the ball, so its paddle is a known shortcut for the ball's position. Without changing the game, we hide the ball
in the agent's half of the court (a *fog*), the opponent's paddle (a *mask*), or both. We train three agents with
PPO, a frame-stacking CNN, a CNN-LSTM and an LSTM fed only through spatial attention, either from scratch on a
view or with a curriculum (first the clean view, then the occluded one), with three seeds each: 63 models. We
then test what each trained agent uses by probing its state and by intervening on its input, memory and attention.

![The four views of one game](results/figures/views.png)

*The four views. The game is the same in all four; only the frame given to the agent changes. The line traces
one flight of the ball: solid where the agent sees it, dashed where it does not.*

## Main findings

- **Hiding the ball is not enough.** Under fog, every agent needs the opponent's paddle, whatever its
  architecture: all 18 models lose nearly every point when it is erased.
- **Hiding both makes the recurrent agents depend on memory.** Wiping the LSTM's memory as the ball disappears
  costs little under fog and most hits when the paddle is hidden too.
- **Attention can be the way into memory.** In two of the four attention models that win the hardest view
  (Fog+Mask), blocking attention to the visible ball is nearly as harmful as erasing it.
- **Winning does not prove memory.** The memoryless CNN also wins the hardest view, while hitting most balls it
  never sees in flight. The regularity of the rallies is the likely reason (not tested by making the rallies
  irregular).

An architecture tells what an agent can use, not what it does use.

![Probes and memory wipes](results/figures/memory.png)

*On Fog+Mask the hidden ball is stored, and used. (a) A linear probe decodes the hidden ball's height from the
state of the LSTM and of the curriculum attention models far better than from an untrained twin of the same
network fed the same frames; on Fog the twins do as well, because the ball can be read from the opponent's paddle.
(b) Share of balls returned when the memory is wiped at different moments of a flight.*

![Shifting the opponent's paddle](results/figures/shortcut.png)

*The shortcut. Drawing the opponent's paddle 4 or 8 pixels away from its true position (the ball untouched)
takes the hit rate of the models trained on Fog from 0.86-1.00 to 0.01-0.46 at the worst shift (b; scratch models
shown). With the ball in full view (a), the same shift already costs the LSTM and attention agents part of their
hit rate, by an amount that varies with the seed, while the CNN is unaffected.*

## Repository layout

```text
src/pong_rl/                  the Python package (installed by uv sync)
  envs.py, wrappers.py          data: the Pong environment (Atari preprocessing) and the four views (occlusion wrappers)
  models.py                     models: the three agents, by --arch name: cnn, lstm, attn_lstm_wide (the attention agent)
  rollouts.py, ppo.py           training: fixed-length rollouts with advantages, PPO update (recurrent sequences replayed)
  train.py                      training: one run, the `pong-rl` command
  evaluate.py, metrics.py       evaluation: the frozen evaluation protocol, the `pong-eval` command; episode records
  analysis/                     analysis tools: object positions and frame edits, game snapshots, an instrumented
                                player that accepts interventions, recordings, a resumable parallel batch runner
run_all.sh                    training: every model of the paper
scripts/
  evaluate_sweep.py             evaluation: every model on every view, 30 games each
  record_rollouts.py, probe_memory.py, random_control.py, memory_interventions.py, view_interventions.py,
  enemy_shift.py, commit_hold.py, attention_maps.py, attention_block.py, rally_regularity.py,
  learning_curves.py, fog_exposure.py
                                analyses: one script per experiment (each docstring says what it does and writes)
  run_analyses.sh               every evaluation and analysis, in dependency order
  paper_figures/                figures, tables and quoted numbers of the paper, drawn from results/ (make_all.py)
results/                      result files, figures and tables of the paper (see results/README.md)
paper/                        LaTeX sources and the compiled paper (main.pdf)
tests/                        unit tests (pytest)
```

[`results/README.md`](results/README.md) describes every result file, its fields and the script that writes it.

### Terms: paper and code

| in the paper | in the code |
|---|---|
| the opponent's paddle | `enemy` (`--mask-enemy`, `EnemyMaskWrapper`, `enemy_shift.py`, `enemy_y`) |
| hit rate (share of incoming balls returned) | `return_rate` |
| CNN, LSTM, Attn (the attention agent) | `--arch` `cnn`, `lstm`, `attn_lstm_wide` |
| Clean, Mask, Fog, Fog+Mask | views `clean`, `mask`, `fog`, `fog_mask` |
| curriculum | `finetune` run folders (`checkpoints/finetune/<arch>/clean_10.0M_to_<view>/`, `kind: finetune`) |
| the 15M curriculum control (Table 6) | run tag `ft15M` (`clean_10.0M_to_fog_mask__ft15M`) |
| untrained twin | the `random` input of the probes, made by `random_control.py` |
| memory wipe | `memory_interventions.py` (branches `wipe_before`, `wipe_entry`, `wipe_mid`) |
| paddle shift | `enemy_shift.py` |
| paddle hold; ball erased for one flight | `commit_hold.py` (branches `hold_stack`, `blind`) |
| attention block | `attention_block.py` (branches `block_ball`, `block_matched`) |

Docstrings and READMEs cite figures and tables by their number in [`paper/main.pdf`](paper/main.pdf)
(Figures 1-7, Tables 1-8).

## Setup

Requires [uv](https://docs.astral.sh/uv/), which also installs the right Python if needed:

```bash
git clone https://github.com/WindyITS/ppo_atari.git && cd ppo_atari
uv sync              # Python 3.13 (.python-version), the locked dependencies (uv.lock) and pytest
uv run pytest -q     # the unit tests
```

- The Atari game comes with the pinned `ale-py` (0.12.1), which ships the Pong ROM: there is no separate ROM
  download. The environment is `ALE/Pong-v5` without sticky actions, with gymnasium's standard Atari
  preprocessing (`src/pong_rl/envs.py`).
- Training uses a CUDA GPU when PyTorch finds one, else Apple's MPS, else the CPU. Evaluation and every analysis
  run on the CPU.
- `run_all.sh` needs bash 4.3 or newer (macOS ships 3.2: `brew install bash`, then run it with that bash); the
  script checks and says so. Building the paper needs a LaTeX distribution with `latexmk`.

## Reproducing the paper

The trained models (`checkpoints/`), the training logs (`logs/`) and the raw game recordings
(`results/analysis/rollouts/`) are **not in the repository**: they are too large for git and are regenerated by the
code. The repository holds every result file the paper reads, in `results/`.

### 1. Figures, tables and the PDF from the shipped results (under a minute, no GPU)

```bash
uv run python scripts/paper_figures/make_all.py              # results/figures/*.pdf/.png, results/tables/*.tex
cd paper && latexmk -pdf -interaction=nonstopmode main.tex   # paper/main.pdf
```

`make_all.py` redraws every figure and table from `results/evaluations/` and `results/analysis/` and prints the
numbers the text quotes but no figure or table shows. On the shipped files it reproduces the tracked figures and
tables exactly. The paper includes them from `results/`.

### 2. The analyses, from trained models

```bash
DRY_RUN=1 bash scripts/run_analyses.sh   # print the commands
bash scripts/run_analyses.sh             # run them (CPU only; WORKERS=4 processes per step by default)
uv run python scripts/paper_figures/make_all.py
```

This needs the checkpoints written by step 3 under `checkpoints/` (the final models, plus the milestones of the
CNN and LSTM Fog+Mask runs and of the control runs for Table 6) and the training logs under `logs/` (for Figure 7).
It runs, in order: the frozen evaluation, the recordings of the evaluation games, the untrained twins, the probes,
the memory wipes, the paddle and ball edits, the paddle hold, the attention analyses, the rally regularity, the
learning curves and the fog exposure (`STEPS="probes wipes"` selects steps). Every script appends to its output
and skips the models already in it, so an interrupted run resumes; to recompute results that `results/` already
holds, move `results/evaluations/` and `results/analysis/` out of the way first.

### 3. Training every model

```bash
DRY_RUN=1 bash run_all.sh   # list the runs
bash run_all.sh             # train them (MAX_PARALLEL=6 runs at a time by default)
```

Three stages, each run with the paper's settings (the `pong-rl` defaults) and seeds 1-3:

| stage | runs | what each run does | checkpoint folder |
|---|---|---|---|
| scratch | 36 = 3 agents x 4 views x 3 seeds | 15M steps from random weights | `checkpoints/scratch/<arch>/<view>/seed_<n>/` |
| curriculum | 27 = 3 agents x 3 occluded views x 3 seeds | the clean scratch model at 10M steps, then 5M steps on the view | `checkpoints/finetune/<arch>/clean_10.0M_to_<view>/seed_<n>/` |
| controls | 6 = CNN and LSTM x 3 seeds | the same start, then 15M steps on Fog+Mask (appendix, Table 6) | `checkpoints/finetune/<arch>/clean_10.0M_to_fog_mask__ft15M/seed_<n>/` |

The 63 models of the paper are the `final.pt` of the scratch and curriculum runs. Each run also saves milestone
checkpoints (`step_*.pt`) and logs to `logs/<same folder>/`. Rerunning the script skips finished runs and resumes
interrupted ones from their newest milestone (`STAGES`, `ARCHS` and `SEEDS` select a subset).

## Where each figure and table comes from

Drawing scripts are in `scripts/paper_figures/`, result files in `results/`, experiment scripts in `scripts/`.
Tables 1 and 2 (the views, the interventions) are written in LaTeX and use no data.

| in the paper | drawn by | reads | written by |
|---|---|---|---|
| Fig. 1, the four views | `fig_views.py` | nothing: runs the game and the view wrappers | |
| Fig. 2, the three agents | `fig_agents.py` | nothing: instantiates the models | |
| Fig. 3, paddle shift | `fig_shortcut.py` | `analysis/enemy_shift.jsonl` | `enemy_shift.py` |
| Fig. 4, probes and memory wipes | `fig_memory.py` | `analysis/probes.jsonl`, `analysis/interventions/`, `evaluations/sweep_stochastic.jsonl` | `record_rollouts.py`, `random_control.py`, `probe_memory.py`, `memory_interventions.py`, `evaluate_sweep.py` |
| Fig. 5, attention on Fog+Mask | `fig_attention.py` | `analysis/attention_strip.npz`, `analysis/attention_maps_attn_lstm_wide.json`, `evaluations/sweep_stochastic.jsonl` | `attention_maps.py strip`, `attention_maps.py summary` |
| Fig. 6, the CNN without the ball | `fig_cnn_blind.py` | `analysis/commit_hold.jsonl`, `analysis/rally_regularity.json`, `evaluations/sweep_stochastic.jsonl` | `commit_hold.py`, `rally_regularity.py` |
| Fig. 7, learning Fog+Mask (appendix) | `fig_learning.py` | `analysis/learning_curves.json` | `learning_curves.py` (from `logs/`) |
| Table 3, returns | `table_returns.py` | `evaluations/sweep_stochastic.jsonl` | `evaluate_sweep.py` |
| Table 4, whole games with an edited frame | `table_interventions.py` | `analysis/view_interventions.jsonl` | `view_interventions.py` |
| Table 5, three interventions per seed | `table_fog_memory.py` | `analysis/interventions/`, `analysis/commit_hold.jsonl` | `memory_interventions.py`, `commit_hold.py` |
| Table 6, curriculum with the full budget (appendix) | `table_returns.py` | `evaluations/sweep_stochastic.jsonl`, `evaluations/controls_stochastic.jsonl` | `evaluate_sweep.py --set milestones`, `--set controls` |
| Table 7, probes and wipes per model (appendix) | `table_memory.py` | as Fig. 4 | as Fig. 4 |
| Table 8, the attention agent per model (appendix) | `table_attention.py` | `analysis/attention_maps_attn_lstm_wide.json`, `analysis/attention_block_controls.jsonl`, `evaluations/sweep_stochastic.jsonl` | `attention_maps.py summary`, `attention_block.py` |
| numbers quoted in the text | `numbers_text.py`, `numbers_fog_exposure.py` | the files above, `analysis/fog_exposure.jsonl` | `fog_exposure.py` |

Figures are written to `results/figures/<name>.pdf` (included by LaTeX) and `.png`, tables to
`results/tables/<name>.tex`.

## Training or evaluating one model by hand

```bash
# LSTM agent from scratch on Fog+Mask, seed 1 (15M steps) -> checkpoints/scratch/lstm/fog_mask/seed_1/
uv run pong-rl --arch lstm --use-fog --mask-enemy --seed 1

# Curriculum: the attention agent's clean model at 10M steps, then 5M steps on Fog+Mask
#   -> checkpoints/finetune/attn_lstm_wide/clean_10.0M_to_fog_mask/seed_1/
uv run pong-rl --arch attn_lstm_wide --use-fog --mask-enemy --seed 1 \
    --init-from checkpoints/scratch/attn_lstm_wide/clean/seed_1/step_10.0M.pt

# Frozen evaluation: 30 games from game seed 10000 on the model's training view (the paper's protocol);
# prints a JSON report (--output <file> also saves it)
uv run pong-eval checkpoints/scratch/lstm/fog_mask/seed_1/final.pt
```

`uv run pong-rl --help` and `uv run pong-eval --help` list every option; `--view` evaluates a model on another
view. Each analysis script accepts a subset of models (for example
`uv run python scripts/record_rollouts.py --runs scratch/lstm/fog_mask/seed_1`); see `--help` and its docstring.
