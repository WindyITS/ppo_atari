# Results

Everything the paper (`paper/main.tex`) shows comes from this folder: the result files of the experiments
(`evaluations/`, `analysis/`), and the figures and tables drawn from them (`figures/`, `tables/`), which the paper
includes directly.

To redraw every figure and table from the result files (no GPU, no checkpoints; under a minute):

```bash
uv run python scripts/paper_figures/make_all.py
```

It also prints the few numbers that the text quotes but no table or figure shows exactly
(`numbers_text.py`, `numbers_fog_exposure.py`). Each script in `scripts/paper_figures/` can also be run alone.

## Layout

```
results/
  evaluations/   frozen evaluations: 30 games per model and view
  analysis/      probes, interventions and other analyses of the trained models
  figures/       the paper's figures: <name>.pdf (included by LaTeX) and <name>.png (for viewing)
  tables/        the paper's tables: <name>.tex (LaTeX tabulars, \input by the paper)
```

## Models and naming

The paper has 63 models: 3 agents (`arch`: `cnn`, `lstm`, `attn_lstm_wide`, called CNN, LSTM and Attn in the
paper) x 3 seeds x 7 recipes (scratch on Clean, Mask, Fog, Fog+Mask; curriculum on Mask, Fog, Fog+Mask). A model is
the final checkpoint (`final.pt`) of one run, and the rows of every file name it by its run folder:

- `scratch/<arch>/<view>/seed_<n>`: 15M steps on the view;
- `finetune/<arch>/clean_10.0M_to_<view>/seed_<n>`: the curriculum, the clean model at 10M steps then 5M on the view;
- `finetune/<arch>/clean_10.0M_to_fog_mask__ft15M/seed_<n>`: the control with 15M steps on Fog+Mask (CNN and LSTM,
  Table 6 only).

Views: `clean`, `mask` (opponent's paddle hidden), `fog` (ball hidden in the agent's half), `fog_mask` (both).

## Figures and tables

| file | in the paper | drawn by `scripts/paper_figures/` | from |
|---|---|---|---|
| `figures/views` | Fig. 1, the four views | `fig_views.py` | the game itself (ALE) |
| `figures/agents` | Fig. 2, the three agents | `fig_agents.py` | the model code (`src/pong_rl/models.py`) |
| `figures/shortcut` | Fig. 3, opponent's paddle shifted | `fig_shortcut.py` | `enemy_shift.jsonl` |
| `figures/memory` | Fig. 4, probes and memory wipes | `fig_memory.py` | `probes.jsonl`, `interventions/`, `sweep_stochastic.jsonl` |
| `figures/attention` | Fig. 5, attention on Fog+Mask | `fig_attention.py` | `attention_strip.npz`, `attention_maps_attn_lstm_wide.json`, `sweep_stochastic.jsonl` |
| `figures/cnn_blind` | Fig. 6, ball erased, rally regularity | `fig_cnn_blind.py` | `commit_hold.jsonl`, `rally_regularity.json`, `sweep_stochastic.jsonl` |
| `figures/learning` | Fig. 7, training return on Fog+Mask | `fig_learning.py` | `learning_curves.json` |
| `tables/table_returns.tex` | Table 3, return on the training view | `table_returns.py` | `sweep_stochastic.jsonl` |
| `tables/table_interventions.tex` | Table 4, whole games with an edited frame | `table_interventions.py` | `view_interventions.jsonl` |
| `tables/table_fog_memory.tex` | Table 5, three interventions per seed | `table_fog_memory.py` | `interventions/`, `commit_hold.jsonl` |
| `tables/table_controls.tex` | Table 6, the curriculum with the full budget | `table_returns.py` | `sweep_stochastic.jsonl`, `controls_stochastic.jsonl` |
| `tables/table_memory.tex` | Table 7, probes and wipes per model | `table_memory.py` | `probes.jsonl`, `interventions/`, `sweep_stochastic.jsonl` |
| `tables/table_attention.tex` | Table 8, the attention agent per model | `table_attention.py` | `attention_maps_attn_lstm_wide.json`, `attention_block_controls.jsonl`, `sweep_stochastic.jsonl` |

Figure and table numbers are those of the current build of the paper.

## Result files

Written by the experiment scripts in `scripts/` with their default settings (all run by `scripts/run_analyses.sh`
after training); paths below are relative to `results/`.

| file | what it holds | written by |
|---|---|---|
| `evaluations/sweep_stochastic.jsonl` | one row per checkpoint and evaluation view: 30 games (game seeds 10000-10029, stochastic policy), per-game returns (`episodes`) and their summary. The 63 models on all four views (`--set final`; the paper reads each model on its training view), and the CNN and LSTM Fog+Mask checkpoints after 0-5M steps on Fog+Mask, scratch and curriculum (`--set milestones`, Table 6) | `evaluate_sweep.py` |
| `evaluations/controls_stochastic.jsonl` | the same for the checkpoints of the 15M curriculum control, and the CNN and LSTM Fog+Mask scratch runs at 7.5M and 10M steps (`--set controls`, Table 6) | `evaluate_sweep.py --set controls` |
| `analysis/probes.jsonl` | one row per model: linear probes of the ball's height on its recorded 30 evaluation games, from its state (`probes.now.memory`; for the LSTM also `frame`, the encoder's features before the LSTM) and from its untrained twin (`probes.now.random`; the models with a twin: CNN and LSTM on Fog and Fog+Mask, and every attention model) | `probe_memory.py`, after `random_control.py` |
| `analysis/interventions/<run>__final.json` | memory wipes: 600 replayed flights per model under each branch (`totals`) | `memory_interventions.py` |
| `analysis/view_interventions.jsonl` | whole games (30) with the opponent's paddle mirrored or erased, or the ball erased, in every frame | `view_interventions.py` |
| `analysis/enemy_shift.jsonl` | 200 replayed flights per model with the opponent's paddle shifted by -8..+8 px | `enemy_shift.py` |
| `analysis/commit_hold.jsonl` | 200 replayed flights per model: paddle held still, or the ball erased for the whole flight | `commit_hold.py` |
| `analysis/attention_maps_attn_lstm_wide.json` | attention of every head of the Attn models on the ball and the opponent's paddle, aligned on fog entry | `attention_maps.py summary` |
| `analysis/attention_strip.npz` | the frames and attention of one flight of one Attn model (Fig. 5a) | `attention_maps.py strip` |
| `analysis/attention_block_controls.jsonl` | Attn models on Fog+Mask, 200 replayed flights: attention to the ball blocked, a matched block elsewhere, the ball erased | `attention_block.py` |
| `analysis/rally_regularity.json` | per recording: how regular the arrival height of the ball is | `rally_regularity.py` |
| `analysis/learning_curves.json` | training return per 0.5M steps of every run, read from the training logs | `learning_curves.py` |
| `analysis/fog_exposure.jsonl` | CNN and LSTM scratch models on Fog and Fog+Mask, 30 games each: every stretch of consecutive steps in which the fog hides the ball (`games[].runs`) and a summary per model | `fog_exposure.py` |

### What differs from a fresh run

The files here are copies of the experiments' outputs, reduced to what the paper reads. Every other field is
as the current scripts write it:

- Rows of checkpoints that the paper does not use were removed: every file holds the rows its script writes by
  default.
- `analysis/interventions/*.json`: the per-flight log (field `events`) was removed; `totals` (what every script
  reads) is unchanged.
- `analysis/enemy_shift.jsonl`: the per-flight log (field `event_list`) was removed; the rates per shift
  (`return_rate`) and the summary fields are unchanged.
- `analysis/fog_exposure.jsonl`: the per-step positions of ball and paddles (field `games[].steps`) were removed;
  the hidden stretches (`games[].runs`) and the summary are unchanged, and
  `scripts/paper_figures/numbers_fog_exposure.py` recomputes from them the number quoted in the paper (an incoming
  ball is hidden for a median of 14 steps, interquartile range 13-14).
- A few fields that only earlier versions of the scripts wrote were removed; no figure, table or quoted number
  reads them.
- Checkpoint paths (`checkpoint`, `init_from.path`) are relative to the repository root (`checkpoints/...`), as
  the code stores every path inside the working directory.

A rerun of the experiment scripts writes the removed per-flight and per-step fields again.

### Platforms

The shipped numbers were produced on a Linux machine. A rerun on another platform reproduces the evaluations and
the interventions exactly (seeded games and actions); the linear probes can differ by floating-point noise
(probe R^2 by up to about 0.002), so a two-decimal table cell can change in its last digit.

## Not in the repository

Too large for git, and regenerated by the code:

- `checkpoints/` (the trained models) and `logs/` (training logs): `bash run_all.sh` trains the 63 models and the
  controls with the paper's settings.
- `results/analysis/rollouts/` (raw recordings of the evaluation games, with states and attention, read by the
  probes, the attention analyses and the rally regularity; also the untrained twins' states,
  `<name>.random.npz`, and their log `random_control.jsonl`): written by `scripts/record_rollouts.py` and
  `scripts/random_control.py`; `scripts/run_analyses.sh` runs them and every other experiment script above on the
  checkpoints, and writes the files of this folder.
