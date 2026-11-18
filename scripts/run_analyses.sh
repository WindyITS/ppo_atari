#!/usr/bin/env bash
# Runs the whole analysis pipeline of the paper on the trained models, in dependency order, with each script's
# default settings. Run it from the repository root after run_all.sh (it reads checkpoints/ and logs/); every
# result file goes to results/ (raw game recordings to results/analysis/rollouts/, kept out of git). Needs uv;
# runs on CPU only, WORKERS processes per step.
#
# Steps, in order (script -> what it writes under results/ -> where the paper uses it):
#   evaluation  evaluate_sweep.py --set final and --set milestones -> evaluations/sweep_stochastic.jsonl;
#               --set controls -> evaluations/controls_stochastic.jsonl -> Table returns, Table controls, every
#               return quoted
#   recordings  record_rollouts.py -> analysis/rollouts/<run>__final.npz + .json -> input of the next steps
#   twins       random_control.py -> analysis/rollouts/<run>__final.random.npz (log: analysis/rollouts/
#               random_control.jsonl) -> the probes' untrained twins
#   probes      probe_memory.py -> analysis/probes.jsonl -> Figure memory (a), Table memory
#   wipes       memory_interventions.py -> analysis/interventions/<run>__final.json
#               -> Figure memory (b), Table memory, Table fog_memory (top)
#   paddle      view_interventions.py -> analysis/view_interventions.jsonl -> Table interventions
#               enemy_shift.py -> analysis/enemy_shift.jsonl -> Figure shortcut
#   hold        commit_hold.py -> analysis/commit_hold.jsonl -> Table fog_memory (middle, bottom), Figure cnn_blind (a)
#   attention   attention_maps.py summary -> analysis/attention_maps_attn_lstm_wide.json -> Figure attention (b),
#               Table attention; attention_maps.py strip -> analysis/attention_strip.npz -> Figure attention (a);
#               attention_block.py -> analysis/attention_block_controls.jsonl -> Table attention
#   rallies     rally_regularity.py -> analysis/rally_regularity.json -> Figure cnn_blind (b)
#   learning    learning_curves.py -> analysis/learning_curves.json -> Figure learning
#   fog         fog_exposure.py -> evaluations/fog_exposure.jsonl -> Sec. 3.1 (the ball hidden for about 14 steps)
#
# Usage:
#   bash scripts/run_analyses.sh                      # every step
#   STEPS="probes wipes" bash scripts/run_analyses.sh # some steps only (their inputs must exist)
#   WORKERS=8 bash scripts/run_analyses.sh            # 8 CPU processes per step (default 4)
#   DRY_RUN=1 bash scripts/run_analyses.sh            # print the commands without running them
# Rerunning resumes: every script skips the models or recordings already in its output, the cheap summaries
# (rallies, learning, the attention summary and strip) are recomputed from their inputs, and the fog step is
# skipped once its file exists. The figures and tables are then drawn by scripts/paper_figures/.

set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
WORKERS="${WORKERS:-4}"
DRY_RUN="${DRY_RUN:-0}"
ALL_STEPS="evaluation recordings twins probes wipes paddle hold attention rallies learning fog"
read -r -a STEPS <<< "${STEPS:-${ALL_STEPS}}"

for step in "${STEPS[@]}"; do
  if [[ " ${ALL_STEPS} " != *" ${step} "* ]]; then
    echo "Unknown step '${step}' (choose from: ${ALL_STEPS})" >&2
    exit 2
  fi
done

selected() {  # selected <step>: true if the step was asked for
  [[ " ${STEPS[*]} " == *" $1 "* ]]
}

run() {  # run <script> <arguments...>: one analysis script with uv, or only its command line in a dry run
  if [[ "${DRY_RUN}" == 1 ]]; then
    echo "uv run python scripts/$*"
  else
    echo "=== $(date '+%F %T') $*"
    uv run python "scripts/$@"
  fi
}

# Frozen evaluation: every final model on every view, then the Fog+Mask milestones of the CNN and the LSTM.
if selected evaluation; then
  run evaluate_sweep.py --workers "${WORKERS}"
  run evaluate_sweep.py --set milestones --workers "${WORKERS}"
  run evaluate_sweep.py --set controls --workers "${WORKERS}"
fi

# The 30 evaluation games of every final model, with its internal state, then the same games fed to an
# untrained twin of each model, then the linear probes of the hidden ball's height on both.
if selected recordings; then run record_rollouts.py --workers "${WORKERS}"; fi
if selected twins; then run random_control.py --workers "${WORKERS}"; fi
if selected probes; then run probe_memory.py --workers "${WORKERS}"; fi

# Interventions on replayed flights and whole games.
if selected wipes; then run memory_interventions.py --workers "${WORKERS}"; fi
if selected paddle; then
  run view_interventions.py --workers "${WORKERS}"
  run enemy_shift.py --workers "${WORKERS}"
fi
if selected hold; then run commit_hold.py --workers "${WORKERS}"; fi

# The attention agent: where it looks over a flight (from the recordings), one flight frame by frame, and the
# attention block (its memory probe is fit on the recordings).
if selected attention; then
  run attention_maps.py summary
  run attention_maps.py strip
  run attention_block.py --workers "${WORKERS}"
fi

# Summaries of the recordings and of the training logs.
if selected rallies; then run rally_regularity.py; fi
if selected learning; then run learning_curves.py; fi

# How long the fog hides the ball (rewrites its file as a whole, so it is not run again once done).
if selected fog; then
  if [[ -f results/evaluations/fog_exposure.jsonl ]]; then
    echo "Skipping fog_exposure.py: results/evaluations/fog_exposure.jsonl exists"
  else
    run fog_exposure.py --workers "${WORKERS}"
  fi
fi

if [[ "${DRY_RUN}" != 1 ]]; then echo "=== $(date '+%F %T') analyses done; results are in ./results/"; fi
