#!/usr/bin/env bash
# Trains every model of the paper with the paper's settings (pong-rl defaults). Run from the repository root;
# needs bash >= 4.3 (for `wait -n`) and uv.
#   scratch     3 agents x 4 views x 3 seeds = 36 runs: 15M steps from random weights
#               -> checkpoints/scratch/<arch>/<view>/seed_<n>/
#   curriculum  3 agents x {mask, fog, fog_mask} x 3 seeds = 27 runs: the clean scratch run's step_10.0M.pt
#               trained 5M more steps on the view (up to 15M; fresh Adam, learning rate annealed over the 5M)
#               -> checkpoints/finetune/<arch>/clean_10.0M_to_<view>/seed_<n>/
#   controls    cnn and lstm x 3 seeds = 6 runs: the same curriculum on fog_mask with a 15M-step budget
#               (up to 25M), "curric. 15M" in the appendix
#               -> checkpoints/finetune/<arch>/clean_10.0M_to_fog_mask__ft15M/seed_<n>/
# The 63 models of the paper are the scratch and curriculum runs' final.pt. Each stage finishes before the next
# starts, since the curriculum and the controls start from the clean scratch runs.
# Every run logs to logs/<its checkpoint folder>/: train.log (console) and the episodes_*.jsonl and
# updates_*.jsonl written by training.
#
# Usage:
#   bash run_all.sh                          # all three stages
#   STAGES=scratch bash run_all.sh           # some stages only (scratch, curriculum, controls)
#   ARCHS=lstm SEEDS="1" bash run_all.sh     # a subset of agents and seeds
#   MAX_PARALLEL=4 bash run_all.sh           # at most 4 runs at a time (default 6)
#   DRY_RUN=1 bash run_all.sh                # list the runs without starting them
# Rerunning the script skips finished runs (final.pt exists) and resumes interrupted ones from their newest
# readable milestone with pong-rl --resume (same folder, same learning-rate schedule). Training refuses to
# start in a folder that already holds final.pt, so a finished run is never overwritten.

if [[ -z "${BASH_VERSINFO:-}" || "${BASH_VERSINFO[0]}" -lt 4 ||
      ( "${BASH_VERSINFO[0]}" -eq 4 && "${BASH_VERSINFO[1]}" -lt 3 ) ]]; then
  echo "run_all.sh needs bash >= 4.3, this is ${BASH_VERSION:-not bash} (on macOS: brew install bash," \
       "then run it with that bash, e.g. /opt/homebrew/bin/bash run_all.sh)" >&2
  exit 2
fi

set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # a GPU memory allocator that fragments less
# --replay-checkpoint-threshold, as in the paper's runs: the attention agent recomputes the activations of its
# PPO replay in the backward pass (0) to fit in GPU memory; the CNN and LSTM keep them up to 2048 padded steps
# (the default). It changes memory use and speed only, not the result (the CNN has no replay: no effect).
declare -A REPLAY_THRESHOLD=([cnn]=2048 [lstm]=2048 [attn_lstm_wide]=0)

read -r -a ARCHS <<< "${ARCHS:-cnn lstm attn_lstm_wide}"
read -r -a SEEDS <<< "${SEEDS:-1 2 3}"
read -r -a STAGES <<< "${STAGES:-scratch curriculum controls}"
MAX_PARALLEL="${MAX_PARALLEL:-6}"
DRY_RUN="${DRY_RUN:-0}"
PARENT="step_10.0M.pt"  # the clean scratch milestone every curriculum and control run starts from

declare -A VIEW_FLAGS=([clean]="" [mask]="--mask-enemy" [fog]="--use-fog" [fog_mask]="--use-fog --mask-enemy")

for arch in "${ARCHS[@]}"; do
  if [[ -z "${REPLAY_THRESHOLD[${arch}]+set}" ]]; then
    echo "Unknown agent '${arch}' (use cnn, lstm and/or attn_lstm_wide)" >&2
    exit 2
  fi
done
for stage in "${STAGES[@]}"; do
  if [[ "${stage}" != scratch && "${stage}" != curriculum && "${stage}" != controls ]]; then
    echo "Unknown stage '${stage}' (use scratch, curriculum and/or controls)" >&2
    exit 2
  fi
done

pids=()
failed=0

loads() {  # loads <checkpoint>: true if torch can read it (a crash may leave a damaged file behind)
  uv run python -c "import sys, torch; torch.load(sys.argv[1], map_location='cpu', weights_only=True)" "$1" \
    > /dev/null 2>&1
}

launch() {  # launch <run folder> <pong-rl arguments...>
  local run="$1"
  shift
  local args=("$@")
  if [[ -f "checkpoints/${run}/final.pt" ]]; then
    echo "Skipping ${run} (finished)"
    return
  fi
  if [[ -e "checkpoints/${run}" ]]; then
    # Interrupted: continue from the newest milestone that loads.
    local latest="" candidate
    for candidate in $(ls -r "checkpoints/${run}"/step_*.pt 2> /dev/null || true); do
      if loads "${candidate}"; then latest="${candidate}"; break; fi
      echo "Unreadable ${candidate}; trying an earlier milestone" >&2
    done
    if [[ -z "${latest}" ]]; then
      echo "No milestone to resume ${run} from; inspect it by hand" >&2
      failed=$((failed + 1))
      return
    fi
    args=(--resume "${latest}")
  fi
  if [[ "${DRY_RUN}" == 1 ]]; then
    echo "Would run ${run}: pong-rl ${args[*]}"
    return
  fi
  while (( $(jobs -rp | wc -l) >= MAX_PARALLEL )); do
    wait -n || true  # only frees a slot; exit statuses are collected by finish_stage
  done
  mkdir -p "logs/${run}"
  echo "Starting ${run} at $(date '+%F %T')"
  echo "=== $(date '+%F %T'): pong-rl ${args[*]} ===" >> "logs/${run}/train.log"
  uv run pong-rl "${args[@]}" >> "logs/${run}/train.log" 2>&1 &
  pids+=($!)
}

needs_parent() {  # needs_parent <run folder> <parent checkpoint>: false (and counted) if the parent is missing
  if [[ "${DRY_RUN}" == 1 || -f "checkpoints/$1/final.pt" || -f "$2" ]]; then return 0; fi
  echo "Cannot start $1: its parent $2 is missing (run the scratch stage first)" >&2
  failed=$((failed + 1))
  return 1
}

finish_stage() {  # wait for every run of the stage and count the failures
  local pid
  for pid in "${pids[@]+"${pids[@]}"}"; do
    wait "${pid}" || failed=$((failed + 1))
  done
  pids=()
}

for stage in "${STAGES[@]}"; do
  echo "--- stage ${stage} ---"
  for seed in "${SEEDS[@]}"; do
    for arch in "${ARCHS[@]}"; do
      common=(--arch "${arch}" --seed "${seed}" --replay-checkpoint-threshold "${REPLAY_THRESHOLD[${arch}]}")
      parent="checkpoints/scratch/${arch}/clean/seed_${seed}/${PARENT}"
      case "${stage}" in
        scratch)
          for view in clean mask fog fog_mask; do
            # shellcheck disable=SC2086  # the view flags are meant to split into words
            launch "scratch/${arch}/${view}/seed_${seed}" "${common[@]}" ${VIEW_FLAGS[${view}]} \
              --total-timesteps 15000000
          done
          ;;
        curriculum)
          for view in mask fog fog_mask; do
            run="finetune/${arch}/clean_10.0M_to_${view}/seed_${seed}"
            needs_parent "${run}" "${parent}" || continue
            # shellcheck disable=SC2086
            launch "${run}" "${common[@]}" ${VIEW_FLAGS[${view}]} --init-from "${parent}" --total-timesteps 15000000
          done
          ;;
        controls)
          run="finetune/${arch}/clean_10.0M_to_fog_mask__ft15M/seed_${seed}"
          if [[ "${arch}" == cnn || "${arch}" == lstm ]] && needs_parent "${run}" "${parent}"; then
            launch "${run}" "${common[@]}" --use-fog --mask-enemy --init-from "${parent}" \
              --total-timesteps 25000000 --run-tag ft15M
          fi
          ;;
      esac
    done
  done
  finish_stage
done

if (( failed > 0 )); then
  echo "${failed} runs failed or could not start; see logs/<run>/train.log" >&2
  exit 1
fi
if [[ "${DRY_RUN}" == 1 ]]; then
  echo "Dry run: nothing was started"
else
  echo "All runs finished; checkpoints are in ./checkpoints/"
fi
