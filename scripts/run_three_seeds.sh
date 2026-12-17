#!/usr/bin/env bash
# One evaluation-only process loads the selected weights once for all three passes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# < 2 || $# > 3 )); then
  echo "Usage: $0 MODEL_DIR NEW_OUTPUT_DIR [global_step_N]" >&2
  exit 2
fi
model=$1
run=$2
checkpoint=()
if (( $# == 3 )); then
  path=$(realpath -e -- "$3")
  [[ "$path" =~ /global_step_[0-9]+$ && -d "$path/actor" ]] ||
    { echo "Expected a selected global_step_N directory containing actor/" >&2; exit 2; }
  checkpoint=("$path")
fi

bash scripts/run_search.sh test "$model" "$run" "${checkpoint[@]}" \
  '+trainer.eval_sampling_seeds=[42,43,44]' \
  actor_rollout_ref.rollout.val_kwargs.do_sample=true \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
  actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
  actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
  actor_rollout_ref.rollout.val_kwargs.n=1
python -m scripts.score_three_seeds "$run"
