#!/usr/bin/env bash
# Run from a training environment with the matching torch and vLLM versions.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# < 3 )); then
  echo "Usage: $0 {cipo|search_r1|test} MODEL_DIR NEW_OUTPUT_DIR [global_step_N] [Hydra overrides...]" >&2
  exit 2
fi
mode=$1
model=$(realpath -e -- "$2")
export CIPO_ROOT="$PWD"
export CIPO_RUN_DIR="$(realpath -m -- "$3")"
export CIPO_EXPERIMENT_NAME="$(basename "$CIPO_RUN_DIR")"
shift 3
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export CIPO_PROMPT_DATE=2026-11-02 PET_NODE_RANK=0 RAY_ADDRESS=local
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0
export HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
unset VLLM_USE_V1 VLLM_ATTENTION_BACKEND

remove_padding=$(python - "$model/config.json" <<'PY'
import json, sys
with open(sys.argv[1]) as config:
    model_type = json.load(config)["model_type"]
print({"qwen2": "true", "qwen3_5": "false"}[model_type])
PY
)
args=("actor_rollout_ref.model.path=$model"
      "actor_rollout_ref.model.use_remove_padding=$remove_padding"
      "hydra.run.dir=$CIPO_RUN_DIR/hydra")
case "$mode" in
  cipo)
    args+=(algorithm.reward_mode=cipo algorithm.info_gain_norm_mode=separate
           +algorithm.cipo_advantage_mode=bounded_local
           "+algorithm.cipo_success_scale=${CIPO_LAMBDA:-0.3}"
           +algorithm.cipo_calibration_min_count=2 +algorithm.cipo_calibration_std_floor=0.05)
    ;;
  search_r1) args+=(algorithm.reward_mode=search_r1) ;;
  test)
    # Evaluation uses the shared outcome scorer. Greedy decoding is the default.
    args+=(algorithm.reward_mode=search_r1 +trainer.val_only=true
           "data.val_files=$CIPO_ROOT/data/test.parquet")
    if [[ $# -gt 0 && "$1" != -* && "$1" != *=* ]]; then
      checkpoint=$(realpath -e -- "$1")
      [[ "$checkpoint" =~ /global_step_[0-9]+$ && -d "$checkpoint/actor" ]] ||
        { echo "Expected a global_step_N directory containing actor/" >&2; exit 2; }
      args+=(trainer.resume_mode=resume_path "trainer.resume_from_path=$checkpoint")
      shift
    fi
    ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
mkdir -p -- "$(dirname "$CIPO_RUN_DIR")"
mkdir -- "$CIPO_RUN_DIR"
mkdir -- "$CIPO_RUN_DIR/validation"
cd "$CIPO_RUN_DIR"
python -u -m verl.trainer.main_ppo --config-name search_comparison "${args[@]}" "$@" 2>&1 | tee run.log
