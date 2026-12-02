#!/usr/bin/env bash
# Campaign C005, cp_convergence_pilot: cross-entropy from scratch for 300 epochs (per-step MLP, 1-layer Transformer,
# linear probe), then 150-epoch fine-tunes of the MLP and the Transformer from their last-epoch checkpoints
# (set-size loss with the learned threshold, with the in-batch quantile, and cross-entropy alone), then the report.
# Needs a GPU allocation (Slurm job; cards come from the allocation, or from GPUS).
#
#   bash scripts/experiments/c005_conformal_training_to_convergence/cp_convergence_pilot/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c005_conformal_training_to_convergence/cp_convergence_pilot/script.sh      # rehearsal on the smoke traces
#   GPUS="0 1" PROCS_PER_GPU=3 bash scripts/experiments/c005_conformal_training_to_convergence/cp_convergence_pilot/script.sh
#   bash scripts/experiments/c005_conformal_training_to_convergence/cp_convergence_pilot/status.sh              # progress
#
# Several processes per card: when the cards are in Exclusive_Process mode (node02 A100, node06 H100), with PROCS_PER_GPU > 1 the script
# starts a CUDA MPS daemon for the job (pipe directory under the node-local /tmp) and stops it on exit.
# Rerunning is safe: finished stages are skipped via their marker, and finished training runs are skipped.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

NAME=cp_convergence_pilot
CAMPAIGN=c005_conformal_training_to_convergence
SMOKE=${SMOKE:-0}
PROCS_PER_GPU=${PROCS_PER_GPU:-1}
MIN_FREE_MIB=8000
OUT=assets/experiments/$CAMPAIGN/$NAME
SMOKE_FLAG=()
if [[ "$SMOKE" == 1 ]]; then
  OUT=$OUT/smoke
  SMOKE_FLAG=(--smoke)
fi
mkdir -p "$OUT/logs"

MPS_DIR=""
cleanup() {
  local rc=$?
  if [[ -n "$MPS_DIR" ]]; then
    echo quit | CUDA_MPS_PIPE_DIRECTORY="$MPS_DIR/pipe" nvidia-cuda-mps-control || true
  fi
  if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi
}
rm -f "$OUT/.failed" "$OUT/.done"
trap cleanup EXIT

export UV_NO_SYNC=1   # never sync: a sync reinstalls flash-attn, and parallel processes must not each touch the environment
uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml
stage_arms() { uv run python -c "import yaml; print(','.join(yaml.safe_load(open('$CONFIG'))['params']['stages']['$1']))"; }

if [[ "${GPUS:-}" == cpu ]]; then
  GPU_IDS=("")                       # GPUS=cpu hides every card
elif [[ -n "${GPUS:-}" ]]; then
  read -r -a GPU_IDS <<< "$GPUS"
else
  mapfile -t GPU_IDS < <(
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
      | awk -F', ' -v m="$MIN_FREE_MIB" '$2 >= m {print $1}'
  )
fi
if [[ ${#GPU_IDS[@]} -eq 0 ]]; then echo "no GPU with >= ${MIN_FREE_MIB} MiB free" >&2; exit 1; fi
NUM_SHARDS=$(( ${#GPU_IDS[@]} * PROCS_PER_GPU ))
echo "using GPUs: ${GPU_IDS[*]} -> ${NUM_SHARDS} processes  smoke=$SMOKE"

if [[ "$PROCS_PER_GPU" -gt 1 && "${GPUS:-}" != cpu ]] && nvidia-smi --query-gpu=compute_mode --format=csv,noheader | grep -q Exclusive; then
  MPS_DIR=$(mktemp -d /tmp/mps_${USER}_XXXXXX)
  mkdir -p "$MPS_DIR/pipe" "$MPS_DIR/log"
  export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
  nvidia-cuda-mps-control -d
  echo "started CUDA MPS ($MPS_DIR) for $PROCS_PER_GPU processes per card"
fi

# Train one shard per process, the runs of the given arms dealt over the shards; finished runs are skipped.
train_stage() {
  local stage=$1 arms=$2 pids=() shard=0 fail=0
  for gpu in "${GPU_IDS[@]}"; do
    for _ in $(seq "$PROCS_PER_GPU"); do
      CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 uv run python -m src.utils.cp_runs run \
        --config "$CONFIG" --out "$OUT" --arm "$arms" --stage sweep --shard "$shard" --num-shards "$NUM_SHARDS" "${SMOKE_FLAG[@]}" \
        > "$OUT/logs/${stage}_shard${shard}.log" 2>&1 &
      pids+=($!)
      shard=$((shard + 1))
    done
  done
  for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
  if [[ "$fail" -ne 0 ]]; then echo "a $stage process failed; check $OUT/logs/" >&2; exit 1; fi
  uv run python -m src.utils.cp_runs select --config "$CONFIG" --out "$OUT" --arm "$arms" "${SMOKE_FLAG[@]}" | tee "$OUT/logs/select_${stage}.log"
  # every arm: one finished run with its best and last logits and its last-epoch checkpoint
  local n_arms found
  n_arms=$(tr ',' '\n' <<< "$arms" | wc -l)
  found=0
  for arm in ${arms//,/ }; do
    for f in "$OUT/$arm"/sweep/*.json; do
      stem=${f%.json}
      [[ -s "$stem.npz" && -s "$stem.last.npz" && -s "$stem.last.pt" && -s "$OUT/$arm/best.json" ]] && found=$((found + 1))
    done
  done
  [[ "$found" -eq "$n_arms" ]] || { echo "$stage: expected $n_arms complete runs, found $found" >&2; exit 1; }
}

# ------------------------------- stage 1: cross-entropy from scratch
if [[ -f "$OUT/.ce.done" ]]; then echo "ce: already done, skipping"; else
  train_stage ce "$(stage_arms ce)"
  touch "$OUT/.ce.done"
fi

# ------------------------------- stage 2: fine-tunes from the last-epoch checkpoints of stage 1
if [[ -f "$OUT/.finetune.done" ]]; then echo "finetune: already done, skipping"; else
  train_stage finetune "$(stage_arms finetune)"
  touch "$OUT/.finetune.done"
fi

# ------------------------------- stage 3: report (CPU)
uv run python -m src.experiments.$CAMPAIGN.$NAME.report --config "$CONFIG" --out "$OUT" "${SMOKE_FLAG[@]}" > "$OUT/logs/report.log" 2>&1
n_runs=$(uv run python -c "import json; print(sum(len(v) for v in json.load(open('$OUT/results.json')).values()))")
[[ "$n_runs" -eq 9 ]] || { echo "report: expected 9 runs in results.json, found $n_runs" >&2; exit 1; }
touch "$OUT/.report.done"

touch "$OUT/.done"
echo "done -> $OUT/results.md"
