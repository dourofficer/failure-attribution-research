#!/usr/bin/env bash
# Campaign C006, cp_step_embeddings_prm800k: build the problem-disjoint splits of PRM800K first-error traces and
# cache frozen Qwen3.5-9B step embeddings (mean-pooled, hidden states 8/16/24/32) for every kept trace.
# The extract stage needs a GPU allocation (Slurm job; cards come from the allocation, or from GPUS).
#
#   bash scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/script.sh                        # real run
#   SMOKE=1 bash scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/script.sh                # rehearsal, 3 problems per split
#   GPUS="0 1" PROCS_PER_GPU=2 bash scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/script.sh
#   STAGES=splits bash scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/script.sh          # CPU only: the splits
#   bash scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/status.sh                        # progress
#
# Several processes per card: when the cards are in Exclusive_Process mode (node06 H100), with PROCS_PER_GPU > 1 the
# script starts a CUDA MPS daemon for the job (pipe directory under the node-local /tmp) and stops it on exit.
# Rerunning is safe: finished stages are skipped via their marker, and extract skips chunks on disk.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

NAME=cp_step_embeddings_prm800k
CAMPAIGN=c006_conformal_training_prm800k
SMOKE=${SMOKE:-0}
STAGES=${STAGES:-all}           # all | splits
PROCS_PER_GPU=${PROCS_PER_GPU:-1}
MIN_FREE_MIB=30000              # a model copy needs about 20 GB plus activations
OUT=assets/experiments/$CAMPAIGN/$NAME
SMOKE_FLAG=()
if [[ "$SMOKE" == 1 ]]; then
  OUT=$OUT/smoke
  SMOKE_FLAG=(--smoke)
fi
mkdir -p "$OUT"/{logs,splits,emb}

MPS_DIR=""
cleanup() {
  local rc=$?
  if [[ -n "$MPS_DIR" ]]; then
    echo quit | CUDA_MPS_PIPE_DIRECTORY="$MPS_DIR/pipe" nvidia-cuda-mps-control || true
    rm -rf "$MPS_DIR"
  fi
  if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi
}
rm -f "$OUT/.failed" "$OUT/.done"
trap cleanup EXIT

export UV_NO_SYNC=1   # never sync: a sync reinstalls flash-attn, and parallel processes must not each touch the environment
uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml

# ------------------------------------------------------ stage 1: splits (CPU)
if [[ -f "$OUT/.splits.done" ]]; then
  echo "splits: already done, skipping"
else
  uv run python -m src.experiments.$CAMPAIGN.$NAME.splits --config "$CONFIG" --out "$OUT/splits" --results "$OUT/results.md" "${SMOKE_FLAG[@]}" \
    2>&1 | tee "$OUT/logs/splits.log"
  [[ -s "$OUT/splits/summary.json" && -s "$OUT/splits/prm800k_first_error_10to60_v1.jsonl" ]] || { echo "splits wrote no summary or no rows" >&2; exit 1; }
  touch "$OUT/.splits.done"
fi
if [[ "$STAGES" == splits ]]; then echo "STAGES=splits: stopping after the splits"; exit 0; fi

# --------------------------------------------- stage 2: extract (GPU, sharded by chunk)
if [[ -f "$OUT/.extract.done" ]]; then
  echo "extract: already done, skipping"
else
  if [[ -n "${GPUS:-}" ]]; then
    read -r -a GPU_IDS <<< "$GPUS"
  else
    # inside a Slurm job nvidia-smi lists only the allocated cards
    mapfile -t GPU_IDS < <(
      nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F', ' -v m="$MIN_FREE_MIB" '$2 >= m {print $1}'
    )
  fi
  if [[ ${#GPU_IDS[@]} -eq 0 ]]; then echo "no GPU with >= ${MIN_FREE_MIB} MiB free" >&2; exit 1; fi
  # Cards are handed to processes by UUID: under MPS a client's CUDA_VISIBLE_DEVICES is read against the cards of the
  # MPS server, so an index would point elsewhere; a UUID names the same card everywhere.
  DEV=()
  for g in "${GPU_IDS[@]}"; do DEV+=("$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)"); done
  NUM_SHARDS=$(( ${#GPU_IDS[@]} * PROCS_PER_GPU ))
  # Chunks are assigned to shards by index, and finished chunks are skipped, so a changed
  # card count on rerun only redistributes the chunks that are still missing.
  echo "$NUM_SHARDS" > "$OUT/.num_shards"
  echo "using GPUs: ${GPU_IDS[*]} -> ${NUM_SHARDS} shards  smoke=$SMOKE"

  if [[ "$PROCS_PER_GPU" -gt 1 ]] && nvidia-smi -i "$(IFS=,; echo "${GPU_IDS[*]}")" --query-gpu=compute_mode --format=csv,noheader | grep -q Exclusive; then
    MPS_DIR=$(mktemp -d /tmp/mps_${USER}_XXXXXX)
    mkdir -p "$MPS_DIR/pipe" "$MPS_DIR/log"
    export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
    # the daemon sees only this script's cards, so two scripts on disjoint cards run two independent daemons
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${DEV[*]}") nvidia-cuda-mps-control -d
    echo "started CUDA MPS ($MPS_DIR) on cards ${GPU_IDS[*]} for $PROCS_PER_GPU processes per card"
  fi

  pids=(); shard=0; fail=0
  for i in "${!GPU_IDS[@]}"; do
    for _ in $(seq "$PROCS_PER_GPU"); do
      CUDA_VISIBLE_DEVICES="${DEV[$i]}" OMP_NUM_THREADS=2 uv run python -m src.experiments.$CAMPAIGN.$NAME.extract \
        --config "$CONFIG" --splits "$OUT/splits" --out "$OUT/emb" \
        --shard "$shard" --num-shards "$NUM_SHARDS" \
        > "$OUT/logs/extract_shard${shard}.log" 2>&1 &
      pids+=($!)
      shard=$((shard + 1))
    done
  done
  for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
  if [[ "$fail" -ne 0 ]]; then echo "an extract shard failed; check $OUT/logs/" >&2; exit 1; fi
  touch "$OUT/.extract.done"
fi

# ------------------------------------ stage 3: verify (CPU; artifacts, not exit codes)
uv run python -m src.experiments.$CAMPAIGN.$NAME.verify --config "$CONFIG" --splits "$OUT/splits" --emb "$OUT/emb" --out "$OUT" "${SMOKE_FLAG[@]}" \
  2>&1 | tee "$OUT/logs/verify.log"
[[ -s "$OUT/manifest.json" ]] || { echo "verify wrote no manifest" >&2; exit 1; }
touch "$OUT/.verify.done"

touch "$OUT/.done"
echo "done -> $OUT/results.md"
