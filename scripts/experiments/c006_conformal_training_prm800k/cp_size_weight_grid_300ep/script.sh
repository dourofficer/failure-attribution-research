#!/usr/bin/env bash
# Campaign C006, cp_size_weight_grid_300ep: 300-epoch fine-tunes of the converged cross-entropy checkpoints of
# cp_ce_converged with cross-entropy + weight x soft set size (2 scorers x 3 losses x 2 threshold methods x 3 alphas x
# 8 weights = 288 runs) and the cross-entropy control (6 runs) on the PRM800K first-error traces, then the report
# (with intervals from a bootstrap over problems). Needs cp_ce_converged to be done and a GPU allocation (Slurm job;
# cards come from the allocation, or from GPUS). SMOKE=1 trains its own tiny cross-entropy starts on the smoke cache.
#
#   START=last bash scripts/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep/script.sh             # from the last epoch
#   START=best bash scripts/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep/script.sh             # from the lowest-validation-loss epoch
#   SMOKE=1 START=last bash scripts/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep/script.sh     # rehearsal on the smoke cache
#   SMOKE=1 GPUS=cpu START=last bash scripts/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep/script.sh   # the same on CPU
#   GPUS="0 1 2 3" PROCS_PER_GPU=4 START=last bash scripts/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep/script.sh
#   START=last bash scripts/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep/status.sh            # progress
#
# START=last|best (default last) picks the start checkpoint; each start writes to its own folder from_<start>/, so
# both can exist. Several processes per card: when the cards are in Exclusive_Process mode (node02 A100, node06 H100),
# with PROCS_PER_GPU > 1 the script starts a CUDA MPS daemon for the job (pipe directory under the node-local /tmp) and
# stops it on exit. Rerunning is safe: finished stages are skipped via their marker, and finished runs are skipped.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

NAME=cp_size_weight_grid_300ep
CAMPAIGN=c006_conformal_training_prm800k
SMOKE=${SMOKE:-0}
START=${START:-best}
PROCS_PER_GPU=${PROCS_PER_GPU:-1}
MIN_FREE_MIB=8000
if [[ "$START" != last && "$START" != best ]]; then echo "START must be last or best, not '$START'" >&2; exit 1; fi
OUT=assets/experiments/$CAMPAIGN/$NAME
SMOKE_FLAG=()
if [[ "$SMOKE" == 1 ]]; then
  OUT=$OUT/smoke
  SMOKE_FLAG=(--smoke)
fi
OUT=$OUT/from_$START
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
RUNS=(uv run python -m src.experiments.$CAMPAIGN.$NAME.runs)
param() { uv run python -c "
from pathlib import Path
from src.utils.cp_runs import load_params
p = load_params(Path('$CONFIG'), '$SMOKE' == '1')
print($1)"; }

# Cards: from GPUS ("cpu" hides every card), else every card with enough free memory. Done once, before any stage
# that trains; skipped when training is done.
GPU_IDS=(); DEV=()
pick_cards() {
  if [[ "${GPUS:-}" == cpu ]]; then
    GPU_IDS=("")
  elif [[ -n "${GPUS:-}" ]]; then
    read -r -a GPU_IDS <<< "$GPUS"
  else
    mapfile -t GPU_IDS < <(
      nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F', ' -v m="$MIN_FREE_MIB" '$2 >= m {print $1}'
    )
  fi
  if [[ ${#GPU_IDS[@]} -eq 0 ]]; then echo "no GPU with >= ${MIN_FREE_MIB} MiB free" >&2; exit 1; fi
  # Cards are handed to processes by UUID: under MPS a client's CUDA_VISIBLE_DEVICES is read against the cards of the
  # MPS server, so an index would point elsewhere; a UUID names the same card everywhere.
  for g in "${GPU_IDS[@]}"; do
    if [[ -z "$g" ]]; then DEV+=(""); else DEV+=("$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)"); fi
  done
  if [[ "$PROCS_PER_GPU" -gt 1 && "${GPUS:-}" != cpu ]] && nvidia-smi -i "$(IFS=,; echo "${GPU_IDS[*]}")" --query-gpu=compute_mode --format=csv,noheader | grep -q Exclusive; then
    MPS_DIR=$(mktemp -d /tmp/mps_${USER}_XXXXXX)
    mkdir -p "$MPS_DIR/pipe" "$MPS_DIR/log"
    export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
    # the daemon sees only this script's cards, so two scripts on disjoint cards run two independent daemons
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${DEV[*]}") nvidia-cuda-mps-control -d
    echo "started CUDA MPS ($MPS_DIR) on cards ${GPU_IDS[*]} for $PROCS_PER_GPU processes per card"
  fi
}

if [[ ! -f "$OUT/.train.done" ]]; then
  EMB=$(param "*[v['full'] for v in p['inputs'].values()]")
  for d in $EMB; do
    [[ -n "$(find "$d" -maxdepth 1 -name 'chunk*.npz' -print -quit 2>/dev/null)" ]] || { echo "no embedding cache at $d (cp_step_embeddings_prm800k)" >&2; exit 1; }
  done
  pick_cards
fi

# ------------------------------- stage 0 (SMOKE=1 only): tiny cross-entropy starts in place of cp_ce_converged
if [[ "$SMOKE" == 1 && ! -f "$OUT/.train.done" ]]; then
  CE_OUT=$(param "p['start_from']['out']")
  CE_ARMS=$(param "','.join(p['ce_start_arms'])")
  if [[ -f "$CE_OUT/.ce_start.done" ]]; then echo "ce_start: already done, skipping"; else
    mkdir -p "$CE_OUT/logs"
    CUDA_VISIBLE_DEVICES="${DEV[0]}" OMP_NUM_THREADS=2 uv run python -m src.utils.cp_runs run \
      --config "$CONFIG" --out "$CE_OUT" --arm "$CE_ARMS" --stage sweep --shard 0 --num-shards 1 --smoke > "$CE_OUT/logs/ce_start.log" 2>&1
    uv run python -m src.utils.cp_runs select --config "$CONFIG" --out "$CE_OUT" --arm "$CE_ARMS" --smoke | tee -a "$CE_OUT/logs/ce_start.log"
    for arm in ${CE_ARMS//,/ }; do
      for x in last.pt last.npz best_val_loss.pt best_val_loss.npz json; do
        [[ -s "$CE_OUT/$arm/sweep/qwen3_5_9b.$x" ]] || { echo "ce_start: missing $CE_OUT/$arm/sweep/qwen3_5_9b.$x" >&2; exit 1; }
      done
    done
    touch "$CE_OUT/.ce_start.done"
  fi
fi

N_RUNS=$("${RUNS[@]}" count --config "$CONFIG" --out "$OUT" --start "$START" "${SMOKE_FLAG[@]}")   # fails if a start checkpoint is missing
echo "$N_RUNS runs from the $START checkpoint -> $OUT"

# ------------------------------- stage 1: every fine-tune and control run, dealt over the shards; finished runs are skipped
if [[ -f "$OUT/.train.done" ]]; then echo "train: already done, skipping"; else
  NUM_SHARDS=$(( ${#GPU_IDS[@]} * PROCS_PER_GPU ))
  echo "using GPUs: ${GPU_IDS[*]} -> ${NUM_SHARDS} processes  smoke=$SMOKE  start=$START"
  pids=(); shard=0; fail=0
  for i in "${!GPU_IDS[@]}"; do
    for _ in $(seq "$PROCS_PER_GPU"); do
      CUDA_VISIBLE_DEVICES="${DEV[$i]}" OMP_NUM_THREADS=2 "${RUNS[@]}" run \
        --config "$CONFIG" --out "$OUT" --start "$START" --shard "$shard" --num-shards "$NUM_SHARDS" "${SMOKE_FLAG[@]}" \
        > "$OUT/logs/train_shard${shard}.log" 2>&1 &
      pids+=($!)
      shard=$((shard + 1))
    done
  done
  for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
  if [[ "$fail" -ne 0 ]]; then echo "a training process failed; check $OUT/logs/" >&2; exit 1; fi
  # every run: its record, and the logits of its last, lowest-validation-loss, best-set-size and best-soft-size epochs
  found=0
  while IFS= read -r f; do
    stem=${f%.json}
    [[ -s "$stem.npz" && -s "$stem.last.npz" && -s "$stem.last.pt" && -s "$stem.best_val_loss.npz" ]] && compgen -G "$stem.best_a*.npz" > /dev/null \
      && compgen -G "$stem.best_val_soft_size_*.npz" > /dev/null && found=$((found + 1))
  done < <(find "$OUT" -mindepth 3 -maxdepth 3 -name '*.json')
  [[ "$found" -eq "$N_RUNS" ]] || { echo "train: expected $N_RUNS complete runs, found $found" >&2; exit 1; }
  touch "$OUT/.train.done"
fi

# ------------------------------- stage 2: report (CPU)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run python -m src.experiments.$CAMPAIGN.$NAME.report --config "$CONFIG" --out "$OUT" --start "$START" "${SMOKE_FLAG[@]}" > "$OUT/logs/report.log" 2>&1
n_rep=$(uv run python -c "import json; print(json.load(open('$OUT/results.json'))['n_runs'])")
[[ "$n_rep" -eq "$N_RUNS" ]] || { echo "report: expected $N_RUNS runs in results.json, found $n_rep" >&2; exit 1; }
n_png=$(find "$OUT/plots" -name '*.png' | wc -l)
[[ "$n_png" -ge 8 ]] || { echo "report: expected at least 8 figures, found $n_png" >&2; exit 1; }
touch "$OUT/.report.done"

touch "$OUT/.done"
echo "done -> $OUT/results.md"
