#!/usr/bin/env bash
# Campaign C005, cp_size_weight_grid: 150-epoch fine-tunes of the converged cross-entropy checkpoints of
# cp_ce_converged with cross-entropy + weight x soft set size (2 scorers x 3 losses x 2 threshold methods x 3 alphas x
# 8 weights = 288 runs) and the cross-entropy control (6 runs), then the report. Needs cp_ce_converged to be done
# (SMOKE=1 reads its smoke outputs) and a GPU allocation (Slurm job).
#
#   bash scripts/experiments/c005_conformal_training_to_convergence/cp_size_weight_grid/script.sh                   # from the last epoch
#   START=best bash scripts/experiments/c005_conformal_training_to_convergence/cp_size_weight_grid/script.sh        # from the best epoch at each alpha
#   SMOKE=1 START=last bash scripts/experiments/c005_conformal_training_to_convergence/cp_size_weight_grid/script.sh
#   GPUS="0 1 2" PROCS_PER_GPU=3 bash scripts/experiments/c005_conformal_training_to_convergence/cp_size_weight_grid/script.sh
#   START=last bash scripts/experiments/c005_conformal_training_to_convergence/cp_size_weight_grid/status.sh        # progress
#
# START=last|best (default last) picks the start checkpoint; each start writes to its own folder from_<start>/, so
# both can exist. Several processes per card: when the cards are in Exclusive_Process mode (node02, node06), with
# PROCS_PER_GPU > 1 the script starts a CUDA MPS daemon for the job and stops it on exit.
# Rerunning is safe: finished stages are skipped via their marker, and finished training runs are skipped.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

NAME=cp_size_weight_grid
CAMPAIGN=c005_conformal_training_to_convergence
SMOKE=${SMOKE:-0}
START=${START:-last}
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
N_RUNS=$("${RUNS[@]}" count --config "$CONFIG" --out "$OUT" --start "$START" "${SMOKE_FLAG[@]}")   # fails if a start checkpoint is missing
echo "$N_RUNS runs from the $START checkpoint -> $OUT"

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
# Cards are handed to processes by UUID: under MPS a client's CUDA_VISIBLE_DEVICES is read against the cards of the
# MPS server, so an index would point elsewhere; a UUID names the same card everywhere.
DEV=()
for g in "${GPU_IDS[@]}"; do
  if [[ -z "$g" ]]; then DEV+=(""); else DEV+=("$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)"); fi
done
NUM_SHARDS=$(( ${#GPU_IDS[@]} * PROCS_PER_GPU ))
echo "using GPUs: ${GPU_IDS[*]} -> ${NUM_SHARDS} processes  smoke=$SMOKE  start=$START"

if [[ "$PROCS_PER_GPU" -gt 1 && "${GPUS:-}" != cpu ]] && nvidia-smi -i "$(IFS=,; echo "${GPU_IDS[*]}")" --query-gpu=compute_mode --format=csv,noheader | grep -q Exclusive; then
  MPS_DIR=$(mktemp -d /tmp/mps_${USER}_XXXXXX)
  mkdir -p "$MPS_DIR/pipe" "$MPS_DIR/log"
  export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
  # the daemon sees only this script's cards, so two scripts on disjoint cards run two independent daemons
  CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${DEV[*]}") nvidia-cuda-mps-control -d
  echo "started CUDA MPS ($MPS_DIR) on cards ${GPU_IDS[*]} for $PROCS_PER_GPU processes per card"
fi

# ------------------------------- stage 1: every fine-tune and control run, dealt over the shards; finished runs are skipped
if [[ -f "$OUT/.train.done" ]]; then echo "train: already done, skipping"; else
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
    [[ -s "$stem.npz" && -s "$stem.last.npz" && -s "$stem.best_val_loss.npz" ]] && compgen -G "$stem.best_val_soft_size_*.npz" > /dev/null && found=$((found + 1))
  done < <(find "$OUT" -mindepth 3 -maxdepth 3 -name '*.json')
  [[ "$found" -eq "$N_RUNS" ]] || { echo "train: expected $N_RUNS complete runs, found $found" >&2; exit 1; }
  touch "$OUT/.train.done"
fi

# ------------------------------- stage 2: report (CPU)
uv run python -m src.experiments.$CAMPAIGN.$NAME.report --config "$CONFIG" --out "$OUT" --start "$START" "${SMOKE_FLAG[@]}" > "$OUT/logs/report.log" 2>&1
n_rep=$(uv run python -c "import json; print(json.load(open('$OUT/results.json'))['n_runs'])")
[[ "$n_rep" -eq "$N_RUNS" ]] || { echo "report: expected $N_RUNS runs in results.json, found $n_rep" >&2; exit 1; }
n_png=$(find "$OUT/plots" -name '*.png' | wc -l)
[[ "$n_png" -ge 8 ]] || { echo "report: expected at least 8 figures, found $n_png" >&2; exit 1; }
touch "$OUT/.report.done"

touch "$OUT/.done"
echo "done -> $OUT/results.md"
