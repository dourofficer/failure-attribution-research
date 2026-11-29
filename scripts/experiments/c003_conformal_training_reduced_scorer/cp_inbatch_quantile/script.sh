#!/usr/bin/env bash
# Conformal training with an exact in-batch quantile (Algorithm 2) on all training tasks, per backbone (campaign C003).
# Needs a GPU allocation; the cards of this cluster take one process each.
#
#   bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile/script.sh      # rehearsal on the smoke caches and the smoke selection
#   GPUS="0 1" bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile/script.sh   # pin to assigned cards
#   bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile/status.sh              # progress and a figure of the latest run
#
# Rerunning is safe: finished stages are skipped via their marker, and finished training runs are skipped.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

NAME=cp_inbatch_quantile
ARM=inbatch
LABEL="conformal training, in-batch quantile, all training data"
CAMPAIGN=c003_conformal_training_reduced_scorer
SMOKE=${SMOKE:-0}
PROCS_PER_GPU=${PROCS_PER_GPU:-1}   # the cards are in exclusive mode: a second process on a card fails
MIN_FREE_MIB=8000
OUT=assets/experiments/$CAMPAIGN/$NAME
SMOKE_FLAG=()
if [[ "$SMOKE" == 1 ]]; then
  OUT=$OUT/smoke
  SMOKE_FLAG=(--smoke)
fi
mkdir -p "$OUT/logs"

rm -f "$OUT/.failed" "$OUT/.done"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi' EXIT

uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml
export UV_NO_SYNC=1   # the environment is synced by the call above; parallel processes must not each reinstall packages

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

# Train one shard per process; finished runs are skipped, so the shard count may change between launches.
train_stage() {
  local stage=$1 pids=() shard=0 fail=0
  for gpu in "${GPU_IDS[@]}"; do
    for _ in $(seq "$PROCS_PER_GPU"); do
      CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 uv run python -m src.utils.cp_runs run \
        --config "$CONFIG" --out "$OUT" --arm "$ARM" --stage "$stage" --shard "$shard" --num-shards "$NUM_SHARDS" "${SMOKE_FLAG[@]}" \
        > "$OUT/logs/${stage}_shard${shard}.log" 2>&1 &
      pids+=($!)
      shard=$((shard + 1))
    done
  done
  for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
  if [[ "$fail" -ne 0 ]]; then echo "a $stage process failed; check $OUT/logs/" >&2; exit 1; fi
}

# ------------------------------- stage 1: sweep and selection per backbone
if [[ -f "$OUT/.sweep.done" ]]; then
  echo "sweep: already done, skipping"
else
  train_stage sweep
  uv run python -m src.utils.cp_runs select --config "$CONFIG" --out "$OUT" --arm "$ARM" "${SMOKE_FLAG[@]}" | tee "$OUT/logs/select.log"
  [[ -s "$OUT/$ARM/best.json" ]] || { echo "selection wrote no $ARM/best.json" >&2; exit 1; }
  touch "$OUT/.sweep.done"
fi

# ------------------------------- stage 2: final seeds at each selection
if [[ -f "$OUT/.final.done" ]]; then
  echo "final: already done, skipping"
else
  train_stage final
  n_expected=$(uv run python -c "import yaml; p=yaml.safe_load(open('$CONFIG'))['params']; print(len(p['seeds'])*len(p['inputs']))")
  found=$(find "$OUT/$ARM/final" -name '*_seed*.json' | wc -l)
  [[ "$found" -eq "$n_expected" ]] || { echo "expected $n_expected final runs, found $found" >&2; exit 1; }
  touch "$OUT/.final.done"
fi

# ------------------------------- stage 3: evaluation and figures (CPU)
uv run python -m src.utils.cp_runs_report --config "$CONFIG" --out "$OUT" --arm "$ARM" --label "$LABEL" "${SMOKE_FLAG[@]}" > "$OUT/logs/evaluate.log" 2>&1
[[ -s "$OUT/results.json" ]] || { echo "evaluation wrote no results.json" >&2; exit 1; }
touch "$OUT/.evaluate.done"

touch "$OUT/.done"
echo "done -> $OUT/results.md"
