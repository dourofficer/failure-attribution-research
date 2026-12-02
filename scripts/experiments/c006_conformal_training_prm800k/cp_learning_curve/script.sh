#!/usr/bin/env bash
# Campaign C006, cp_learning_curve: cross-entropy from scratch on nested subsets of 10% / 20% / 40% / 80% of the
# training problems of PRM800K (all traces of each drawn problem; per-step MLP, 1-layer Transformer, linear probe;
# 12 runs), keeping the last epoch and the best validation epochs, then the report (which adds the 100% point of
# cp_ce_converged when it exists).
# Needs a GPU allocation (Slurm job; cards come from the allocation, or from GPUS; GPUS=cpu trains on the CPU).
#
#   bash scripts/experiments/c006_conformal_training_prm800k/cp_learning_curve/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c006_conformal_training_prm800k/cp_learning_curve/script.sh      # rehearsal on the smoke cache
#   GPUS="0" PROCS_PER_GPU=4 bash scripts/experiments/c006_conformal_training_prm800k/cp_learning_curve/script.sh
#   bash scripts/experiments/c006_conformal_training_prm800k/cp_learning_curve/status.sh              # progress
#
# Several processes per card: when the cards are in Exclusive_Process mode (node02 A100, node06 H100), with PROCS_PER_GPU > 1 the script
# starts a CUDA MPS daemon for the job (pipe directory under the node-local /tmp) and stops it on exit.
# Rerunning is safe: finished stages are skipped via their marker, and finished training runs (<tag>.json) are skipped.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

NAME=cp_learning_curve
CAMPAIGN=c006_conformal_training_prm800k
SMOKE=${SMOKE:-0}
PROCS_PER_GPU=${PROCS_PER_GPU:-1}
MIN_FREE_MIB=8000
ALPHAS="0.05 0.1 0.2"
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
n_expected() { uv run python -c "
from pathlib import Path
from src.utils.cp_runs import load_params, arm_runs
p = load_params(Path('$CONFIG'), '$SMOKE' == '1')
print(sum(len(arm_runs(p, a, Path('$OUT'))) for a in p['stages']['ce']))"; }
EMB=$(uv run python -c "
from pathlib import Path
from src.utils.cp_runs import load_params
p = load_params(Path('$CONFIG'), '$SMOKE' == '1')
print(*[v['full'] for v in p['inputs'].values()])")

# ------------------------------- stage 1: cross-entropy from scratch, every (scorer, subset) run dealt over the shards
if [[ -f "$OUT/.ce.done" ]]; then echo "ce: already done, skipping"; else
  for d in $EMB; do
    [[ -n "$(find "$d" -maxdepth 1 -name 'chunk*.npz' -print -quit 2>/dev/null)" ]] || { echo "no embedding cache at $d (cp_step_embeddings_prm800k)" >&2; exit 1; }
  done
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
  echo "using GPUs: ${GPU_IDS[*]} -> ${NUM_SHARDS} processes  smoke=$SMOKE"

  if [[ "$PROCS_PER_GPU" -gt 1 && "${GPUS:-}" != cpu ]] && nvidia-smi -i "$(IFS=,; echo "${GPU_IDS[*]}")" --query-gpu=compute_mode --format=csv,noheader | grep -q Exclusive; then
    MPS_DIR=$(mktemp -d /tmp/mps_${USER}_XXXXXX)
    mkdir -p "$MPS_DIR/pipe" "$MPS_DIR/log"
    export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
    # the daemon sees only this script's cards, so two scripts on disjoint cards run two independent daemons
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${DEV[*]}") nvidia-cuda-mps-control -d
    echo "started CUDA MPS ($MPS_DIR) on cards ${GPU_IDS[*]} for $PROCS_PER_GPU processes per card"
  fi

  ARMS=$(stage_arms ce)
  pids=(); shard=0; fail=0
  for i in "${!GPU_IDS[@]}"; do
    for _ in $(seq "$PROCS_PER_GPU"); do
      CUDA_VISIBLE_DEVICES="${DEV[$i]}" OMP_NUM_THREADS=2 uv run python -m src.experiments.$CAMPAIGN.$NAME.run \
        --config "$CONFIG" --out "$OUT" --arm "$ARMS" --shard "$shard" --num-shards "$NUM_SHARDS" "${SMOKE_FLAG[@]}" \
        > "$OUT/logs/ce_shard${shard}.log" 2>&1 &
      pids+=($!)
      shard=$((shard + 1))
    done
  done
  for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
  if [[ "$fail" -ne 0 ]]; then echo "a ce process failed; check $OUT/logs/" >&2; exit 1; fi
  uv run python -m src.utils.cp_runs select --config "$CONFIG" --out "$OUT" --arm "$ARMS" "${SMOKE_FLAG[@]}" | tee "$OUT/logs/select_ce.log"
  # every (scorer, subset): one finished run with its subset, best and last logits and weights, and the best logits at each alpha
  n_runs=$(n_expected); found=0
  for arm in ${ARMS//,/ }; do
    for f in "$OUT/$arm"/sweep/*.json; do
      [[ "$f" == *.subset.json || ! -e "$f" ]] && continue
      stem=${f%.json}; ok=1
      for x in subset.json npz last.npz last.pt best_val_loss.npz best_val_loss.pt best_top1.npz; do [[ -s "$stem.$x" ]] || ok=0; done
      for a in $ALPHAS; do [[ -s "$stem.best_a$a.npz" ]] || ok=0; done
      [[ -s "$OUT/$arm/best.json" ]] || ok=0
      found=$((found + ok))
    done
  done
  [[ "$found" -eq "$n_runs" ]] || { echo "ce: expected $n_runs complete runs, found $found" >&2; exit 1; }
  touch "$OUT/.ce.done"
fi

# ------------------------------- stage 2: report (CPU)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run python -m src.experiments.$CAMPAIGN.$NAME.report --config "$CONFIG" --out "$OUT" "${SMOKE_FLAG[@]}" > "$OUT/logs/report.log" 2>&1
n_runs=$(uv run python -c "import json; r = json.load(open('$OUT/results.json')); print(sum(len(s['runs']) for b in r.values() for s in b.values()))")
[[ "$n_runs" -eq "$(n_expected)" ]] || { echo "report: expected $(n_expected) runs in results.json, found $n_runs" >&2; exit 1; }
n_png=$(find "$OUT/plots" -name '*.png' | wc -l)
[[ "$n_png" -ge 3 ]] || { echo "report: expected 3 figures, found $n_png" >&2; exit 1; }
touch "$OUT/.report.done"

touch "$OUT/.done"
echo "done -> $OUT/results.md"
