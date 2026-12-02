#!/usr/bin/env bash
# Gradient-norm ratio of the classification loss over each new set-size loss, along one cross-entropy run (campaign C004).
# Needs a GPU allocation of one card.
#
#   bash scripts/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses/script.sh      # rehearsal on the smoke inputs
#   bash scripts/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses/status.sh              # progress
#
# Rerunning is safe: a finished training run is skipped.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

NAME=cp_grad_ratio_new_losses
CAMPAIGN=c004_set_size_loss_revision
SMOKE=${SMOKE:-0}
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
export UV_NO_SYNC=1   # the environment is synced by the call above

if [[ -n "${GPUS:-}" && "$GPUS" != cpu ]]; then export CUDA_VISIBLE_DEVICES="${GPUS%% *}"; fi
if [[ "${GPUS:-}" == cpu ]]; then export CUDA_VISIBLE_DEVICES=""; fi

# ------------------------------- stage 1: the cross-entropy run with its probes (one run, one process)
OMP_NUM_THREADS=2 uv run python -m src.utils.cp_runs run --config "$CONFIG" --out "$OUT" --arm ce --stage sweep "${SMOKE_FLAG[@]}" \
  > "$OUT/logs/train.log" 2>&1
[[ -s "$OUT/ce/sweep/qwen3_5_9b.json" ]] || { echo "the training run wrote no result" >&2; exit 1; }
touch "$OUT/.train.done"

# ------------------------------- stage 2: ratios, weights and the figure (CPU)
uv run python -m src.experiments.$CAMPAIGN.$NAME.ratios --config "$CONFIG" --out "$OUT" "${SMOKE_FLAG[@]}" > "$OUT/logs/ratios.log" 2>&1
[[ -s "$OUT/grad_ratio.json" ]] || { echo "no grad_ratio.json" >&2; exit 1; }
touch "$OUT/.ratios.done"

touch "$OUT/.done"
echo "done -> $OUT/results.md"
