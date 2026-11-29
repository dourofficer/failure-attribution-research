#!/usr/bin/env bash
# Fit whitened PCA on training steps and write the reduced inputs of both backbones (campaign C003).
# Uses a GPU when one is visible (covariance and eigendecomposition in float64), else the CPU.
#
#   bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/script.sh              # real run
#   SMOKE=1 bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/script.sh      # rehearsal on the smoke embedding cache
#   bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/status.sh              # progress
#
# Rerunning is safe: a (backbone, depth) pair already on disk is skipped.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

NAME=cp_pca_inputs
CAMPAIGN=c003_conformal_training_reduced_scorer
SMOKE=${SMOKE:-0}
OUT=assets/experiments/$CAMPAIGN/$NAME
SMOKE_FLAG=()
if [[ "$SMOKE" == 1 ]]; then
  OUT=$OUT/smoke
  SMOKE_FLAG=(--smoke)
fi
mkdir -p "$OUT"/{logs,pca}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}

rm -f "$OUT/.failed" "$OUT/.done"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi' EXIT

uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml

# ------------------------------------------------ stage 1: build (resumes per file)
if [[ -f "$OUT/.build.done" ]]; then
  echo "build: already done, skipping"
else
  uv run python -m src.experiments.$CAMPAIGN.$NAME.build --config "$CONFIG" --out "$OUT/pca" "${SMOKE_FLAG[@]}" \
    2>&1 | tee "$OUT/logs/build.log"
  touch "$OUT/.build.done"
fi

# ------------------------------------ stage 2: verify (artifacts, not exit codes)
uv run python -m src.experiments.$CAMPAIGN.$NAME.verify --config "$CONFIG" --dir "$OUT/pca" --out "$OUT" \
  2>&1 | tee "$OUT/logs/verify.log"
[[ -s "$OUT/manifest.json" ]] || { echo "verify wrote no manifest" >&2; exit 1; }
touch "$OUT/.verify.done"

touch "$OUT/.done"
echo "done -> $OUT/manifest.json"
