#!/usr/bin/env bash
# Print the state of cp_pca_inputs, read from the output folder only. Safe while script.sh runs.
#   [SMOKE=1] bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/status.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

OUT=assets/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs
[[ "${SMOKE:-0}" == 1 ]] && OUT=$OUT/smoke
if [[ ! -d "$OUT" ]]; then echo "not started ($OUT missing)"; exit 0; fi
for stage in build verify; do
  if [[ -f "$OUT/.$stage.done" ]]; then state=done; else state=pending; fi
  echo "$stage: $state"
done
echo "inputs written: $(find "$OUT/pca" -name '*_L*.npz' ! -name '*.pca.npz' ! -name '.*' 2>/dev/null | wc -l) of 8 (2 backbones x 4 depths)"
[[ -f "$OUT/logs/build.log" ]] && tr '\r' '\n' < "$OUT/logs/build.log" | grep -v '^$' | tail -n 3 | cut -c1-140
if [[ -f "$OUT/.failed" ]]; then echo "run: FAILED"
elif [[ -f "$OUT/.done" ]]; then echo "run: done"
else echo "run: in progress or not started"; fi
