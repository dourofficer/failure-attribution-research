#!/usr/bin/env bash
# Print the state of cp_inbatch_quantile and draw the latest training run, read from the output folder only.
# Safe while script.sh runs.   [SMOKE=1] bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile/status.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

OUT=assets/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile
[[ "${SMOKE:-0}" == 1 ]] && OUT=$OUT/smoke
if [[ ! -d "$OUT" ]]; then echo "not started ($OUT missing)"; exit 0; fi
for stage in sweep final evaluate; do
  if [[ -f "$OUT/.$stage.done" ]]; then state=done; else state=pending; fi
  echo "$stage: $state"
done
count() { find "$OUT/inbatch/$1" -name '*.json' ! -name '.*' 2>/dev/null | wc -l; }
echo "finished runs: sweep $(count sweep) of 24, final $(count final) of 6"
for log in "$OUT"/logs/*_shard*.log; do
  [[ -f "$log" ]] && echo "$(basename "$log"): $(tr '\r' '\n' < "$log" | grep -v '^$' | tail -n 1 | cut -c1-110)"
done
latest=$(find "$OUT" -name '*.steps.jsonl' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2-)
if [[ -n "$latest" ]]; then
  uv run python -m src.utils.cp_step_plots --run "${latest%.steps.jsonl}" --out "$OUT/plots/latest_run.png" 2>/dev/null | tail -n 1
fi
if [[ -f "$OUT/.failed" ]]; then echo "run: FAILED"
elif [[ -f "$OUT/.done" ]]; then echo "run: done"
else echo "run: in progress or not started"; fi
