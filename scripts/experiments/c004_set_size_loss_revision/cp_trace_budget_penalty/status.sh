#!/usr/bin/env bash
# Print the state of cp_trace_budget_penalty, read from the output folder only. Safe while script.sh runs.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=assets/experiments/c004_set_size_loss_revision/cp_trace_budget_penalty
[[ "${SMOKE:-0}" == 1 ]] && OUT=$OUT/smoke
if [[ ! -d "$OUT" ]]; then echo "not started ($OUT missing)"; exit 0; fi
for stage in sweep final evaluate; do
  if [[ -f "$OUT/.$stage.done" ]]; then echo "$stage: done"; else echo "$stage: pending"; fi
done
count() { find "$OUT" -mindepth 3 -maxdepth 3 -path "*/$1/*" -name '*.json' 2>/dev/null | wc -l; }
echo "finished runs: sweep $(count sweep), final $(count final)"
for log in "$OUT"/logs/*_shard*.log; do
  [[ -f "$log" ]] && echo "$(basename "$log"): $(tr '\r' '\n' < "$log" | grep -v '^$' | tail -n 1 | cut -c1-110)"
done
if [[ -f "$OUT/.failed" ]]; then echo "run: FAILED"
elif [[ -f "$OUT/.done" ]]; then echo "run: done"
else echo "run: in progress or not started"; fi
