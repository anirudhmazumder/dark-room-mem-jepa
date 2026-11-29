#!/usr/bin/env bash
# M6 stretch pipeline, separate from run_all.sh (touches none of its outputs):
#
#   bash scripts/run_stretch.sh
#
# collect light data -> train the light episodic model -> eval.light -> RESULTS.md
# (no GIF: the M6 result was negative, see RESULTS.md).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4
export PYTORCH_ENABLE_MPS_FALLBACK=1

TIMES=()
stage() {
  local name="$1"; shift
  echo
  echo "=== ${name}: $* ==="
  local t0=$SECONDS
  "$@"
  local dt=$((SECONDS - t0))
  TIMES+=("$(printf '%-16s %4d min %02d s' "$name" $((dt / 60)) $((dt % 60)))")
}

T_START=$SECONDS
stage collect_light  uv run python -m data.collect --moving-light --out-prefix data/light_
stage train_light    uv run python -m brain.train --memory episodic --data-prefix data/light_ --out checkpoints/wm_light_episodic.pt
stage eval_light     uv run python -m eval.light
stage make_results   uv run python scripts/make_results.py

echo
echo "=== stage times ==="
printf '%s\n' "${TIMES[@]}"
TOTAL=$((SECONDS - T_START))
printf 'total            %4d min %02d s\n' $((TOTAL / 60)) $((TOTAL % 60))
