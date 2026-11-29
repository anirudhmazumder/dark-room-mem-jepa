#!/usr/bin/env bash
# The whole pipeline, in order, with the time each stage took.
#
#   bash scripts/run_all.sh
#
# collect -> train none -> train episodic -> heads -> belief -> eval.run -> eval.task
# -> make_results -> README numbers -> record GIF -> checkpoints/MANIFEST.json.
# It overwrites the trained models included in checkpoints/.
# Measured on an M1 Air (8 GB): about 30 minutes in total (budget: 45).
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
stage collect        uv run python -m data.collect
stage train_none     uv run python -m brain.train --memory none --out checkpoints/wm_none.pt
stage train_episodic uv run python -m brain.train --memory episodic --out checkpoints/wm_episodic.pt
stage heads          bash -c "uv run python -m brain.heads --ckpt checkpoints/wm_none.pt && uv run python -m brain.heads --ckpt checkpoints/wm_episodic.pt"
stage belief         bash -c "uv run python -m brain.belief --ckpt checkpoints/wm_none.pt && uv run python -m brain.belief --ckpt checkpoints/wm_episodic.pt"
stage eval_run       uv run python -m eval.run
stage eval_task      uv run python -m eval.task
stage make_results   uv run python scripts/make_results.py
stage readme_numbers uv run python scripts/readme_numbers.py
stage record_gif     uv run python -m demo.record
stage manifest       uv run python scripts/make_manifest.py

echo
echo "=== stage times ==="
printf '%s\n' "${TIMES[@]}"
TOTAL=$((SECONDS - T_START))
printf 'total            %4d min %02d s (budget 45 min)\n' $((TOTAL / 60)) $((TOTAL % 60))
echo "Now run: uv run python -m demo.run"
