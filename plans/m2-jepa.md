# M2: data + JEPA world model without memory

Read `CLAUDE.md`, `plans/00-design.md`, `DECISIONS.md`. M1 (the game, `game/`) is done and tested; do not change its behaviour. If you find a game bug, report it rather than patching around it.

## Build

1. **`data/collect.py`**: `python -m data.collect` writes `data/train.npz` and `data/val.npz` (disjoint seed ranges; seeds stored).
   - Policy: exploratory with **frequent revisits**: momentum random walk, and with some probability per segment it walks back (greedy on grid distance, shortest path via BFS on the true grid is fine for *data collection* only) to a cell it visited earlier in the episode after a gap. Aim for a spread of revisit gaps from ~5 to ~80 steps. Mix `spawn_near_key` true/false. The episode does not end on key pickup for data collection: add a way to keep going (e.g. collect with pickup disabled via an env flag `pickup_enabled=False`, default True; this is the one permitted game change, and add a test for it).
   - Size: about 1500 train + 200 val episodes of 100 steps (≈ 180 MB + 24 MB). uint8 obs `[N, T+1, 20, 20, 3]`, actions `[N, T]`, and per-step ground truth for *evaluation only*: `agent_pos`, `key_pos`, `key_visible`, `steps_since_key_seen`, `room_id`, plus per-step `visit_gap` (steps since this cell was last occupied, −1 if first visit).
   - Print dataset stats: fraction of steps that are revisits, histogram of revisit gaps, fraction of steps with key visible. Collection must finish in a couple of minutes.
2. **`brain/`**: `device.py`, `encoder.py` (CNN → z, 48 dims), `predictor.py` (2-layer transformer; tokens = the last H=2 `(z, action)` pairs plus optional memory tokens `[B, K, D_mem]`; output ẑ_{t+1}), `memory.py` with the `Memory` Protocol from `CLAUDE.md` and only `NoMemory` implemented (reads return `[B, 0, D]`), `world_model.py` tying them together, `train.py`.
   - The predictor must already accept memory tokens so M3 only adds a memory class and a config switch. Memory token layout is in the design contract.
   - Objective: next-latent MSE (teacher-forced along sequences sampled from episodes) + SIGReg-style Gaussian regulariser on the batch of latents (random 1-D projections, Epps–Pulley characteristic-function statistic against N(0,1), as in LeJEPA/LeWM). Encoder and predictor train together from pixels, no stop-gradient needed if SIGReg holds; if latents collapse or training is unstable at this size after an honest attempt, switch to an EMA target encoder, and say so clearly in your report so it gets logged.
   - `python -m brain.train --memory none --out checkpoints/wm_none.pt`. Logs loss terms, wall-clock, param count. Saves only the final checkpoint plus a small `results/train_none.json` (curves, time, params, config). Target ≤ 10 min on MPS, hard limit 15.
3. **`eval/probes.py`** + **`eval/m2_checks.py`** (`python -m eval.m2_checks --ckpt checkpoints/wm_none.pt` → `results/m2_checks.json`), all on frozen val latents, fitted on a train split and scored on a held-out split of episodes:
   - collapse: per-dimension std of z, and effective rank (participation ratio of the covariance eigenvalues);
   - linear probes: agent (x, y) (report R² and mean abs error in cells), room id accuracy, key-in-view accuracy (balanced), each next to a trivial baseline (predict mean / majority);
   - one-step prediction MSE vs. the copy-last-latent baseline, overall and split by "first visit" vs "revisit" steps.
4. Tests in `tests/` for: shapes, param count < 2M, SIGReg ≈ small on Gaussian input and large on collapsed input, NoMemory interface, dataset file schema (on a tiny generated dataset, not the full one).

## Acceptance (the orchestrator reruns these and reads the JSON)

```
uv run python -m data.collect
uv run python -m brain.train --memory none --out checkpoints/wm_none.pt
uv run python -m eval.m2_checks --ckpt checkpoints/wm_none.pt
uv run pytest -q
```

Bars: training < 15 min; params < 2M; no latent dimension dead (min per-dim std > 0.1 of the median) and effective rank ≥ 10 of 48; position probe mean abs error < 1.0 cell and clearly better than baseline; room accuracy > 0.95; model one-step MSE below copy-last. If a bar is missed, report the real numbers and what you tried; do not move the bar.
