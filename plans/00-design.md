# Shared design contract (read before any task)

Every implementer and reviewer reads `CLAUDE.md`, this file, `DECISIONS.md`, and their own task brief. If a brief conflicts with this file, the brief wins and the implementer says so in their report.

## Standing rules for implementers

- Stay inside your brief's file list. Do not `git commit`, switch branches, or push.
- Hardware: M1 Air, 8 GB. `OMP_NUM_THREADS=4`. Models < 2M params. Any single training run < 15 min wall-clock. Batch ≤ 256. Peak RSS well under 4 GB. Datasets are uint8 `.npz`, total on disk ≤ 1 GB. Only final checkpoints are kept.
- Device: MPS if available, else CPU (`brain/device.py: get_device()`); set `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Run everything through the project env: `uv run python -m ...`, `uv run pytest`.
- No faking: the brain never reads true object positions. The only game ground truth the brain may use is the agent's own grid pose (oracle pose, v1). Probes/decoders/reward heads are trained on frozen latents and never send gradients into the world model.
- Fix bugs at the root. Never weaken a test or metric to pass. If an acceptance number cannot be met, stop and report the real numbers and your diagnosis instead of bending the definition.
- Report back: files changed, the exact commands you ran with their real output (numbers, timings, param counts), anything you deviated from, and anything you are unsure of.

## Layout

```
game/     dark_room.py (env), render.py (shared drawing), play.py (keyboard)
brain/    device.py, encoder.py, predictor.py, memory.py, world_model.py, train.py, planner.py, heads.py
data/     collect.py (writes data/*.npz, gitignored)
eval/     run.py + metric modules; writes results/*.json
demo/     run.py (live), record.py (GIF)
scripts/  make_results.py (results/*.json -> RESULTS.md), run_all.sh
tests/    pytest
checkpoints/ results/ data/*.npz   (gitignored except results/*.json)
```

## The game

- Grid 12×12 including the outer wall ring (interior 10×10). A vertical interior wall at a per-seed column splits it into two rooms; one doorway cell at a per-seed row.
- Actions: `0 up, 1 down, 2 left, 3 right, 4 stay`. Moving into a wall leaves the agent in place.
- View: 5×5 cells centred on the agent, rendered at 4 px per cell → `20×20×3 uint8`. Cells outside the grid render black.
- Floor: each room has a base tint, plus a faint **fixed** smooth gradient across the whole grid (x in one channel, y in another), identical in every episode, so a view carries a hint of where it is, the way real floors do. See DECISIONS D3.
- Per-episode content (the things worth remembering): the key cell, the wall column and doorway row, and 6–10 "rug" cells in 3 colours placed at random on floor cells.
- Key: one cell. Stepping onto it picks it up (`info["got_key"]`), which is task success.
- Stretch (M6 only, behind a flag, off by default): one sliding block bouncing along a corridor at 1 cell per 2 steps.
- `info` ground truth every step: `agent_pos (x,y)`, `key_pos`, `key_visible`, `steps_since_key_seen` (−1 if never seen), `room_id`, `has_key`, and the same for the block when enabled. `env.true_map()` returns the full-grid RGB image for the audience panel.
- API: `env = DarkRoom(seed=..., **cfg)`, `obs, info = env.reset(seed=None)`, `obs, reward, terminated, truncated, info = env.step(a)`. Pure numpy, deterministic per seed.

## The brain (decided up front so milestones fit together)

- Encoder: small CNN, `20×20×3 → z ∈ R^64` (was 48; see DECISIONS D11).
- Predictor: 2-layer transformer. Input tokens: one "now" token built from `(z_t, action)`, plus K memory tokens. Output: `ẑ_{t+1}` read off the "now" token. With `memory=none`, K = 0.
- Memory token = `[z_stored, (dx, dy) of stored pose relative to the query pose, age = t − t_stored]`, linearly projected. Episodic memory keeps one slot per grid cell (latest write wins); `read` returns every slot within Manhattan distance 2 of the query pose (at most 13), padded with a mask (DECISIONS D12). The query pose for predicting step t+1 is the agent's pose at t (oracle); the action token tells the predictor which way it is about to move.
- Training: LeWM-style: next-latent MSE + SIGReg-style Gaussian regulariser on the latents, trained end to end from pixels. Fallback: EMA target encoder (log in DECISIONS if used).
- Imagined pose during planning: a small pose-delta head `(z_t, action) → did I move` trained on frozen latents with oracle pose, so the planner can dead-reckon through walls it can see. No true map in the brain.
- Planner goal: a key-detector head on frozen latents ("how much does this latent look like standing on/next to the key"), trained after the world model. The planner (CEM) maximises that score over imagined latents. The goal is deliberately *not* the true frame at the key's location, because that frame would leak the key's position through the floor gradient. See DECISIONS D5.
- Task episode for M4/M5: the agent spawns with the key in view, then an exploration policy (random walk with momentum, not a scripted path) carries it away for a detour of N steps while memory is being written, then the planner takes over and must get back. Memory-off and memory-on use the same seeds and the same detour.

## Metric definitions (must match the research repo)

- **Revisit memory gain** `MG = E_ctrl − E_rev`: `E_rev` is next-latent prediction error on a step that re-enters a cell last visited `g` steps ago; `E_ctrl` is the error on a gap-matched step (same time index distribution, same `g` steps into the episode) that enters a cell never visited before. Reported as a function of detour length `g` in bins.
- **Memory horizon**: one linear key probe per model, applied to every latent the model still holds (context frames, plus memory slots voting by stored pose); accuracy of the resulting key cell vs. steps since the key was last seen. This differs from the research repo's probe on the predictor's state; see DECISIONS D12.
- **Task success**: fraction of ≥ 50 seeds where the agent reaches the key within N steps, memory off vs. on.
- **Sanity gate**: copy-last-latent predictor gives `MG ≈ 0`; an oracle memory (handed the true next latent's stored copy from the earlier visit) gives clearly positive `MG`.
