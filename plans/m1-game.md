# M1: project setup + playable Dark Room

Read `CLAUDE.md`, `plans/00-design.md` (sections "Standing rules", "Layout", "The game"), `DECISIONS.md`.

## Build

1. **Project setup.** `pyproject.toml` for `uv`, Python 3.11 (`.python-version`), dependencies: `numpy`, `torch`, `pygame`, `imageio`, `matplotlib`, `pytest`. `.gitignore` for `.venv`, `data/*.npz`, `checkpoints/`, `__pycache__`, `*.gif` under `scratch/`. `uv sync` must be the one setup command. Confirm `torch.backends.mps.is_available()` and report it.
2. **`game/dark_room.py`**: the `DarkRoom` env exactly as specified in the design contract (grid, actions, 20×20 view, floor tints + fixed gradient, per-seed wall column / doorway row / key / rugs, key pickup, `info` ground truth, `true_map()`). Config via keyword args with the contract's values as defaults. Include `spawn_near_key: bool = False`: when true the agent starts on a floor cell from which the key is inside its view (not on the key). Include `max_steps` truncation (default 200). The moving block is M6; leave a clean place for it but do not build it.
   - The key and the agent's start must be reachable from each other (the doorway guarantees connectivity; rugs are walkable).
   - Visibility is purely the 5×5 window (no line-of-sight through-wall rule; the wall cells themselves render as wall).
   - `steps_since_key_seen`: 0 on any step the key is in view, increments otherwise, −1 until first seen.
3. **`game/render.py`**: shared colour palette and the functions that draw the agent view and the true map (the true map marks the agent and outlines its flashlight window), plus an upscale helper for display. The demo will reuse these.
4. **`game/play.py`**: `python -m game.play [--seed N]` opens a pygame window with the true map and the agent view side by side, arrow keys/WASD to move, `R` new seed, `Esc` quit, a text line with the ground-truth info. Add `--headless-smoke N`: run N random steps with `SDL_VIDEODRIVER=dummy`, save one composite frame to `scratch/play_smoke.png`, exit 0. That is how an agent without a screen verifies it.
5. **`tests/test_dark_room.py`**: determinism per seed (same seed + same actions → identical obs and info; different seeds differ); walls block; view shape/dtype; view content matches the true map crop at several positions including next to the border; key pickup sets `got_key` and terminates; `key_visible` and `steps_since_key_seen` agree with geometry over a random rollout; `spawn_near_key` puts the key in view; every seed in 0..199 yields a connected layout with key reachable; gradient is identical across seeds on cells that are floor in both.

## Acceptance (the orchestrator will rerun these)

```
uv sync
uv run pytest -q
uv run python -m game.play --headless-smoke 200
uv run python -c "from game.dark_room import DarkRoom; e=DarkRoom(seed=3); o,i=e.reset(); print(o.shape,o.dtype,i)"
```

Also report env step throughput (steps/sec for a random policy) so data collection can be sized.
