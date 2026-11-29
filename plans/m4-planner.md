# M4: planning agent

Read `CLAUDE.md`, `plans/00-design.md`, `DECISIONS.md` (D5, D6 define the task and the goal signal), and the code from M2/M3 (`brain/`, `eval/`). Inputs you must not retrain or modify: `checkpoints/wm_none.pt`, `checkpoints/wm_episodic.pt`.

## Build

1. **`brain/heads.py`**, both trained on frozen latents from `data/train.npz`, no gradient into the world model, saved to `checkpoints/heads_<model>.pt` (one set per world model, since their latents differ). `python -m brain.heads --ckpt ...` trains in a minute or two.
   - **Key detector**: latent → where the key is in the view (25 offsets + "not in view"). The planner's goal score is derived from it: high when the imagined latent says the key is under the agent, with a smaller shaped term for the key being close. Labels come from ground truth; that is fine for an offline readout, exactly like a reward head. Report its held-out accuracy.
   - **Moved head**: `(z_t, action) → did the agent's cell change`, so imagined poses can be dead-reckoned without a map. Report held-out accuracy, and separately on wall-bump steps.
2. **`brain/planner.py`**: CEM over action sequences (categorical, 5 actions), horizon and population chosen to fit the time bar. Imagination: `WorldModel.rollout` from the current context; at each imagined step the pose is advanced by the action if the moved head says the move succeeds, and memory is read at that imagined pose (`mem_fn`). Memory is not written during imagination. Score: discounted sum (or max) of the key-detector goal score over imagined latents. Replan every step (MPC), execute the first action. Seeded and deterministic given the seed.
   - Reach: the key can be 15+ cells away after a long detour, while an imagined latent only shows the key once the imagined pose is within 2 cells of it. Make sure the horizon (possibly with action repeat) can cover that, and say what you chose and what it costs.
   - With memory off, imagined latents will usually contain no key and scores will be flat; break ties randomly. Do not add an exploration bonus or any heuristic that the memory-on agent does not also have.
3. **`brain/agent.py`**: one class the eval and the demo both use: holds a world model, its memory, its heads and a planner; `reset()`, `observe(obs, pose)`, `act() -> action`, and a flag for whether memory is used. It receives only the observation and the agent's own pose; never `info["key_pos"]` or anything else from the game.
4. **Task episode** (`eval/task.py`, `python -m eval.task` → `results/task_success.json`, and a section in `RESULTS.md` via `scripts/make_results.py`):
   - `DarkRoom(seed, spawn_near_key=True)`; pickup is disabled during the detour (add a small env method to switch it on; test it).
   - **Detour**: a momentum random walk (seeded, same for every agent) runs for at least N steps and until the key has been out of view for at least 5 consecutive steps; the agent observes and writes memory throughout. This is an exploration policy, not a path chosen with knowledge of the key. N ∈ {10, 20, 40}.
   - **Return**: the planner acts for up to 40 steps. Success = key picked up.
   - Agents, same seeds and detours: `episodic` model with memory; `none` model; `episodic` model with its memory emptied and writes disabled (the "toggle off" case); a uniform random policy; and for reference only, the shortest-path length from BFS on the true grid (evaluation code, never inside the agent).
   - ≥ 100 seeds per detour length (val-range seeds, disjoint from training). Report success rate with 95% CIs, median steps to key among successes, and mean planner time per step.
5. Tests: planner determinism under a seed; planner on a stub world model where the best action sequence is known picks it; the agent class never receives ground truth (construct it with a wrapper env whose `info` is poisoned with wrong key positions and check behaviour is identical); moved head and key detector shapes.

## Acceptance (the orchestrator reruns these)

```
uv run python -m brain.heads --ckpt checkpoints/wm_episodic.pt
uv run python -m brain.heads --ckpt checkpoints/wm_none.pt
uv run python -m eval.task
uv run python scripts/make_results.py
uv run pytest -q
```

Bars: memory-on success ≥ 0.70 pooled over detour lengths; memory-on exceeds both memory-off variants by ≥ 0.30 with non-overlapping 95% CIs; mean planner time per step ≤ 150 ms on this machine (the live demo needs it); `eval.task` finishes in < 15 min. Report the random-policy rate next to them: if memory-off is no better than random, say so plainly. If a bar is missed, report real numbers and a diagnosis (which stage fails: detector, moved head, rollout drift, reach); do not move the bar, and do not help the agent with information it should not have.
