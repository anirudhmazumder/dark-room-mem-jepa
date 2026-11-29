# M5: the demo, the GIF, the README

Read `CLAUDE.md` ("Visualization", "Rules"), `plans/00-design.md`, `DECISIONS.md` (all of it: the README must be honest about D3a, D5, D6, D9, D13, D14), `PROGRESS.md`, `RESULTS.md`, then the code you build on: `game/render.py`, `game/play.py`, `brain/agent.py`, `brain/heads.py`, `brain/planner.py`, `eval/task.py`. Inputs you must not retrain or modify: `checkpoints/wm_*.pt`, `checkpoints/heads_*.pt`.

## Build

1. **Belief-map decoder** (`brain/belief.py`, `python -m brain.belief --ckpt ...` → `checkpoints/belief_<model>.pt`, a minute or two): a small decoder trained after the world model on frozen latents, mapping one latent to its 5×5 view (per-cell class: floor, wall, each rug colour, key, outside; or per-cell colour). It never sends gradients into the world model. The belief map shown in the demo is assembled only from what the agent holds: with memory on, every memory slot is decoded and painted at its stored pose (newest on top) plus the current view; with memory off, only the frames in the model's short context. Cells the agent holds nothing about stay dark. The agent's believed key location is marked if the key detector fires on any held latent. Report held-out per-cell accuracy of the decoder.
2. **`demo/run.py`**: `python -m demo.run [--seed N]`, a pygame window with three labelled panels: the true map (audience only), what the agent sees, what the agent remembers (belief map). It runs the same task episode as `eval/task.py` (spawn near key, detour by the same exploration policy, then the planner returns), using the same agent class, with a status line saying which phase it is in, whether memory is ON or OFF, the step count and whether the key was reached. Controls: `M` toggles memory live (see below), `R` resets with a new seed, space pauses, `Esc` quits. Speed around 6–10 steps per second so a person can follow it.
   - **What `M` does** must be honest and stated in the status line and README: it switches between the memory agent and the no-memory agent (both are fed every observation from the start of the episode, so each has whatever it would legitimately have at that moment; the no-memory agent has only its short context). No state is copied from one to the other.
   - Missing checkpoints: print the exact commands to produce them (or the one script that does) and exit cleanly.
   - `--headless-smoke N`: run N steps with the dummy video driver, exercising a toggle and a reset, save one composite frame to `scratch/demo_smoke.png`, exit 0.
3. **`demo/record.py`**: `python -m demo.record [--seed N] [--out assets/demo.gif]` writes a side-by-side GIF of the same seed and same detour, memory OFF on the left and memory ON on the right, each with the three panels, with a caption bar. Keep it under ~3 MB (limit frames, palette, scale). Default seed: pick it by a stated rule, not by eye: the first seed in the task-eval block where the outcome matches the majority outcome for both agents (memory on succeeds, memory off fails), and print the task-eval success rates next to it so nobody mistakes one GIF for the whole story. The README must repeat that rule and those rates.
4. **`scripts/run_all.sh`**: the whole pipeline in order (collect → train none → train episodic → heads → belief → eval.run → eval.task → make_results → record), with timing per stage, `OMP_NUM_THREADS=4`. Do not run it end to end yourself unless every stage's time is already known to fit; report the sum of known stage times against the 45-minute budget.
5. **`README.md`**, one page, plain language, GIF at the top: what you are looking at in 3–4 sentences a non-expert follows; quick start (`uv sync`, then how to get checkpoints, then `uv run python -m demo.run`), stating honestly how long the first run takes on an M1 Air; the controls; how it works in a short paragraph (encoder, predictor, memory, planner); a small results table pulled from `RESULTS.md` (success with and without memory, memory gain); and an "Honest notes" section: the detour is an exploration policy; the GIF seed rule; the agent is told its own grid position; the floor has a faint position-revealing gradient; a small reconstruction term was needed for the latent to keep the key (pure JEPA dropped it); the memory gain is flat with detour length; the memory model trained fewer steps. Numbers in the README are copied by a script or a clearly marked generated block, not typed from memory.
6. Tests: belief-map assembly paints only held cells (an agent with empty memory shows only its current view); the decoder cannot receive gradients into the world model; `demo.run --headless-smoke` and `demo.record` run on a tiny configuration.

## Acceptance (the orchestrator reruns these)

```
uv run python -m brain.belief --ckpt checkpoints/wm_episodic.pt
uv run python -m brain.belief --ckpt checkpoints/wm_none.pt
uv run python -m demo.run --headless-smoke 150
uv run python -m demo.record
uv run pytest -q
```

Then Read `scratch/demo_smoke.png` and a few frames of the GIF yourself: three panels labelled and legible, the belief map filling in as the agent explores, the remembered key marked, memory-off visibly holding almost nothing.
