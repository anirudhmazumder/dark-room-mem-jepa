# M3: episodic memory + mini-eval

Read `CLAUDE.md`, `plans/00-design.md`, `DECISIONS.md`, and skim what M2 built (`brain/`, `data/collect.py`, `eval/probes.py`, `eval/m2_checks.py`, `results/m2_checks.json`). Do not change M2 behaviour for `--memory none` beyond what this brief needs; the no-memory checkpoint must stay reproducible.

## Build

1. **`brain/memory.py`: `EpisodicMemory`** implementing the `Memory` Protocol.
   - One slot per grid cell: `write(z, pose, t)` stores the latent seen while standing on that cell, overwriting an older entry for the same cell (so standing still does not flood the memory with duplicates).
   - `read(z_query, pose_query, t)` returns the stored entries within Manhattan distance 2 of the query pose (at most 13), as tokens `[z_stored, dx, dy, age]` padded to fixed K with a mask. The query pose is the agent's pose at step t (oracle pose); nothing else from the game enters the brain.
   - Stored latents are detached. Online use (step by step, for the planner and demo) and batched training use (whole sequences at once) must give the same tokens; write a test that checks this on random episodes.
   - What is in memory when predicting step t+1: everything written at steps ≤ t, including the current step.
2. **Training**: `python -m brain.train --memory episodic --out checkpoints/wm_episodic.pt` on the same data, same budget (< 15 min, < 2M params). Same encoder/predictor classes as the no-memory model; only the memory differs.
3. **`eval/`**, run by `python -m eval.run` (loads both checkpoints and `data/val.npz`, writes `results/memory_gain.json`, `results/memory_horizon.json`, `results/sanity.json`; each JSON carries the config, sample counts and bootstrap 95% CIs):
   - **Revisit memory gain** as defined in the design contract. Both the revisit steps and the control steps are restricted to steps where the agent actually moved. Control steps enter a never-before-visited cell and are matched to revisit steps on time index (same bin of t). Bins of detour length g: 1–2, 3–5, 6–10, 11–20, 21–40, 41+. Report `E_rev`, `E_ctrl`, `MG` per bin for four predictors: `none`, `episodic`, `copy_last`, `oracle`.
   - **Sanity gate**: `copy_last` predicts ẑ_{t+1} = z_t. `oracle` predicts ẑ_{t+1} = the latent stored the last time the agent stood on the cell it is about to enter (falls back to copy-last on first visits). Use the episodic model's encoder for both. Gate passes when copy-last MG is ≈ 0 (CI contains 0, or |MG| under 10% of the oracle's) and oracle MG is clearly positive (CI excludes 0) in every bin with enough samples. `eval.run` exits non-zero and says so loudly if the gate fails; the other numbers do not count until it passes. If the gate fails, the likely cause is the control matching, not the models: diagnose that first.
   - **Memory horizon**: fit one linear probe per model, on that model's frozen latents, mapping a latent to "is the key in this view, and at which of the 25 offsets". The model's key belief at step t is the probe applied to every latent the model still has: for `none`, the latents in its H-step context; for `episodic`, the context plus every stored memory slot (each gives a vote for an absolute cell via its stored pose + decoded offset; take the most confident vote). Score = predicted key cell equals true key cell, as a function of steps since the key was last seen (bins 0, 1–2, 3–5, 6–10, 11–20, 21–40, 41+), over steps where the key has been seen at least once. Probe fitted on a split of episodes, scored on the held-out split.
4. **`scripts/make_results.py`**: reads `results/*.json` and writes `RESULTS.md` (tables + one or two matplotlib PNGs under `results/figs/`). Never hand-type numbers. Each later milestone will add a section.
5. Tests: memory read/write semantics, batched-vs-online equivalence, the metric code on a hand-built toy episode where the right answer is known (including that a perfect-memory predictor gets MG > 0 and copy-last gets MG = 0 on a constructed case).

## Hazards the M2 reviewer flagged (handle each, say how)

- `train.py` samples short windows, but episodic memory at step t needs every frame from the episode start. Encode the episode prefix without gradient (stored latents are detached anyway) and say what it costs in time; if it is too slow, sample windows that start at t = 0 with varying length, or cache prefix latents and refresh them periodically, and report which.
- Memory tokens for predicting step t+1 contain only frames ≤ t. Write a test that would fail if the target frame leaked in.
- The rollout loss term currently rolls out without memory. For the memory model, rollouts must read memory at each rolled-out step (the pose during a training rollout is the true pose; say so). Keep the loss weights identical between the two models.
- `predict_episodes` has no memory argument; the eval needs a memory-aware path.
- A revisit is a *moving* re-entry with gap ≥ 2. A stay is not a revisit.
- Both models are trained with the content term from M2b (D9), same weight.

## Ablation to run once and record (not a bar)

Train the episodic model with `--w-content 0` (pure JEPA with memory from the start), `--out checkpoints/ablate_pure_episodic.pt`, run the content probes on it, write `results/ablation_pure_jepa_memory.json`, then delete the checkpoint. The question: does having memory make content worth encoding on its own? One run, default settings, no tuning.

## Acceptance (the orchestrator reruns these)

```
uv run python -m brain.train --memory episodic --out checkpoints/wm_episodic.pt
uv run python -m eval.run
uv run python scripts/make_results.py
uv run pytest -q
```

Bars: sanity gate passes; episodic MG positive with CI excluding 0 in every bin from 3–5 upward, including 41+; no-memory MG beyond its context length is near 0 and far below episodic; memory horizon for episodic stays high at 21–40 and 41+ while no-memory drops to chance once the key leaves its context. Report honestly whether MG grows, stays flat or shrinks with detour length; that is a finding, not something to tune toward. If a bar is missed, report real numbers and a diagnosis; do not move the bar.
