# M6b: does more predictor training make the light move?

Read `CLAUDE.md`, `plans/00-design.md`, `plans/m6-predictive.md`, `DECISIONS.md` (D17, D18), the M6 block of `RESULTS.md`, then `brain/world_model.py`, `brain/train.py`, `brain/memory.py`, `brain/light.py`, `eval/light.py`, `tests/test_m6.py`.

## The question

M6 ended negative: the light model's encoder sees the light (probe 0.98), but the predictor puts the light in its true next cell 1% of the time, although the direction is decodable from the predictor's own inputs (MLP probe 65%). Training stopped early (step 3088 of 3800) and was still improving. Two explanations:

- **Under-training:** more predictor steps fix it.
- **Objective / data / architecture limit:** they do not.

This experiment tells them apart as cheaply as possible. It is one experiment, not a tuning campaign.

## Build

1. **Cache latents.** Encode `data/light_train.npz` and `data/light_val.npz` once with the frozen encoder of `checkpoints/wm_light_episodic.pt`. Keep the cache in `scratch/` (gitignored), float16 or float32, within the memory budget.
2. **Fine-tune the predictor only**, `python -m brain.finetune_predictor` (new file). Encoder frozen, its weights byte-identical afterwards (assert this). Start from the existing predictor weights. Same prediction loss as training: one-step MSE + 0.5 × 3-step rollout MSE, with the same episodic memory reads as `brain/train.py` (targets are the cached latents; SIGReg and the content term act on the encoder and drop out, say so). Same optimiser family and batch size ≤ 256. Total wall clock for training **under 15 minutes**, with the guard measured, not assumed. Write `checkpoints/wm_light_episodic_ft.pt` (gitignored; add the ignore rule). Do **not** overwrite `checkpoints/wm_light_episodic.pt`.
3. **Curve during fine-tuning.** At step 0 and at about 6 further evenly spaced points, on a fixed val subset, log: val one-step MSE; and the M6 "predictor next light" check (light probe applied to the predicted next latent: true next cell / old cell / no light), **split by agent stayed vs moved**. Use the existing light probe, trained on the frozen encoder's latents, unchanged. Step 0 must reproduce the M6 numbers; if it does not, stop and report.
4. **Data check (no training needed).** Count the training steps where the light is visible in both context frames and the next frame, split by STAY vs move. Memory slots are stepped with STAY; if STAY-with-light examples are rare, that is a data explanation and must be reported with the number.
5. **Re-evaluate** with the fine-tuned predictor: `python -m eval.light --ckpt checkpoints/wm_light_episodic_ft.pt --out results/light_ft.json` (add the flags; defaults unchanged, `results/light.json` untouched). Same metrics, bins, bootstrap and bars as M6: where-is-the-light static vs predictive vs last-seen vs oracle-dynamics, stepped-slot persistence at k = 1/5/10/20, drift of light-free slots, the sanity gate.
6. **Report.** `scripts/make_results.py` gains an "M6b" section generated from `results/light_ft.json` (and the curve JSON), with its own "Read this first" block and a before/after table. Only shown when the file exists.
7. **Tests.** Encoder unchanged by fine-tuning (tiny synthetic run); eval flags leave the default output path alone. The existing strict xfail in `tests/test_m6.py` and its assertion stay exactly as they are (it loads the original checkpoint). If the fine-tuned checkpoint does move the light, add a separate test for that checkpoint, skipped when absent.

## Rules

- Milestones 1–5 artifacts are frozen: the six shipped checkpoints, `checkpoints/MANIFEST.json`, `results/*.json` already present, `assets/demo.gif`, README blocks. The orchestrator recorded their sha256 before this task and will compare.
- The bars are M6's, unchanged: predictive beats static with non-overlapping 95% CIs in the 3–5 and 6–10 bins; static and predictive agree at 0 steps away. No new bins, metrics or probes chosen after seeing results.
- One loss, one run. If it fails, do not start trying loss reweightings, bigger predictors or new data. You may propose the next experiment in your report.
- Either outcome is a result. State which explanation the evidence supports and how strongly; say what the experiment cannot tell (e.g. fine-tuning on a frozen encoder is not the same as longer joint training).
- No git commits. `OMP_NUM_THREADS=4`. Do not edit `PROGRESS.md` or `DECISIONS.md`.

## Acceptance (the orchestrator reruns these)

```
uv run python -m brain.finetune_predictor
uv run python -m eval.light --ckpt checkpoints/wm_light_episodic_ft.pt --out results/light_ft.json
uv run python scripts/make_results.py
uv run pytest -q
```

## Report back

Wall-clock times; the curve table (stayed / moved, true cell / old cell / none, per checkpoint); the data counts from step 4; the before/after where-is-the-light table with CIs; both M6 bars PASS/FAIL; your verdict on under-training vs limit; files added or changed; anything you were unsure about.
