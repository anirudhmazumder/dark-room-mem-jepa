# M2b: fixes from the M2 review (wall bumps, content in the latent)

Read `CLAUDE.md`, `plans/00-design.md`, `DECISIONS.md` (D8–D10 especially), `plans/m2-jepa.md`, and the M2 code you are changing (`data/collect.py`, `brain/world_model.py`, `brain/train.py`, `eval/probes.py`, `eval/m2_checks.py`).

## Why

The M2 reviewer approved the bars but found two things that block M3/M4:

1. **No wall bumps in the data.** The collector only ever picks free moves, so the predictor has never seen "move into a wall, nothing changes". The planner will imagine walking through walls.
2. **The latent drops per-episode content.** From the trained 48-dim z, "key anywhere in view" decodes at 0.65 balanced accuracy and rugs at 0.59–0.68, while the same encoder at random init keeps all of it (0.97+) and the trained encoder's own conv map keeps it (0.98+). Diagnosis: the JEPA loss rewards only what is predictable from (z, action); without memory, content entering on the leading edge is unpredictable, so the head learned to suppress it. Memory would then have nothing worth storing. The reviewer's probe script is at `/private/tmp/claude-501/-Users-masudip--claude-spares-spare-8zvDjD/311512b6-23fe-4805-a851-157ef14ec9b0/scratchpad/probe_content.py` if it is still there; reuse its labelling approach (rebuild each episode's map from the seed, read the true 5×5 view-cell codes).

## Build

1. **Collector**: in the exploration policy, with probability ≈ 0.05 per step take a uniformly random action out of all five (so some moves hit walls). Print the fraction of "move action but did not move" steps in the dataset stats; it should be a few percent. Recollect.
2. **Content term (D9)**: add to the world-model loss a small decoder from z to the observation's own per-cell mean colour (5×5×3 = 75 targets in [0,1], computed from the pixels the encoder just saw; no ground truth involved), trained jointly so it shapes the encoder. Linear or one hidden layer. Weight `--w-content` (start at 1.0 relative to the prediction MSE; tune only if the bars below demand it, and report what you tried). `--w-content 0` must reproduce the pure-JEPA recipe exactly. This decoder is part of training; it is separate from the M5 belief-map decoder, which stays gradient-free.
3. **Checks**: extend `eval/m2_checks.py` (and `eval/probes.py`) with content probes on frozen latents, disjoint fit/test episodes, balanced accuracy: key under agent, key in inner 3×3, key anywhere in view; rug present per cell averaged over centre / inner 8 / outer 16; rug colour among true rug cells; wall per cell. Report a linear and a small-MLP probe. New bars (linear or MLP, whichever is higher, stated in the JSON): key in inner 3×3 ≥ 0.90, key anywhere in view ≥ 0.90, rug present (inner 8) ≥ 0.90. Also add: a split of one-step MSE for "move action into wall" steps vs copy-last.
   - Fix: the train-time bar must be read from `results/train_<memory>.json` and be reported as `missing` (failing `all_pass`) if absent, never silently dropped.
   - Fix: `revisit` masks must count only moving re-entries with gap ≥ 2 (a stay is not a revisit).
4. Retrain `--memory none` with the new data and content term; all original M2 bars must still pass (they are unchanged), plus the new ones. Training still < 15 min.
5. Tests for the new pieces (content targets computed correctly from pixels on a hand-made image; `--w-content 0` leaves the loss equal to the old one; collector produces some wall bumps on a tiny run).

## Acceptance

```
uv run python -m data.collect
uv run python -m brain.train --memory none --out checkpoints/wm_none.pt
uv run python -m eval.m2_checks --ckpt checkpoints/wm_none.pt
uv run pytest -q
```

If the content bars cannot be met with a decoder this simple, report the numbers for each thing you tried (weights, linear vs one hidden layer) and stop; do not move the bars and do not switch to a different idea without saying so.
