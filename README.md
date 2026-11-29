# Dark Room: a tiny world model that remembers

![Memory off (left) vs memory on (right), same room, same walk away from the key](assets/demo.gif)

<!-- BEGIN GENERATED: gif -->
_The GIF is one episode (seed 1200000 with a detour of at least 10 steps; it is the very first test episode), picked by a fixed rule: the first test episode where the memory agent reached the key and the no-memory agent did not (the majority outcome for both). Over all 300 test episodes the memory agent reached the key in 86% of them and the no-memory agent in 35%, so memory-off sometimes succeeds and memory-on sometimes fails._
<!-- END GENERATED: gif -->

## What you are looking at

A small agent is in a dark room. It can only see a 5×5 patch around itself, like a flashlight. It starts next to a gold key, then a random walk drags it away until the key has been out of sight for a while. Then it has to find its way back.

Each half of the GIF has three panels. **The real room** is for you; the agent never sees it. **What it sees** is its flashlight view. **What it remembers** is drawn from the information the agent is actually holding. On the left the agent has no memory, so it holds only its last two views and wanders. On the right it has a memory of every place it has stood, so it remembers where the key was and usually goes back (how often, with and without memory, is in the [results table](#results)).

## Quick start (M1 MacBook Air, 8 GB)

```bash
uv sync                          # installs Python 3.11 and the packages (a minute or two)
uv run python -m demo.run        # opens the live window within seconds
```

The trained models (about 8 MB) are included in `checkpoints/`, so nothing needs training first. To rebuild everything from scratch, run `bash scripts/run_all.sh`: it makes the data, trains both models, evaluates them and re-records the GIF in about 30 minutes, and it overwrites the included models.

**Controls:** `M` switches between the memory agent and the no-memory agent. `R` goes to the next room. Space pauses. `Esc` quits.

**What `M` does, exactly:** there are two separate agents, one with memory and one without. Both watch every step of the episode from the start. `M` chooses which one is in control and whose memory panel you see. Nothing is copied from one to the other, so each holds only what it would really have at that moment.

`uv run python -m demo.record` re-makes the GIF.

## How it works

- **Encoder:** a small neural network turns the 20×20-pixel flashlight view into a list of 64 numbers (a "latent").
- **Predictor:** given the latest latents and an action, it guesses the next latent. This is a JEPA-style world model: it learns mainly by predicting in latent space, plus a small term that rebuilds each view's cell colours (see Honest notes).
- **Memory:** every latent is filed under the grid cell where the agent was standing. When predicting, the agent reads back what it stored for the cells around it.
- **Planner:** before each step, the agent imagines 64 possible 12-step futures with its predictor, scores each one by how much the imagined views "look like standing on the key", and takes the first step of the best one.
- **Memory panel:** a small decoder turns each stored latent back into a 5×5 picture. It was trained afterwards, on frozen latents, with the game's true cell contents of training rooms as labels. It is only for drawing: it never trains or steers the agent. Floor is drawn in one colour for both rooms.

## Results

<!-- BEGIN GENERATED: numbers -->
**Does it get back to the key?** 300 test episodes (100 rooms x detours of at least 10, 20, 40 steps), 40 steps allowed, 95% intervals.

| agent | reached the key |
|---|---|
| memory ON (memory model) | 86% [82%, 89%] |
| memory OFF (no-memory model, what `M` switches to) | 35% [30%, 41%] |
| memory model with its memory emptied | 29% [24%, 34%] |
| random moves | 14% [11%, 18%] |

**Does memory help it predict?** When the agent walks back into a place it has seen before, the memory model's prediction error drops by 77%-78% compared with walking into a new place (revisit error 0.034 vs 0.155). For the no-memory model the drop is between -6% and +3%, i.e. about nothing, once the place is more than 2 steps back. This holds for every detour length from 3 to 41+ steps.

**Training:** no-memory model 6000 steps (8.6 min), memory model 3800 steps (11.1 min), 780,299 parameters each, on the laptop's GPU.

**Speed:** planning one step takes 86 ms on average on the CPU (p95 133 ms).

**Memory panel decoder** (held-out frames): memory model 99.7% per cell (rug/key cells 96.7%), no-memory model 100.0% per cell (rug/key cells 99.5%).

Full tables and caveats: [RESULTS.md](RESULTS.md).
<!-- END GENERATED: numbers -->

## Honest notes

- **The walk away from the key is not the agent's choice.** It is a momentum random walk that reads the game's wall layout to avoid bumping, takes a random action 15% of the time, never reads the key's position, is identical for every agent, and stops once the key has been out of view for at least 5 steps. Then the agent takes over.
- **The GIF is one chosen episode.** It was picked by the fixed rule stated under the GIF, not by eye. The success rates next to it are the real story: memory-off sometimes succeeds, and memory-on sometimes fails.
- **The agent is told its own grid position.** Its memory files views by position, and the game supplies that position. It is never told where the key, the walls or anything else are.
- **The floor gives away where you are.** The floor has a faint colour gradient, the same in every room. Without it, most views would be identical plain floor. A side effect is that any single view reveals the agent's position, so "the latent knows where it is" is easy here. The memory results rest on things that change per room: the key and the coloured rugs.
- **Not pure JEPA.** Trained only to predict the next latent, the model threw away the key and the rugs, because things entering view cannot be predicted. A small extra loss that rebuilds each view's cell colours (from pixels the agent saw) was needed to keep them.
- **The memory benefit does not grow with how long the agent was away.** The room never changes and memory never fades, so returning after 3 steps or 60 is the same problem. The gap over the no-memory model is large at every detour length beyond 2 steps.
- **The memory model got less training** (3,800 vs 6,000 steps), because each memory step is slower and every run must finish in 15 minutes. The handicap is on the memory model.
- **The "looks like the key" score is a small extra network** trained afterwards with the true key positions as labels, on frozen latents from training rooms only. It never trains the world model. The test rooms were never used for training.
- **One planner setting changed after the test rooms were first run:** the number of imagined futures was halved (128 to 64) for speed. Success barely moved (see [RESULTS.md](RESULTS.md) and `DECISIONS.md` D15).
- **Why memory-off still sometimes wins:** the walk stops soon after the key leaves view, so the key is usually close. A wandering agent often sees it again by chance, and then walks to it.
- **The live demo runs on the CPU, the evaluation ran batched on the GPU.** Tiny numerical differences can change an occasional episode. For the GIF episode, both outcomes match the evaluation.

More detail: `CLAUDE.md` (the plan), `DECISIONS.md` (every judgment call), `RESULTS.md` (all numbers, generated from `results/*.json`).
