# dark-room-mem-jepa — Dark Room: a JEPA world model that remembers (runs on a MacBook Air)

## What this is

The small, watchable companion to the research repo `latent-recall` (which runs at scale on FarmShare). Same idea, shrunk to a toy game that runs on an **M1 MacBook Air with 8 GB RAM**:

> An agent explores a dark room where it can only see a small flashlight window. Its brain is a tiny JEPA world model: an encoder turns what it sees into a latent, a predictor imagines what happens next for each action, and a planner picks actions by imagining ahead. Without memory, the agent forgets things the moment they leave its flashlight. With memory, it remembers where the key was and goes back for it.

The goal is a demo a non-expert understands in 30 seconds: **toggle memory off and the agent wanders; toggle it on and it goes straight back.** It should also be a faithful miniature of the research: same memory interface, same metric definitions, so ideas move between the two repos.

## Roles

- **Orchestrator (Fable):** plans, writes task briefs in `plans/`, launches subagents, validates by running things itself, keeps `PROGRESS.md` and `DECISIONS.md` up to date. **Does not write implementation code**; any code change, however small, goes to an implementer.
- **Implementers (Opus subagents):** build one scoped task each (`.claude/agents/implementer.md` if present; otherwise launch general subagents with `model: opus`).
- **Reviewer (Opus subagent, fresh context):** checks each milestone before it is marked done: runs the acceptance commands, looks for leakage (e.g., the model seeing true positions it should not), and confirms nothing was faked for the demo.
- Do not economize on tokens. Economize on the laptop: see the hardware budget.
- At the start of every session read `CLAUDE.md`, `PROGRESS.md`, `DECISIONS.md`.

## Hardware budget (hard limits)

- PyTorch with the MPS backend (fall back to CPU if an op is unsupported). Python 3.11 in a `uv` or `venv` environment; no conda requirement.
- Total trainable parameters under ~2M per model. Observations 32×32 or smaller crops.
- Every training run finishes in **under 15 minutes**; the whole pipeline (data → train → eval → demo) in under 45.
- Peak memory well under 4 GB: batch sizes ≤ 256, datasets stored as uint8 `.npz`, ≤ 1 GB on disk total.
- Set `OMP_NUM_THREADS=4`. Keep only final checkpoints.
- Anything that cannot meet these limits belongs in the FarmShare repo, not here.

## The game: "Dark Room"

`game/dark_room.py`, pure numpy, deterministic per seed, gym-style API.

- Grid world (~12×12) with one or two rooms and a doorway. Discrete actions: up, down, left, right, stay.
- **Partial view:** the agent sees only a small window around itself (e.g., 5×5 cells rendered to a 20×20 or 32×32 RGB image). Walls, floor tint per room, and objects are visible only inside the window.
- **Key and door:** a key appears somewhere at the start; the agent passes near it, then later must return to it (or bring it to a door). Episodes are generated so the key is out of view for a long stretch before it matters.
- **One moving thing (stretch):** a sliding block or blinking light with predictable off-screen motion, for the predictive-memory demo.
- Ground truth every step: agent position, object positions, visibility flags, steps since each object was last seen.
- Keyboard-playable (`python -m game.play`) so a human can try it first.

## The brain

`brain/`, PyTorch.

- **Encoder:** small CNN, image → latent `z` (32–64 dims).
- **Predictor:** small MLP or 2-layer transformer: (recent latents, action, memory tokens) → next latent.
- **Anti-collapse:** follow LeWM's recipe in miniature (next-latent prediction loss + a Gaussian regularizer on latents, SIGReg-style) so encoder and predictor train together from pixels. If that proves unstable at this size, fall back to an EMA target encoder and log the decision.
- **Memory**, with the same interface as the research repo:
  ```python
  class Memory(Protocol):
      def reset(self, batch_size): ...
      def write(self, z, pose, t): ...
      def read(self, z_query, pose_query, t) -> Tensor:  # [B, K, D] tokens
      def step(self, predictor, actions_or_none): ...  # optional, predictive memory
  ```
  Implement `none`, `episodic` (store every latent with position and time, read the k nearest by position), and, as a stretch, `predictive` (stored entries advanced by the predictor while unseen).
- **Pose:** the agent's grid position comes from the game (oracle pose) for v1. Dead-reckoning from actions is a stretch goal.
- **Planner:** CEM or random shooting over short action sequences in latent space, scoring imagined latents against the encoded goal (e.g., the latent of the frame showing the key). During imagination, memory reads use the imagined position.

## Visualization (the part people see)

`demo/run.py`, a pygame window (or matplotlib animation if pygame is a hassle), with three panels side by side:
1. **The true map** (for the audience only; the agent never sees it).
2. **What the agent sees:** its flashlight window.
3. **What the agent remembers:** a belief map. Train a small decoder or probe *after* the world model is trained, on frozen latents/memory, to render where the agent thinks things are. It is a visualization tool only and must never feed gradients into the world model.

Controls: `M` toggles memory on/off live, `R` resets with a new seed, space pauses. Also `demo/record.py` writes side-by-side GIFs/MP4s (memory off vs. on, same seed) for sharing.

## Mini-eval (same definitions as the research repo)

`eval/`, run with `python -m eval.run`:
- **Revisit memory gain:** prediction error on returning to a place vs. a gap-matched control that does not return (`MG = E_ctrl − E_rev`, positive means it remembers), as a function of detour length.
- **Memory horizon:** a linear probe recovering the key's position vs. steps since it was last seen.
- **Task success:** how often the agent reaches the key within N steps, memory off vs. on, over ≥ 50 seeds.
- **Sanity check (must pass before anything else counts):** copy-last-latent gives `MG ≈ 0`; an oracle memory gives clearly positive `MG`.

`RESULTS.md` is generated by a script from saved metrics files, never typed by hand.

## Milestones

1. **Playable game:** keyboard play works; ground truth logged; unit tests pass.
2. **Data + JEPA without memory:** random/exploratory trajectories with frequent revisits (without revisits in the data, memory never helps); world model trains in < 15 min; latents don't collapse; probes show the latent knows where the agent is.
3. **Memory:** episodic memory added; mini-eval shows positive memory gain that grows with detour length, while the no-memory model does not.
4. **Planning agent:** CEM planner reaches the key; success rate memory-on clearly above memory-off.
5. **Demo:** three-panel live window with the `M` toggle; side-by-side GIF; one-page `README.md` explaining it in plain language with the GIF at the top.
6. **Stretch:** predictive memory with the moving block (static memory points where it was, predictive memory where it is now).

A milestone is done only when the orchestrator has run its acceptance commands itself and a reviewer subagent has approved it.

## Rules

- Never fake the demo: no scripted agent paths, no reading true positions inside the brain, no cherry-picked seeds without saying so in the README.
- Fix bugs at the root; never weaken a test or a metric to make something pass.
- Keep it simple: a newcomer should be able to `git clone`, run one setup command and `python -m demo.run`, and see the agent within 10 minutes.