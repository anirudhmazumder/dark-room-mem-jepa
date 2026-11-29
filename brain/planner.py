"""CEM planner in latent space (M4).

Given the current context (last two latents, the action between them, the agent's
own grid pose and step counter) and a memory to read, the planner searches over
action sequences by imagining them with the frozen world model and scoring the
imagined latents with the key detector's goal score (``brain.heads``).

Imagination (:func:`imagine`) is ``WorldModel.rollout`` from the current context.
Before imagined step k the planner reads memory at the imagined pose ``pose_k``
(ages measured from imagined time ``t + k``), and then dead-reckons the next pose:
``pose_{k+1} = pose_k + delta(a_k)`` if the moved head says the move succeeds from
the current (imagined) latent, else ``pose_k``. Memory is never written during
imagination. Nothing about the map enters: the only geometry used is the grid
size constant the memory already uses (poses are clamped to the grid).

Search: categorical CEM over ``horizon`` decisions, each held for ``repeat``
imagined steps (so the imagined length is ``horizon * repeat``). Score =
discounted sum over imagined steps of the goal score. Ties (e.g. no key anywhere
in imagination, the usual case without memory) are broken by tiny seeded noise,
so the executed action is then a uniformly random first action. Every random
number comes from a per-episode ``torch.Generator``, so an episode's plan does not
depend on which other episodes share the batch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from brain.memory import GRID_SIZE

N_ACTIONS = 5
# (dx, dy) per action: up, down, left, right, stay (same as game.dark_room.ACTION_DELTAS).
ACTION_DELTAS = torch.tensor([(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)], dtype=torch.long)


@dataclass
class PlannerConfig:
    horizon: int = 12         # decisions per plan
    repeat: int = 1           # imagined steps per decision
    population: int = 64      # candidate sequences per CEM iteration (per episode)
    iters: int = 2            # CEM iterations
    elites: int = 8
    smoothing: float = 0.2    # new probs = (1 - s) * elite freq + s * old probs
    discount: float = 0.95
    tie_noise: float = 1e-5   # seeded uniform noise added to scores to break ties randomly
    max_rows: int = 2048      # candidate rollouts evaluated at once (batched eval only; no effect on results)

    @property
    def steps(self) -> int:
        return self.horizon * self.repeat

    def to_dict(self) -> dict:
        return asdict(self)


def imagine(world_model, heads, z_ctx: torch.Tensor, a_ctx: torch.Tensor, ctx_valid: torch.Tensor,
            pose: torch.Tensor, t: torch.Tensor, actions: torch.Tensor, memory=None,
            index: torch.Tensor | None = None):
    """Roll candidate action sequences out in imagination.

    Args:
        z_ctx ``[N, 2, D]``, a_ctx ``[N, 1]``, ctx_valid ``[N, 2]``: context per candidate.
        pose ``[N, 2]`` long: the agent's current grid pose; t ``[N]`` long: current step.
        actions ``[N, S]`` long.
        memory: an ``EpisodicMemory`` to read (``read_shared``) or None (no memory tokens).
        index ``[N]``: which of the memory's episodes each candidate reads.
    Returns:
        z ``[N, S, D]`` imagined latents, poses ``[N, S + 1, 2]`` dead-reckoned poses
        (``poses[:, k]`` is the pose memory was read at for imagined step k).
    """
    dev = z_ctx.device
    deltas = ACTION_DELTAS.to(dev)
    S = actions.shape[1]
    poses = [pose.long()]

    def advance(k, z_now):
        a = actions[:, k]
        moved = heads.p_moved(z_now, a) > 0.5
        nxt = poses[-1] + deltas[a] * moved[:, None].long()
        poses.append(nxt.clamp(0, GRID_SIZE - 1))

    if memory is None:
        z = _rollout_no_mem(world_model, z_ctx, a_ctx, ctx_valid, actions, advance)
        return z, torch.stack(poses, 1)

    def mem_fn(k, z_now):
        tok, mask = memory.read_shared(poses[k], t + k, index)
        advance(k, z_now)
        used = mask.any(0)                                   # [13]: slot filled for any candidate
        if not bool(used.any()):
            # Every slot empty (e.g. memory switched off): a fully masked read gets zero
            # attention weight, so it equals reading no tokens. Take the cheaper K = 0 path.
            return None, None
        if not bool(used.all()):
            # Drop slots that are empty for every candidate: masked tokens get zero
            # attention weight, so this is the same computation on fewer tokens.
            return tok[:, used], mask[:, used]
        return tok, mask

    z = world_model.rollout(z_ctx, a_ctx, actions, ctx_valid=ctx_valid, mem_fn=mem_fn)
    return z, torch.stack(poses, 1)


def _rollout_no_mem(world_model, z_ctx, a_ctx, ctx_valid, actions, advance):
    def mem_fn(k, z_now):
        advance(k, z_now)
        return None, None
    return world_model.rollout(z_ctx, a_ctx, actions, ctx_valid=ctx_valid, mem_fn=mem_fn)


def sequence_scores(heads, z_imag: torch.Tensor, discount: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``[N, S, D] -> (scores [N], goal [N, S])``: discounted sum of the goal score."""
    g = heads.goal_score(z_imag)
    w = discount ** torch.arange(g.shape[1], device=g.device, dtype=g.dtype)
    return (g * w).sum(-1), g


class CEMPlanner:
    def __init__(self, world_model, heads, cfg: PlannerConfig | None = None):
        self.wm = world_model
        self.heads = heads
        self.cfg = cfg or PlannerConfig()

    @torch.no_grad()
    def plan(self, z_ctx, a_ctx, ctx_valid, pose, t, memory, index, generators) -> dict:
        """Plan for ``B`` episodes, in chunks of episodes so at most ``max_rows`` candidate
        rollouts run at once (memory: an 8 GB machine swaps on ~40k-row rollouts).
        Chunking does not change any episode's result (per-episode random streams)."""
        B = z_ctx.shape[0]
        per = max(1, self.cfg.max_rows // self.cfg.population)
        if B <= per:
            return self._plan(z_ctx, a_ctx, ctx_valid, pose, t, memory, index, generators)
        outs = []
        for s in range(0, B, per):
            sl = slice(s, s + per)
            outs.append(self._plan(z_ctx[sl], a_ctx[sl], ctx_valid[sl], pose[sl], t[sl], memory,
                                   None if index is None else index[sl], generators[sl]))
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}

    def _plan(self, z_ctx, a_ctx, ctx_valid, pose, t, memory, index, generators) -> dict:
        """Plan for ``B`` episodes at once.

        Args:
            z_ctx ``[B, 2, D]``, a_ctx ``[B, 1]``, ctx_valid ``[B, 2]``, pose ``[B, 2]``, t ``[B]``.
            memory: memory to read (or None); ``index [B]`` says which of its episodes each row is.
            generators: list of B ``torch.Generator`` (CPU), one per episode.
        Returns:
            dict with ``action [B]``, ``score [B]``, ``plan [B, S]`` (best step-level
            sequence), ``poses [B, S + 1, 2]`` and ``goal [B, S]`` of the best plan.
        """
        cfg = self.cfg
        dev = z_ctx.device
        B = z_ctx.shape[0]
        P, Hd, r = cfg.population, cfg.horizon, cfg.repeat
        probs = torch.full((B, Hd, N_ACTIONS), 1.0 / N_ACTIONS, device=dev)
        best_score = torch.full((B,), -float("inf"), device=dev)
        best_seq = torch.zeros(B, Hd, dtype=torch.long, device=dev)
        best_poses = best_goal = None
        rows = torch.arange(B, device=dev)
        rep = lambda x: x.repeat_interleave(P, 0)  # noqa: E731
        zc, ac, vc, pc, tc = rep(z_ctx), rep(a_ctx), rep(ctx_valid), rep(pose), rep(t)
        idx = rep(index) if index is not None else None
        for _ in range(cfg.iters):
            u = torch.stack([torch.rand(P, Hd, generator=g) for g in generators]).to(dev)       # [B, P, Hd]
            noise = torch.stack([torch.rand(P, generator=g) for g in generators]).to(dev)       # [B, P]
            cdf = probs.cumsum(-1)
            cdf[..., -1] = 1.0
            seq = torch.searchsorted(cdf[:, None].expand(B, P, Hd, N_ACTIONS).contiguous(),
                                     u[..., None]).squeeze(-1).clamp(max=N_ACTIONS - 1)          # [B, P, Hd]
            acts = seq.repeat_interleave(r, -1).reshape(B * P, Hd * r)
            z_im, poses_im = imagine(self.wm, self.heads, zc, ac, vc, pc, tc, acts, memory, idx)
            sc, goal_im = sequence_scores(self.heads, z_im, cfg.discount)
            sc = sc.reshape(B, P) + cfg.tie_noise * noise
            top = sc.topk(cfg.elites, dim=1).indices                                              # [B, E]
            elite = seq.gather(1, top[..., None].expand(-1, -1, Hd))                              # [B, E, Hd]
            freq = torch.nn.functional.one_hot(elite, N_ACTIONS).float().mean(1)                  # [B, Hd, 5]
            probs = (1 - cfg.smoothing) * freq + cfg.smoothing * probs
            it_best = sc.max(1)
            better = it_best.values > best_score
            best_score = torch.where(better, it_best.values, best_score)
            cand = seq[rows, it_best.indices]
            best_seq = torch.where(better[:, None], cand, best_seq)
            # Keep the imagined path and goal scores of the best candidate (for display),
            # instead of imagining the winning plan a second time.
            flat = rows * P + it_best.indices
            cp, cg = poses_im[flat], goal_im[flat]
            best_poses = cp if best_poses is None else torch.where(better[:, None, None], cp, best_poses)
            best_goal = cg if best_goal is None else torch.where(better[:, None], cg, best_goal)
        plan = best_seq.repeat_interleave(r, -1)
        return {"action": plan[:, 0], "score": best_score, "plan": plan, "poses": best_poses, "goal": best_goal}
