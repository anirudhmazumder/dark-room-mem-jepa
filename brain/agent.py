"""The planning agent (M4): world model + memory + heads + CEM planner.

One class used by the task eval (``eval.task``) and the demo. It receives only
the agent's observation (the 20x20 flashlight view), its own grid pose (oracle
pose, v1) and the action it last took. It never receives the key position, the
map, walkability, or anything else from the game's ``info``.

Usage (one episode)::

    agent = Agent.from_checkpoints("checkpoints/wm_episodic.pt", use_memory=True)
    agent.reset(seed=0)
    obs, info = env.reset()
    agent.observe(obs, info["agent_pos"])          # pose only; never pass info itself
    while True:
        a = agent.act()
        obs, r, term, trunc, info = env.step(a)
        agent.observe(obs, info["agent_pos"])        # the action defaults to the one act() chose
        ...

Several episodes at once: ``reset(seeds=[...])``, then ``observe(obs [B, 20, 20, 3],
poses [B, 2], actions [B] or None)`` and ``act(active=mask) -> actions [B]``.
Each episode has its own random stream, so its actions do not depend on the
other episodes in the batch.

Memory switch: ``use_memory`` controls reads (when off, planning reads no memory
tokens, which for the episodic predictor is exactly the same as reading an empty
memory: masked tokens get zero attention weight; ``tests/test_m4.py``) and ``write_memory`` controls writes (defaults to ``use_memory``). The eval's
"toggle off" agent is the episodic model with both off from the start, i.e. its
memory stays empty. A demo that toggles memory live can keep ``write_memory=True``
so switching on again recalls what was seen while it was off.
"""

from __future__ import annotations

import time

import numpy as np

import brain.device  # noqa: F401  (sets OMP / MPS-fallback env vars before torch import)

import torch  # noqa: E402

from brain.heads import Heads, default_heads_path  # noqa: E402
from brain.memory import EpisodicMemory  # noqa: E402
from brain.planner import CEMPlanner, PlannerConfig  # noqa: E402
from brain.world_model import WorldModel  # noqa: E402

STAY = 4


class Agent:
    def __init__(self, world_model: WorldModel, heads: Heads, planner_cfg: PlannerConfig | None = None,
                 use_memory: bool = True, write_memory: bool | None = None, device=None,
                 cpu_threads: int | None = 4):
        # cpu_threads: intra-op threads while planning on CPU (restored afterwards; None
        # leaves torch's setting). Measured on an M1 Air, population 64: 4 threads ~70 ms
        # per act(), 1 thread ~85 ms; both show occasional 0.5-1.5 s stalls when the
        # machine is swapping, which no thread setting removed.
        self.cpu_threads = cpu_threads
        self.device = torch.device(device) if device is not None else next(world_model.parameters()).device
        self.wm = world_model.to(self.device).eval()
        self.heads = heads.to(self.device).eval()
        for p in list(self.wm.parameters()) + list(self.heads.parameters()):
            p.requires_grad_(False)
        self.has_memory = self.wm.config["memory"] == "episodic"
        self.use_memory = bool(use_memory) and self.has_memory
        self.write_memory = self.use_memory if write_memory is None else (bool(write_memory) and self.has_memory)
        self.planner = CEMPlanner(self.wm, self.heads, planner_cfg or PlannerConfig())
        self.plan_seconds = []          # wall-clock of every act() call
        self.last_plan = None
        self.B = 0

    @classmethod
    def from_checkpoints(cls, wm_path: str, heads_path: str | None = None, planner_cfg: PlannerConfig | None = None,
                         use_memory: bool = True, write_memory: bool | None = None, device=None,
                         cpu_threads: int | None = 4) -> "Agent":
        # One episode at a time (the demo) is ~2.5x faster on CPU than on MPS at this
        # model size (kernel-launch bound); large batches (the eval) are faster on MPS.
        device = torch.device(device) if device is not None else torch.device("cpu")
        wm = WorldModel.load(wm_path)
        heads = Heads.load(heads_path or default_heads_path(wm_path))
        return cls(wm, heads, planner_cfg, use_memory, write_memory, device, cpu_threads)

    # ------------------------------------------------------------------ #
    def reset(self, seed: int | None = None, seeds=None) -> None:
        """Start ``len(seeds)`` episodes (or one, with ``seed``). Seeds the planner's random streams."""
        self.single = seeds is None
        if seeds is None:
            seeds = [0 if seed is None else seed]
        self.B = B = len(seeds)
        self.generators = [torch.Generator().manual_seed(int(s)) for s in seeds]
        D = self.wm.config["z_dim"]
        self.z_hist = torch.zeros(B, 2, D, device=self.device)
        self.a_prev = torch.full((B, 1), STAY, dtype=torch.long, device=self.device)
        self.valid = torch.zeros(B, 2, dtype=torch.bool, device=self.device)
        self.pose = torch.zeros(B, 2, dtype=torch.long, device=self.device)
        self.t = torch.full((B,), -1, dtype=torch.long, device=self.device)
        self.pending = None
        self.memory = None
        if self.has_memory:
            self.memory = EpisodicMemory()
            self.memory.reset(B, self.device)
        self.last_plan = None

    @torch.no_grad()
    def observe(self, obs, pose, action=None, active=None) -> None:
        """Take in the newest view and the agent's own pose.

        Args:
            obs: ``[20, 20, 3]`` or ``[B, 20, 20, 3]`` uint8 flashlight view(s).
            pose: ``(x, y)`` or ``[B, 2]`` the agent's own grid position.
            action: the action that led to this view (``None`` at the episode start,
                or to use the action ``act()`` last returned).
            active: optional ``[B]`` bool; rows that are False are left untouched
                (episodes that already ended, or ragged batches).
        """
        o = torch.as_tensor(np.asarray(obs), device=self.device)
        if o.dim() == 3:
            o = o[None]
        p = torch.as_tensor(np.asarray(pose), device=self.device).long().reshape(self.B, 2)
        upd = (torch.ones(self.B, dtype=torch.bool, device=self.device) if active is None
               else torch.as_tensor(np.asarray(active), device=self.device).bool())
        z = self.wm.encode(o)                                              # [B, D]
        first = self.t < 0
        if action is None and self.pending is not None:
            action = self.pending
        if action is not None:
            a = torch.as_tensor(np.asarray(action), device=self.device).long().reshape(self.B)
            self.a_prev = torch.where((first | ~upd)[:, None], self.a_prev, a[:, None])
        self.pending = None
        u2 = upd[:, None]
        self.z_hist = torch.where(u2[..., None], torch.stack([self.z_hist[:, 1], z], 1), self.z_hist)
        self.valid = torch.where(u2, torch.stack([self.valid[:, 1] & ~first, torch.ones_like(first)], 1), self.valid)
        self.pose = torch.where(u2, p, self.pose)
        self.t = self.t + upd.long()
        if self.has_memory and self.write_memory:
            # Rows not updated re-write their newest latent at their pose and step:
            # identical to what that slot already holds, so this is a no-op for them.
            self.memory.write(self.z_hist[:, 1], self.pose, self.t)

    @torch.no_grad()
    def act(self, active=None):
        """Plan (MPC: re-plan every step) and return the first action.

        ``active``: optional ``[B]`` bool; only those episodes are planned for
        (others get ``STAY``). Returns an ``int`` for a single episode, else ``[B]`` int64.
        """
        t0 = time.perf_counter()
        prev_threads = None
        if self.device.type == "cpu" and self.cpu_threads:
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(self.cpu_threads)
        try:
            a = self._act(active)
        finally:
            if prev_threads is not None:
                torch.set_num_threads(prev_threads)
        self.pending = a.copy()
        self.plan_seconds.append(time.perf_counter() - t0)
        return int(a[0]) if self.single else a

    def _act(self, active):
        if active is None:
            idx = torch.arange(self.B, device=self.device)
        else:
            idx = torch.as_tensor(np.flatnonzero(np.asarray(active)), device=self.device)
        acts = torch.full((self.B,), STAY, dtype=torch.long, device=self.device)
        if len(idx):
            mem = self.memory if (self.has_memory and self.use_memory) else None
            gens = [self.generators[int(i)] for i in idx]
            out = self.planner.plan(self.z_hist[idx], self.a_prev[idx], self.valid[idx], self.pose[idx],
                                    self.t[idx], mem, idx, gens)
            acts[idx] = out["action"]
            self.last_plan = {k: v.cpu() for k, v in out.items()} | {"index": idx.cpu()}
        return acts.cpu().numpy()
