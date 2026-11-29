"""Memory modules (same interface as the research repo).

A memory token is ``[z_stored (Z_DIM), dx, dy, age]`` where ``(dx, dy)`` is the
stored pose relative to the query pose and ``age = t - t_stored``; the predictor
projects it linearly (``Predictor.mem_proj``). Use :func:`make_memory_tokens` so
every memory class scales the geometric features the same way.

M2 implemented :class:`NoMemory`; M3 adds :class:`EpisodicMemory` (one slot per
grid cell, read = the stored entries within Manhattan distance 2 of the query
pose) plus batched helpers that build exactly the same tokens for whole
sequences at once (training / eval). M6 adds :class:`PredictiveMemory`
(episodic slots that the predictor advances in time while they are not
being overwritten).

Every memory exposes ``read_with_mask(z_query, pose_query, t) -> (tokens, mask)``;
``read`` returns the tokens only (the Protocol's signature) and leaves the mask
in ``self.last_mask``.
"""

from __future__ import annotations

from typing import Protocol

import torch

from brain.encoder import Z_DIM

POSE_SCALE = 10.0      # grid is 12 cells wide: dx, dy -> roughly [-1, 1]
AGE_SCALE = 100.0      # episodes are ~100 steps: age -> roughly [0, 1]
MEM_TOKEN_DIM = Z_DIM + 3


def make_memory_tokens(z_stored: torch.Tensor, rel_pose: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
    """Build ``[B, K, MEM_TOKEN_DIM]`` tokens.

    Args:
        z_stored: ``[B, K, Z_DIM]`` stored latents.
        rel_pose: ``[B, K, 2]`` stored pose minus query pose, in cells.
        age: ``[B, K]`` steps since each entry was written.
    """
    return torch.cat([z_stored, rel_pose.float() / POSE_SCALE, age.float()[..., None] / AGE_SCALE], dim=-1)


class Memory(Protocol):
    def reset(self, batch_size: int) -> None: ...
    def write(self, z: torch.Tensor, pose: torch.Tensor, t: int | torch.Tensor) -> None: ...
    def read(self, z_query: torch.Tensor, pose_query: torch.Tensor, t: int | torch.Tensor) -> torch.Tensor:
        """Return ``[B, K, MEM_TOKEN_DIM]`` tokens (K may be 0)."""
        ...
    def step(self, predictor, actions_or_none) -> None: ...  # optional (predictive memory)


class NoMemory:
    """The memory-less baseline: stores nothing, reads ``[B, 0, MEM_TOKEN_DIM]``."""

    name = "none"

    def __init__(self, token_dim: int = MEM_TOKEN_DIM):
        self.token_dim = token_dim
        self.batch_size = 0

    def reset(self, batch_size: int) -> None:
        self.batch_size = batch_size

    def write(self, z, pose, t) -> None:
        return None

    def read_with_mask(self, z_query: torch.Tensor, pose_query, t):
        B = z_query.shape[0]
        return (z_query.new_zeros(B, 0, self.token_dim),
                torch.zeros(B, 0, dtype=torch.bool, device=z_query.device))

    def read(self, z_query: torch.Tensor, pose_query, t) -> torch.Tensor:
        tok, self.last_mask = self.read_with_mask(z_query, pose_query, t)
        return tok

    def step(self, predictor, actions_or_none) -> None:
        return None


# --------------------------------------------------------------------------- #
# Episodic memory
# --------------------------------------------------------------------------- #
READ_RADIUS = 2
# Fixed read order: all (dx, dy) with |dx| + |dy| <= 2, sorted by (distance, dy, dx).
READ_OFFSETS = sorted(((dx, dy) for dy in range(-READ_RADIUS, READ_RADIUS + 1)
                       for dx in range(-READ_RADIUS, READ_RADIUS + 1) if abs(dx) + abs(dy) <= READ_RADIUS),
                      key=lambda o: (abs(o[0]) + abs(o[1]), o[1], o[0]))
K_EPISODIC = len(READ_OFFSETS)          # 13
GRID_SIZE = 12                          # game grid side including the wall ring (plans/00-design.md)


def _offsets(device) -> torch.Tensor:
    return torch.tensor(READ_OFFSETS, dtype=torch.long, device=device)     # [13, 2] (dx, dy)


class EpisodicMemory:
    """One slot per grid cell: the latest latent seen while standing on that cell.

    * ``write(z, pose, t)`` stores ``z`` (detached) in the slot of ``pose``,
      overwriting an older entry for the same cell (standing still does not
      flood the memory).
    * ``read_with_mask(z_query, pose_query, t)`` returns the 13 slots at
      Manhattan distance <= 2 of ``pose_query`` in the fixed order
      ``READ_OFFSETS`` as ``[B, 13, MEM_TOKEN_DIM]`` tokens
      ``[z_stored, dx, dy, age]`` (``dx, dy`` = stored pose minus query pose =
      the offset; ``age = t - t_stored``) and a ``[B, 13]`` mask, True where the
      slot has been written. Empty / off-grid slots are zero tokens, mask False.

    The query pose is the agent's pose at step t (oracle pose in v1). What is in
    memory when predicting step t+1 is everything written at steps <= t,
    including the current step: call ``write`` for step t before ``read``.
    ``batched_episodic_tokens`` builds the same tokens for whole sequences.
    """

    name = "episodic"

    def __init__(self, grid_size: int = GRID_SIZE, token_dim: int = MEM_TOKEN_DIM):
        self.grid_size = grid_size
        self.token_dim = token_dim
        self.z_dim = token_dim - 3
        self.batch_size = 0
        self.z = None
        self.t_written = None

    def reset(self, batch_size: int, device=None) -> None:
        G = self.grid_size
        self.batch_size = batch_size
        self.z = torch.zeros(batch_size, G * G, self.z_dim, device=device)
        self.t_written = torch.full((batch_size, G * G), -1, dtype=torch.long, device=device)

    def _bt(self, t, device) -> torch.Tensor:
        t = torch.as_tensor(t, dtype=torch.long, device=device)
        return t.expand(self.batch_size) if t.dim() == 0 else t

    def write(self, z: torch.Tensor, pose: torch.Tensor, t) -> None:
        if self.z is None or self.z.device != z.device:
            if self.z is None:
                self.reset(z.shape[0], z.device)
            else:
                self.z, self.t_written = self.z.to(z.device), self.t_written.to(z.device)
        pose = torch.as_tensor(pose, device=z.device).long()
        cell = pose[:, 1] * self.grid_size + pose[:, 0]
        b = torch.arange(self.batch_size, device=z.device)
        self.z[b, cell] = z.detach().to(self.z.dtype)
        self.t_written[b, cell] = self._bt(t, z.device)

    def read_with_mask(self, z_query: torch.Tensor, pose_query: torch.Tensor, t):
        dev = z_query.device
        G = self.grid_size
        B = z_query.shape[0]
        assert B == self.batch_size, f"memory holds batch {self.batch_size}, query has {B}"
        pose_query = torch.as_tensor(pose_query, device=dev).long()
        off = _offsets(dev)
        cells_xy = pose_query[:, None, :] + off[None]                       # [B, 13, 2]
        inside = ((cells_xy >= 0) & (cells_xy < G)).all(-1)
        cell = (cells_xy[..., 1].clamp(0, G - 1) * G + cells_xy[..., 0].clamp(0, G - 1))
        b = torch.arange(B, device=dev)[:, None]
        tw = self.t_written.to(dev)[b, cell]
        mask = inside & (tw >= 0)
        zs = self.z.to(dev)[b, cell] * mask[..., None]
        age = (self._bt(t, dev)[:, None] - tw) * mask
        rel = off[None].expand(B, -1, -1) * mask[..., None]
        return make_memory_tokens(zs, rel, age), mask

    def read(self, z_query: torch.Tensor, pose_query, t) -> torch.Tensor:
        tok, self.last_mask = self.read_with_mask(z_query, pose_query, t)
        return tok

    def read_shared(self, pose_query: torch.Tensor, t, index: torch.Tensor):
        """Read for many queries against the memories of a few episodes (M4 planner).

        Query ``n`` reads episode ``index[n]``'s memory at ``pose_query[n]`` with
        ages measured from ``t[n]`` (or a scalar ``t``). Returns the same
        ``(tokens [Q, 13, MEM_TOKEN_DIM], mask [Q, 13])`` as :meth:`read_with_mask`
        would on a memory whose batch is this one repeated by ``index``
        (``tests/test_m4.py`` checks this), without copying the memory. Read-only.
        """
        dev = self.z.device
        G = self.grid_size
        pose_query = torch.as_tensor(pose_query, device=dev).long()
        index = torch.as_tensor(index, device=dev).long()
        Q = pose_query.shape[0]
        off = _offsets(dev)
        cells_xy = pose_query[:, None, :] + off[None]                       # [Q, 13, 2]
        inside = ((cells_xy >= 0) & (cells_xy < G)).all(-1)
        cell = (cells_xy[..., 1].clamp(0, G - 1) * G + cells_xy[..., 0].clamp(0, G - 1))
        b = index[:, None]
        tw = self.t_written[b, cell]
        mask = inside & (tw >= 0)
        zs = self.z[b, cell] * mask[..., None]
        tq = torch.as_tensor(t, dtype=torch.long, device=dev)
        tq = tq.expand(Q) if tq.dim() == 0 else tq
        age = (tq[:, None] - tw) * mask
        rel = off[None].expand(Q, -1, -1) * mask[..., None]
        return make_memory_tokens(zs, rel, age), mask

    def step(self, predictor, actions_or_none) -> None:   # static memory: nothing moves
        return None


# --------------------------------------------------------------------------- #
# Predictive memory (M6 stretch)
# --------------------------------------------------------------------------- #
STAY_ACTION = 4


class PredictiveMemory(EpisodicMemory):
    """Episodic slots that are rolled forward in time by the world model's own predictor.

    What a slot stores, and why: the predictor's input is a 2-frame context
    ``[(z_{t-1}, a_{t-1}), (z_t, a_t)]``; a single latent cannot say which way the
    light is moving, two consecutive ones can. So each slot keeps

    * ``z``  (``z_cur``): the latent the slot currently stands for (the frame seen
      from that cell when written, then advanced once per env step);
    * ``z_prev``, ``a_prev``, ``prev_valid``: the frame before it and the action
      that led from it to ``z_cur``. At write time these are the agent's previous
      frame (seen from the previous cell) and the action it took, exactly the
      context the predictor saw in training; after the first ``step`` they are
      the slot's own previous latent and STAY.

    Protocol order per env step (``tests/test_m6.py``):
    ``step(predictor, a_{t-1})`` (advance every slot from t-1 to t as if the agent
    had stood still on that cell, and remember ``a_{t-1}``), then
    ``write(z_t, pose_t, t)`` (overwrite the agent's current cell with
    ``z_prev = z_{t-1}``, ``a_prev = a_{t-1}``, ``z = z_t``), then ``read``. The
    slot being overwritten is stepped too and then replaced, which gives the same
    result as not stepping it. Reads are exactly :class:`EpisodicMemory`'s
    (tokens ``[z, dx, dy, age]`` with ``age = t - t_written``, the time of the
    real write), with the advanced latents in place of the stored ones. If
    ``step`` is never called it is identical to :class:`EpisodicMemory`.

    ``step_mem`` chooses what memory tokens the predictor gets while stepping a
    slot: ``"none"`` (K = 0) or ``"self"`` (this memory read at the slot's own
    cell, the slot's own entry with age 0 as in training, where the current cell's
    entry is always the current frame). Chosen on training-split episodes, see
    ``eval/light.py``.

    ``step_only`` (optional ``[B, G*G]`` bool, remedy (a) of the M6 brief) limits
    stepping to the selected slots; ``None`` steps every written slot.
    """

    name = "predictive"

    def __init__(self, grid_size: int = GRID_SIZE, token_dim: int = MEM_TOKEN_DIM, step_mem: str = "none",
                 chunk: int = 8192):
        super().__init__(grid_size, token_dim)
        assert step_mem in ("none", "self")
        self.step_mem = step_mem
        self.chunk = chunk
        self.step_only = None

    def reset(self, batch_size: int, device=None) -> None:
        super().reset(batch_size, device)
        G = self.grid_size
        self.z_prev = torch.zeros(batch_size, G * G, self.z_dim, device=device)
        self.a_prev = torch.full((batch_size, G * G), STAY_ACTION, dtype=torch.long, device=device)
        self.prev_valid = torch.zeros(batch_size, G * G, dtype=torch.bool, device=device)
        self.n_stepped = torch.zeros(batch_size, G * G, dtype=torch.long, device=device)
        self._last_z = None                      # the most recently written frame (per episode)
        self._last_action = None                 # the action passed to the latest step()
        self._t_now = None                       # t of the latest write

    def _ensure(self, z):
        if self.z is None:
            self.reset(z.shape[0], z.device)

    def write(self, z: torch.Tensor, pose: torch.Tensor, t) -> None:
        self._ensure(z)
        dev = self.z.device
        pose = torch.as_tensor(pose, device=dev).long()
        cell = pose[:, 1] * self.grid_size + pose[:, 0]
        b = torch.arange(self.batch_size, device=dev)
        if self._last_z is not None and self._last_action is not None:
            self.z_prev[b, cell] = self._last_z
            self.a_prev[b, cell] = self._last_action
            self.prev_valid[b, cell] = True
        else:                                    # first frame of the episode: no previous frame
            self.z_prev[b, cell] = 0.0
            self.a_prev[b, cell] = STAY_ACTION
            self.prev_valid[b, cell] = False
        self.n_stepped[b, cell] = 0
        super().write(z, pose, t)
        self._last_z = z.detach().to(self.z.dtype).clone()
        self._last_action = None
        self._t_now = self._bt(t, dev).clone()

    @torch.no_grad()
    def step(self, predictor, actions_or_none) -> None:
        """Advance every written slot one env step with the STAY action.

        ``predictor``: a ``WorldModel`` (its ``predict``) or a ``Predictor``.
        ``actions_or_none``: ``[B]`` the action the agent just executed (it is the
        ``a_prev`` the next ``write`` stores); ``None`` when unknown (then the next
        write has no previous frame).
        """
        if self.z is None:
            return
        dev = self.z.device
        B, C = self.batch_size, self.grid_size ** 2
        self._last_action = None if actions_or_none is None else \
            torch.as_tensor(actions_or_none, device=dev).long().reshape(B)
        sel = self.t_written >= 0
        if self.step_only is not None:
            sel = sel & self.step_only.to(dev)
        bi, ci = torch.nonzero(sel, as_tuple=True)
        if bi.numel() == 0:
            return
        fwd = predictor.predict if hasattr(predictor, "predict") else predictor
        t_now = self._t_now if self._t_now is not None else self.t_written.max(1).values
        new = torch.empty(bi.numel(), self.z_dim, device=dev)
        for s in range(0, bi.numel(), self.chunk):
            b, c = bi[s:s + self.chunk], ci[s:s + self.chunk]
            n = b.numel()
            z_hist = torch.stack([self.z_prev[b, c], self.z[b, c]], 1)
            a_hist = torch.stack([self.a_prev[b, c], torch.full_like(c, STAY_ACTION)], 1)
            valid = torch.stack([self.prev_valid[b, c], torch.ones(n, dtype=torch.bool, device=dev)], 1)
            mem = mm = None
            if self.step_mem == "self":
                G = self.grid_size
                pose = torch.stack([c % G, c // G], 1)
                mem, mm = self.read_shared(pose, t_now[b], b)
                own = READ_OFFSETS.index((0, 0))
                mem = mem.clone()
                mem[:, own, -1] = 0.0                                  # own entry: age 0, as in training
            new[s:s + n] = fwd(z_hist, a_hist, valid, mem, mm)
        # Shift the context: (z_prev, a_prev) <- (z, STAY); z <- prediction.
        self.z_prev[bi, ci] = self.z[bi, ci]
        self.a_prev[bi, ci] = STAY_ACTION
        self.prev_valid[bi, ci] = True
        self.z[bi, ci] = new
        self.n_stepped[bi, ci] += 1


def last_visit_table(pos: torch.Tensor, grid_size: int = GRID_SIZE) -> torch.Tensor:
    """``LV[b, t, cell]`` = latest step ``s <= t`` the agent stood on ``cell`` (-1 if never).

    Args:
        pos: ``[B, T+1, 2]`` integer (x, y) poses.
    Returns:
        ``[B, T+1, G*G]`` int16 (episodes are short). Computed on CPU (cummax),
        returned on ``pos.device``.
    """
    dev = pos.device
    p = pos.long().cpu()
    B, Tp1, _ = p.shape
    cell = p[..., 1] * grid_size + p[..., 0]
    M = torch.full((B, Tp1, grid_size * grid_size), -1, dtype=torch.long)
    M.scatter_(2, cell[..., None], torch.arange(Tp1).expand(B, Tp1)[..., None].clone())
    assert Tp1 < 2 ** 15
    return M.cummax(dim=1).values.to(torch.int16).to(dev)


def batched_episodic_tokens(z_ep: torch.Tensor, lv: torch.Tensor, ep_idx: torch.Tensor, t_mem: torch.Tensor,
                            pose_query: torch.Tensor, t_query: torch.Tensor, grid_size: int = GRID_SIZE):
    """Episodic-memory tokens for many queries at once (training / eval).

    Memory content for a query is "everything written at steps <= ``t_mem``" of
    episode ``ep_idx``; it is read at ``pose_query`` with ages measured from
    ``t_query``. Teacher-forced prediction of step t+1 uses ``t_mem = t_query = t``
    and ``pose_query = pose_t``. A training rollout started from real step t0
    uses ``t_mem = t0`` (no frame after t0 enters memory) and, at imagined step
    t, ``pose_query = pose_t`` (true pose) and ``t_query = t``.

    Args:
        z_ep: ``[E, T+1, D]`` latents of whole episodes (detached here).
        lv: ``[E, T+1, G*G]`` from :func:`last_visit_table`.
        ep_idx, t_mem, t_query: ``[...]`` long (same shape ``Q``).
        pose_query: ``[..., 2]`` long.
    Returns:
        tokens ``[..., 13, MEM_TOKEN_DIM]`` and mask ``[..., 13]``; identical to
        :class:`EpisodicMemory` stepped online.
    """
    dev = z_ep.device
    off = _offsets(dev)
    e, slot_t, mask = episodic_slots(lv, ep_idx, t_mem, pose_query, grid_size)
    zs = z_ep.detach()[e, slot_t.clamp(min=0)] * mask[..., None]
    age = (t_query.long()[..., None] - slot_t) * mask
    rel = off.expand(*slot_t.shape, 2) * mask[..., None]
    return make_memory_tokens(zs, rel, age), mask


def episodic_slots(lv: torch.Tensor, ep_idx: torch.Tensor, t_mem: torch.Tensor, pose_query: torch.Tensor,
                   grid_size: int = GRID_SIZE):
    """Which stored frame each of the 13 read slots holds: ``(episode [..., 13],
    frame step [..., 13] (-1 = empty), mask [..., 13])``. See :func:`batched_episodic_tokens`."""
    G = grid_size
    off = _offsets(lv.device)
    cells_xy = pose_query.long()[..., None, :] + off                    # [..., 13, 2]
    inside = ((cells_xy >= 0) & (cells_xy < G)).all(-1)
    cell = cells_xy[..., 1].clamp(0, G - 1) * G + cells_xy[..., 0].clamp(0, G - 1)
    e = ep_idx.long()[..., None].expand_as(cell)
    tm = t_mem.long()[..., None].expand_as(cell)
    slot_t = lv[e, tm, cell].long()                                     # [..., 13]
    mask = inside & (slot_t >= 0)
    return e, torch.where(mask, slot_t, torch.full_like(slot_t, -1)), mask


def build_memory(name: str):
    if name == "none":
        return NoMemory()
    if name == "episodic":
        return EpisodicMemory()
    # "predictive" (M6) is constructed directly as PredictiveMemory(step_mem=...): it needs
    # the predictor at every step and is not a training-time memory here.
    raise NotImplementedError(f"memory '{name}' is not implemented yet")
