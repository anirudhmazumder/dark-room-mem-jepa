"""JEPA world model: encoder + predictor (+ memory), SIGReg, rollouts.

Training objective (LeWM-style, end to end from pixels, no stop-gradient):

    L = MSE(z_hat_{t+1}, z_{t+1})                     teacher-forced, one step
      + w_roll * MSE over steps 2..K of a K-step open-loop rollout
      + lambda * SIGReg(z)                            Gaussian regulariser on latents
      + w_content * MSE(content_head(z), cell_means(obs))   optional (DECISIONS D9)

The content term is a departure from pure JEPA: a small decoder from z to the
observation's own per-cell mean colour (5x5 cells x RGB = 75 targets in [0, 1],
computed from the pixels the encoder just saw, no ground truth). Without memory,
content entering the flashlight is unpredictable from (z, action), so the pure
loss teaches the encoder to drop it; this term keeps it in z. With
``content_head=None`` (what ``--w-content 0`` builds) the model and loss are
exactly the pure recipe.

SIGReg (LeJEPA / LeWM): project the batch of latents onto random unit directions
and compare each 1-D empirical characteristic function to that of N(0, 1) with the
Epps-Pulley statistic (Gaussian-weighted integral over t), averaged over
directions.
"""

from __future__ import annotations

import torch
from torch import nn

from brain.encoder import Z_DIM, Encoder
from brain.memory import MEM_TOKEN_DIM
from brain.predictor import Predictor


def sigreg(z: torch.Tensor, n_proj: int = 256, n_knots: int = 17, t_max: float = 5.0,
           generator: torch.Generator | None = None) -> torch.Tensor:
    """Epps-Pulley Gaussianity statistic of ``z`` ``[N, D]``, averaged over random 1-D projections.

    ``EP = N * \\int w(t) |phi_N(t) - exp(-t^2/2)|^2 dt`` with ``w(t) = exp(-t^2/2)``,
    integrated by the trapezoid rule on ``[-t_max, t_max]`` (the integrand is even,
    so only ``t >= 0`` is evaluated and doubled). Under H0 (z ~ N(0, I)) each
    statistic is O(1) regardless of N; for collapsed latents it grows like N.
    """
    N, D = z.shape
    A = torch.randn(D, n_proj, device=z.device, generator=generator)
    A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                                   # [N, M]
    t = torch.linspace(0.0, t_max, n_knots, device=z.device)    # [T]
    tp = p[..., None] * t                                       # [N, M, T]
    re = torch.cos(tp).mean(0)                                  # [M, T]
    im = torch.sin(tp).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    dt = t_max / (n_knots - 1)
    trap = torch.full_like(t, dt)
    trap[0] = trap[-1] = dt / 2
    integral = 2.0 * (err * w * trap).sum(-1)                   # [M]
    return N * integral.mean()


CELL_PX = 4
VIEW_CELLS = 5
N_CONTENT = VIEW_CELLS * VIEW_CELLS * 3        # 75 per-cell mean-colour targets


def content_targets(obs: torch.Tensor, cell: int = CELL_PX) -> torch.Tensor:
    """Per-cell mean colour of the observation itself: ``[..., H, W, 3]`` (0..255) -> ``[..., 75]`` in [0, 1].

    Ordered (row, col, channel), row-major over the 5x5 view. Uses only the pixels
    the encoder sees.
    """
    lead = obs.shape[:-3]
    H, W, C = obs.shape[-3:]
    x = obs.reshape(*lead, H // cell, cell, W // cell, cell, C).float() / 255.0
    return x.mean(dim=(-4, -2)).reshape(*lead, (H // cell) * (W // cell) * C)


def build_content_head(kind: str | None, z_dim: int, hidden: int = 128) -> nn.Module | None:
    if kind is None or kind == "none":
        return None
    if kind == "linear":
        return nn.Linear(z_dim, N_CONTENT)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, N_CONTENT))
    raise ValueError(f"unknown content head {kind!r}")


class WorldModel(nn.Module):
    def __init__(self, z_dim: int = Z_DIM, enc_width: int = 64, enc_hidden: int = 256,
                 d_model: int = 128, n_layers: int = 2, n_heads: int = 4, d_ff: int = 256,
                 history: int = 2, mem_dim: int | None = None, memory: str = "none",
                 content_head: str | None = None, content_hidden: int = 128):
        super().__init__()
        if mem_dim is None:
            mem_dim = z_dim + (MEM_TOKEN_DIM - Z_DIM)     # memory token = [z, dx, dy, age]
        self.config = dict(z_dim=z_dim, enc_width=enc_width, enc_hidden=enc_hidden, d_model=d_model,
                           n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, history=history,
                           mem_dim=mem_dim, memory=memory, content_head=content_head,
                           content_hidden=content_hidden)
        self.history = history
        self.encoder = Encoder(z_dim, enc_width, enc_hidden)
        self.predictor = Predictor(z_dim, d_model, n_layers, n_heads, d_ff, history, mem_dim)
        # Built last so the encoder/predictor initialisation is identical with or without it.
        self.content = build_content_head(content_head, z_dim, content_hidden)

    # ------------------------------------------------------------------ #
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """``[..., 20, 20, 3]`` uint8 -> ``[..., z_dim]``."""
        return self.encoder(obs)

    def predict(self, z_hist, a_hist, hist_valid=None, mem=None, mem_mask=None) -> torch.Tensor:
        """One step: see :meth:`Predictor.forward`."""
        return self.predictor(z_hist, a_hist, hist_valid, mem, mem_mask)

    def rollout(self, z_ctx: torch.Tensor, a_ctx: torch.Tensor, actions: torch.Tensor,
                ctx_valid: torch.Tensor | None = None, mem_fn=None) -> torch.Tensor:
        """Open-loop multi-step imagination in latent space.

        Args:
            z_ctx: ``[B, H, D]`` the last H latents (oldest first; ``z_ctx[:, -1]`` = now).
            a_ctx: ``[B, H-1]`` actions taken between the context frames.
            actions: ``[B, S]`` future actions; ``actions[:, 0]`` is taken from "now".
            ctx_valid: ``[B, H]`` bool validity of the context frames (default all valid).
            mem_fn: optional ``mem_fn(k, z_now) -> tokens`` or ``(tokens, mask)``,
                called before imagined step k (k = 0..S-1) with the current
                (imagined) latent, so a planner can read memory at imagined poses.
        Returns:
            ``[B, S, D]`` imagined latents ``z_hat_{t+1} .. z_hat_{t+S}``.
        """
        B, H, D = z_ctx.shape
        zs = list(z_ctx.unbind(1))
        acts = list(a_ctx.unbind(1))
        valid = list((ctx_valid if ctx_valid is not None
                      else torch.ones(B, H, dtype=torch.bool, device=z_ctx.device)).unbind(1))
        outs = []
        for k in range(actions.shape[1]):
            z_hist = torch.stack(zs[-H:], 1)
            a_hist = torch.stack(acts[-(H - 1):] + [actions[:, k]], 1) if H > 1 else actions[:, k:k + 1]
            v_hist = torch.stack(valid[-H:], 1)
            mem = mem_mask = None
            if mem_fn is not None:
                r = mem_fn(k, zs[-1])
                mem, mem_mask = r if isinstance(r, tuple) else (r, None)
            z_next = self.predict(z_hist, a_hist, v_hist, mem, mem_mask)
            outs.append(z_next)
            zs.append(z_next)
            acts.append(actions[:, k])
            valid.append(torch.ones(B, dtype=torch.bool, device=z_ctx.device))
        return torch.stack(outs, 1)

    def predict_episodes(self, z: torch.Tensor, actions: torch.Tensor, mem_tokens: torch.Tensor | None = None,
                         mem_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Teacher-forced one-step predictions along whole episodes.

        Args:
            z: ``[B, T+1, D]`` encoded frames from the episode start.
            actions: ``[B, T]``.
            mem_tokens / mem_mask: optional ``[B, T, K, mem_dim]`` / ``[B, T, K]``:
                the memory read used to predict ``z[:, t+1]`` (built from frames
                ``<= t`` only, e.g. ``brain.memory.batched_episodic_tokens``).
                None = no memory (the M2 behaviour).
        Returns:
            ``[B, T, D]``: entry t predicts ``z[:, t+1]`` from ``(z_{t-1}, a_{t-1}), (z_t, a_t)``
            (the t-1 slot is a pad at t = 0).
        """
        assert self.history == 2
        B, Tp1, D = z.shape
        T = Tp1 - 1
        prev = torch.cat([z[:, :1], z[:, :T - 1]], 1)
        prev_a = torch.cat([actions[:, :1], actions[:, :T - 1]], 1)
        valid = torch.ones(B, T, 2, dtype=torch.bool, device=z.device)
        valid[:, 0, 0] = False
        zh = torch.stack([prev, z[:, :T]], 2).reshape(B * T, 2, D)
        ah = torch.stack([prev_a, actions], 2).reshape(B * T, 2)
        mem = mm = None
        if mem_tokens is not None:
            mem = mem_tokens.reshape(B * T, *mem_tokens.shape[2:])
            mm = None if mem_mask is None else mem_mask.reshape(B * T, -1)
        return self.predict(zh, ah, valid.reshape(B * T, 2), mem, mm).reshape(B, T, D)

    # ------------------------------------------------------------------ #
    def sequence_loss(self, obs: torch.Tensor, actions: torch.Tensor, prev_valid: torch.Tensor,
                      rollout_k: int = 3, w_roll: float = 0.5, sigreg_lambda: float = 0.1,
                      n_proj: int = 256, mem_tokens: torch.Tensor | None = None,
                      mem_mask: torch.Tensor | None = None, w_content: float = 0.0,
                      roll_mem_tokens: torch.Tensor | None = None, roll_mem_mask: torch.Tensor | None = None) -> dict:
        """Loss on a batch of windows (history H = 2).

        Args:
            obs: ``[B, L+2, 20, 20, 3]`` frames ``f_0 .. f_{L+1}``; ``f_0`` is the
                frame *before* the window (history only, may be invalid).
            actions: ``[B, L+1]``; ``actions[:, j]`` is taken at ``f_j``.
            prev_valid: ``[B]`` bool, False when ``f_0`` does not exist (window starts
                at the first frame of the episode; ``f_0`` is then a dummy copy).
            mem_tokens / mem_mask: optional ``[B, L, K, mem_dim]`` / ``[B, L, K]``
                memory read for each prediction position (M3). Position i predicts
                ``f_{i+2}`` from "now" ``f_{i+1}``; its read must use frames <= ``f_{i+1}``.
            roll_mem_tokens / roll_mem_mask: ``[B, S, K-1, Km, mem_dim]`` / ``[B, S, K-1, Km]``
                with ``S = L - rollout_k + 1``: the memory read at imagined step k
                of the rollout started from window frame ``f_j`` (j = 1..S), which
                predicts ``f_{j+2+k}``. Must be given when ``mem_tokens`` is (the
                memory model's rollouts read memory too, DECISIONS D8 / M3).
            w_content: weight of the content term (needs a content head; 0 = pure JEPA,
                the term is then not computed at all).
        Returns:
            dict with ``loss`` and its terms (detached floats under ``*_val``).
        """
        assert self.history == 2, "sequence_loss is written for history H = 2"
        B, Lp2 = obs.shape[:2]
        L = Lp2 - 2
        z = self.encode(obs)                                         # [B, L+2, D]
        D = z.shape[-1]
        dev = z.device

        # Teacher-forced one-step predictions for targets f_2 .. f_{L+1}.
        z_hist = torch.stack([z[:, 0:L], z[:, 1:L + 1]], 2)          # [B, L, 2, D]
        a_hist = torch.stack([actions[:, 0:L], actions[:, 1:L + 1]], 2)
        valid = torch.ones(B, L, 2, dtype=torch.bool, device=dev)
        valid[:, 0, 0] = prev_valid
        mem = mm = None
        if mem_tokens is not None:
            mem = mem_tokens.reshape(B * L, *mem_tokens.shape[2:])
            mm = None if mem_mask is None else mem_mask.reshape(B * L, -1)
        pred = self.predict(z_hist.reshape(B * L, 2, D), a_hist.reshape(B * L, 2),
                            valid.reshape(B * L, 2), mem, mm).reshape(B, L, D)
        target = z[:, 2:]
        pred_loss = (pred - target).pow(2).mean()

        # Short open-loop rollouts from every start that fits (reading memory at
        # every imagined step when the model has memory). Step 1 of
        # a rollout from start j is the teacher-forced prediction of f_{j+1}, so we
        # reuse it and imagine steps 2..K with K-1 further predictor calls.
        roll_loss = torch.zeros((), device=dev)
        K = rollout_k
        if K >= 2 and w_roll > 0 and L >= K:
            S = L - K + 1                                            # starts j = 1 .. S
            z_ctx = torch.stack([z[:, 1:S + 1], pred[:, 0:S]], 2).reshape(B * S, 2, D)
            a_ctx = actions[:, 1:S + 1].reshape(B * S, 1)
            fut = torch.stack([actions[:, 2 + k:S + 2 + k] for k in range(K - 1)], 2).reshape(B * S, K - 1)
            mem_fn = None
            if mem_tokens is not None:
                assert roll_mem_tokens is not None, "a memory model's rollouts must read memory"
                assert roll_mem_tokens.shape[:3] == (B, S, K - 1), roll_mem_tokens.shape
                rm = roll_mem_tokens.reshape(B * S, K - 1, *roll_mem_tokens.shape[3:])
                rmm = None if roll_mem_mask is None else roll_mem_mask.reshape(B * S, K - 1, -1)

                def mem_fn(k, z_now):
                    return rm[:, k], (None if rmm is None else rmm[:, k])
            imag = self.rollout(z_ctx, a_ctx, fut, mem_fn=mem_fn).reshape(B, S, K - 1, D)
            tgt = torch.stack([z[:, 3 + k:S + 3 + k] for k in range(K - 1)], 2)
            roll_loss = (imag - tgt).pow(2).mean()

        # SIGReg on all distinct latents in the batch.
        flat = z.reshape(-1, D)
        sig = sigreg(flat, n_proj=n_proj)
        loss = pred_loss + w_roll * roll_loss + sigreg_lambda * sig
        content_loss = torch.zeros((), device=dev)
        if w_content > 0:
            if self.content is None:
                raise ValueError("w_content > 0 needs a model built with content_head")
            content_loss = (self.content(flat) - content_targets(obs).reshape(-1, N_CONTENT)).pow(2).mean()
            loss = loss + w_content * content_loss
        return {"loss": loss, "pred": pred_loss.detach(), "roll": roll_loss.detach(), "sigreg": sig.detach(),
                "content": content_loss.detach()}

    # ------------------------------------------------------------------ #
    def save(self, path: str, extra: dict | None = None) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load(cls, path: str, map_location="cpu") -> "WorldModel":
        ck = torch.load(path, map_location=map_location, weights_only=True)
        m = cls(**ck["config"])   # older checkpoints lack content_head -> None
        m.load_state_dict(ck["state_dict"])
        m.extra = ck.get("extra", {})
        return m


def copy_last_baseline(z_t: torch.Tensor) -> torch.Tensor:
    """The trivial predictor: ``z_hat_{t+1} = z_t``."""
    return z_t


__all__ = ["WorldModel", "sigreg", "copy_last_baseline", "content_targets", "N_CONTENT"]
