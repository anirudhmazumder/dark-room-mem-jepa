"""M6 readouts for the moving light, all on frozen latents (no gradient into the world model).

* :func:`light_offset_labels`: the light's offset class in the 5x5 view
  (``(dy+2)*5 + (dx+2)``) or ``NO_LIGHT`` (= 25). Same layout as the key classes.
* :class:`LightProbe`: a linear multinomial-logistic probe ``z -> 26`` (the M6
  content probe, and the readout used to say "where the light is" for every
  latent a memory holds). Labels come from the game, as for every probe here.
* :func:`light_view_labels` / :func:`current_view_labels`: per-cell classes of a
  5x5 view including a ``LIGHT`` class, for the belief decoder used to measure
  drift and to draw the M6 GIF.
* :class:`LightDecoder`: one frozen latent -> per-cell class of its 5x5 view
  (8 classes). A visualisation / measurement tool, trained after the world model.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

VIEW = 5
R = VIEW // 2
N_OFF = VIEW * VIEW
NO_LIGHT = N_OFF                     # class 25
# Per-cell classes for the decoder: the M5 seven plus the light.
CELL_FLOOR, CELL_WALL, CELL_RUG_A, CELL_RUG_B, CELL_RUG_C, CELL_KEY, CELL_OUTSIDE, CELL_LIGHT = range(8)
N_CELL = 8


def light_offset_labels(light_pos: np.ndarray, agent_pos: np.ndarray) -> np.ndarray:
    d = light_pos.astype(np.int64) - agent_pos.astype(np.int64)
    inside = (np.abs(d) <= R).all(-1)
    return np.where(inside, (d[..., 1] + R) * VIEW + (d[..., 0] + R), NO_LIGHT)


def offset_xy(cls: np.ndarray) -> np.ndarray:
    return np.stack([cls % VIEW - R, cls // VIEW - R], -1)


class LightProbe(nn.Module):
    """Standardise -> linear -> 26 logits. Fit with L-BFGS on CPU (unweighted, so the
    probabilities stay calibrated for "most confident vote")."""

    def __init__(self, z_dim: int = 64):
        super().__init__()
        self.register_buffer("mu", torch.zeros(z_dim))
        self.register_buffer("sd", torch.ones(z_dim))
        self.lin = nn.Linear(z_dim, N_OFF + 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.lin((z.float() - self.mu) / self.sd)

    @torch.no_grad()
    def prob(self, z: torch.Tensor) -> torch.Tensor:
        return self(z).softmax(-1)

    @classmethod
    def fit(cls, z: torch.Tensor, y: np.ndarray, l2: float = 1e-4, iters: int = 300) -> "LightProbe":
        z = z.detach().float().cpu()
        p = cls(z.shape[-1])
        p.mu.copy_(z.mean(0))
        p.sd.copy_(z.std(0) + 1e-6)
        X = (z - p.mu) / p.sd
        yy = torch.as_tensor(np.asarray(y), dtype=torch.long)
        torch.manual_seed(0)
        opt = torch.optim.LBFGS(p.lin.parameters(), lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(p.lin(X), yy) + l2 * p.lin.weight.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return p.eval()


def static_code_map(env) -> np.ndarray:
    """``(G+4, G+4)`` per-cell class map of an env's static content, padded with OUTSIDE."""
    from game import render as Rr

    g = env.grid_size
    code = np.full((g + 2 * R, g + 2 * R), CELL_OUTSIDE, np.int64)
    c = env.cells.astype(np.int64)
    m = np.full_like(c, CELL_FLOOR)
    m[c == Rr.WALL] = CELL_WALL
    m[c == Rr.RUG_A] = CELL_RUG_A
    m[c == Rr.RUG_B] = CELL_RUG_B
    m[c == Rr.RUG_C] = CELL_RUG_C
    m[c == Rr.KEY] = CELL_KEY
    code[R:-R, R:-R] = m
    return code


def current_view_labels(code: np.ndarray, pose, light_pos) -> np.ndarray:
    """``[5, 5]`` true classes of the view from ``pose`` with the light at ``light_pos``."""
    x, y = int(pose[0]), int(pose[1])
    v = code[y:y + VIEW, x:x + VIEW].copy()
    dx, dy = int(light_pos[0]) - x, int(light_pos[1]) - y
    if abs(dx) <= R and abs(dy) <= R:
        v[dy + R, dx + R] = CELL_LIGHT
    return v


def episode_codes(d: dict) -> list[np.ndarray]:
    """Static code maps of every episode of a light dataset (rebuilt from the seeds)."""
    from game.dark_room import DarkRoom

    out = []
    for i in range(len(d["seeds"])):
        env = DarkRoom(seed=int(d["seeds"][i]), spawn_near_key=bool(d["spawn_near_key"][i]),
                       pickup_enabled=False, moving_light=True)
        env.reset()
        assert [tuple(c) for c in env.light_track] == [tuple(c) for c in d["light_track"][i]]
        out.append(static_code_map(env))
    return out


def light_view_labels(d: dict, codes: list[np.ndarray] | None = None) -> np.ndarray:
    """``[N, T+1, 5, 5]`` per-cell classes (with the light) of every stored frame."""
    codes = codes or episode_codes(d)
    N, T1 = d["agent_pos"].shape[:2]
    lab = np.zeros((N, T1, VIEW, VIEW), np.int64)
    for i in range(N):
        for t in range(T1):
            lab[i, t] = current_view_labels(codes[i], d["agent_pos"][i, t], d["light_pos"][i, t])
    return lab


class LightDecoder(nn.Module):
    """``z [..., D] -> logits [..., 5, 5, 8]``."""

    def __init__(self, z_dim: int = 64, hidden: int = 256):
        super().__init__()
        self.config = dict(z_dim=z_dim, hidden=hidden)
        self.register_buffer("mu", torch.zeros(z_dim))
        self.register_buffer("sd", torch.ones(z_dim))
        self.net = nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, VIEW * VIEW * N_CELL))

    def forward(self, z):
        return self.net((z.float() - self.mu) / self.sd).reshape(*z.shape[:-1], VIEW, VIEW, N_CELL)

    @torch.no_grad()
    def decode(self, z):
        return self(z).argmax(-1)

    @classmethod
    def fit(cls, z: torch.Tensor, labels: np.ndarray, epochs: int = 10, batch: int = 256, seed: int = 0,
            log=print) -> "LightDecoder":
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        z = z.detach().float().cpu().clone()
        y = torch.as_tensor(labels).long().reshape(-1, VIEW, VIEW)
        dec = cls(z.shape[-1])
        dec.mu.copy_(z.mean(0))
        dec.sd.copy_(z.std(0) + 1e-6)
        opt = torch.optim.AdamW(dec.parameters(), lr=2e-3, weight_decay=1e-4)
        M = len(z)
        spe = max(1, M // batch)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * spe)
        for ep in range(epochs):
            perm = torch.randperm(M, generator=g)
            tot = 0.0
            for i in range(spe):
                idx = perm[i * batch:(i + 1) * batch]
                loss = F.cross_entropy(dec(z[idx]).reshape(-1, N_CELL), y[idx].reshape(-1))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss.detach())
            log(f"  decoder epoch {ep + 1:2d}  per-cell CE {tot / spe:.4f}")
        return dec.eval()
