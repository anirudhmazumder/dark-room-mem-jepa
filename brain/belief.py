"""Belief-map decoder (M5): a visualisation tool, trained after the world model.

    python -m brain.belief --ckpt checkpoints/wm_episodic.pt   ->  checkpoints/belief_episodic.pt
    python -m brain.belief --ckpt checkpoints/wm_none.pt       ->  checkpoints/belief_none.pt

A small MLP maps **one frozen latent** ``z`` to its 5x5 view, one class per cell
(floor, wall, rug A/B/C, key, outside the grid). It is trained on latents the
frozen encoder produces from ``data/train.npz`` (computed under ``no_grad`` and
detached before training, so no gradient can reach the world model) and scored
on ``data/val.npz``. The per-cell labels come from the game's ground truth; that
is fine for an offline readout that only draws pictures, and the decoder never
feeds anything back into the agent.

:func:`held_entries` lists the latents an agent actually holds at this moment
(memory on: every written memory slot plus the current view; memory off / no
memory model: the frames in its 2-frame context). :func:`assemble_belief`
decodes each one and paints its 5x5 cells at the pose it was stored with,
oldest first so newer entries win. Cells nothing held covers stay ``UNKNOWN``.
The believed key cell comes from the agent's own key detector (``brain.heads``)
applied to the same held latents.

``results/belief_<model>.json`` records the held-out accuracies.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

import numpy as np

from brain.device import get_device  # sets OMP / MPS-fallback env vars before torch import

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from brain.heads import NO_KEY  # noqa: E402
from brain.world_model import WorldModel  # noqa: E402

VIEW = 5
R = VIEW // 2
# Same class codes as eval.probes (kept literal here so the demo does not import eval).
CELL_FLOOR, CELL_WALL, CELL_RUG_A, CELL_RUG_B, CELL_RUG_C, CELL_KEY, CELL_OUTSIDE = range(7)
N_CLASSES = 7
CLASS_NAMES = ("floor", "wall", "rug_a", "rug_b", "rug_c", "key", "outside")
UNKNOWN = -1


def default_belief_path(ckpt: str) -> str:
    """``checkpoints/wm_episodic.pt -> checkpoints/belief_episodic.pt``."""
    d, b = os.path.split(ckpt)
    name = b[3:] if b.startswith("wm_") else b
    return os.path.join(d, "belief_" + name)


class BeliefDecoder(nn.Module):
    """``z [..., D] -> logits [..., 5, 5, 7]`` (per view cell)."""

    def __init__(self, z_dim: int = 64, hidden: int = 256):
        super().__init__()
        self.config = dict(z_dim=z_dim, hidden=hidden)
        self.register_buffer("mu", torch.zeros(z_dim))
        self.register_buffer("sd", torch.ones(z_dim))
        self.net = nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, VIEW * VIEW * N_CLASSES))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.net((z - self.mu) / self.sd)
        return out.reshape(*z.shape[:-1], VIEW, VIEW, N_CLASSES)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """``[..., D] -> [..., 5, 5]`` long class per cell."""
        return self(z).argmax(-1)

    def save(self, path: str, extra: dict | None = None) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load(cls, path: str, map_location="cpu") -> "BeliefDecoder":
        ck = torch.load(path, map_location=map_location, weights_only=True)
        m = cls(**ck["config"])
        m.load_state_dict(ck["state_dict"])
        m.extra = ck.get("extra", {})
        return m.eval()


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def fit_decoder(z: torch.Tensor, labels: torch.Tensor, epochs: int = 10, batch: int = 256, seed: int = 0,
                hidden: int = 256, log=print) -> BeliefDecoder:
    """Train a decoder on latents ``z [M, D]`` and per-cell labels ``[M, 5, 5]``.

    ``z`` is detached and copied to CPU first: whatever produced it, no gradient
    can flow back into it (``tests/test_m5.py`` checks this).
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    z = z.detach().float().cpu().clone()
    y = torch.as_tensor(labels).long().cpu()
    D = z.shape[-1]
    dec = BeliefDecoder(D, hidden)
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
            loss = F.cross_entropy(dec(z[idx]).reshape(-1, N_CLASSES), y[idx].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
        log(f"  epoch {ep + 1:2d}  per-cell CE {tot / spe:.4f}")
    return dec.eval()


@torch.no_grad()
def score_decoder(dec: BeliefDecoder, z: torch.Tensor, labels: np.ndarray) -> dict:
    pred = torch.cat([dec.decode(z[i:i + 8192]) for i in range(0, len(z), 8192)]).numpy()
    y = np.asarray(labels)
    ok = pred == y
    per_class = {}
    for c, name in enumerate(CLASS_NAMES):
        m = y == c
        per_class[name] = {"recall": float(ok[m].mean()) if m.any() else None, "n": int(m.sum()),
                           "precision": float((y[pred == c] == c).mean()) if (pred == c).any() else None}
    in_grid = y != CELL_OUTSIDE
    non_floor = in_grid & (y != CELL_FLOOR)
    content = (y == CELL_KEY) | (y == CELL_RUG_A) | (y == CELL_RUG_B) | (y == CELL_RUG_C)
    vals, counts = np.unique(y, return_counts=True)
    return {
        "per_cell_acc": float(ok.mean()),
        "per_cell_acc_in_grid": float(ok[in_grid].mean()),
        "acc_non_floor_in_grid_cells": float(ok[non_floor].mean()),
        "acc_rug_or_key_cells": float(ok[content].mean()) if content.any() else None,
        "whole_view_exact": float(ok.reshape(len(y), -1).all(1).mean()),
        "majority_class_baseline": float(counts.max() / counts.sum()),
        "per_class": per_class, "n_frames": int(len(y)),
    }


# --------------------------------------------------------------------------- #
# Belief-map assembly (used by the demo)
# --------------------------------------------------------------------------- #
@dataclass
class Held:
    """The latents an agent holds right now, each with the pose and step it was stored at."""
    z: torch.Tensor          # [M, D]
    pose: np.ndarray         # [M, 2] (x, y)
    t: np.ndarray            # [M]
    source: str              # "memory" or "context"


@torch.no_grad()
def held_entries(agent, prev_pose=None) -> Held:
    """What ``agent`` (a single-episode :class:`brain.agent.Agent`) holds at this moment.

    * Memory model with memory reads on: every written memory slot (one per
      cell, at its stored pose and step) plus the current view's latent at the
      current pose.
    * Otherwise (no-memory model, or memory reads off): the frames in the 2-frame
      context. The older frame's pose is not stored by the agent, so the caller
      passes the pose it gave ``observe`` one step earlier (``prev_pose``); if it
      is ``None`` only the current frame is shown.
    """
    assert agent.B == 1, "held_entries is for single-episode agents"
    D = agent.z_hist.shape[-1]
    zs, poses, ts = [], [], []
    t_now = int(agent.t[0])
    pose_now = agent.pose[0].cpu().numpy()
    if agent.has_memory and agent.use_memory and agent.memory is not None and agent.memory.z is not None:
        tw = agent.memory.t_written[0].cpu()
        cells = torch.nonzero(tw >= 0).flatten()
        G = agent.memory.grid_size
        if len(cells):
            zs.append(agent.memory.z[0, cells].cpu())
            poses.append(np.stack([(cells % G).numpy(), (cells // G).numpy()], 1))
            ts.append(tw[cells].numpy())
        source = "memory"
    else:
        if bool(agent.valid[0, 0]) and prev_pose is not None:
            zs.append(agent.z_hist[0, 0:1].cpu())
            poses.append(np.asarray(prev_pose).reshape(1, 2))
            ts.append(np.array([t_now - 1]))
        source = "context"
    already = any(((p == pose_now).all(1) & (t == t_now)).any() for p, t in zip(poses, ts))
    if t_now >= 0 and bool(agent.valid[0, 1]) and not already:     # memory usually holds it already
        zs.append(agent.z_hist[0, 1:2].cpu())
        poses.append(pose_now.reshape(1, 2))
        ts.append(np.array([t_now]))
    if not zs:
        return Held(torch.zeros(0, D), np.zeros((0, 2), np.int64), np.zeros(0, np.int64), source)
    z = torch.cat(zs)
    pose = np.concatenate(poses).astype(np.int64)
    t = np.concatenate(ts).astype(np.int64)
    order = np.argsort(t, kind="stable")          # oldest first: newer entries paint on top
    return Held(z[order], pose[order], t[order], source)


@torch.no_grad()
def assemble_belief(decoder: BeliefDecoder, held: Held, grid_size: int = 12, heads=None) -> dict:
    """Paint every held latent's decoded 5x5 view at its stored pose.

    Returns ``{"grid": [G, G] int (class or UNKNOWN), "age": [G, G] int (step the
    painted entry was stored, -1 if unknown), "key": (x, y) or None, "n_held": M}``.
    ``key`` is the agent's believed key cell: the newest held latent on which the
    key detector (``heads``) says the key is in view, at that latent's pose plus the
    detected offset.
    """
    G = grid_size
    grid = np.full((G, G), UNKNOWN, np.int64)
    age = np.full((G, G), -1, np.int64)
    M = len(held.t)
    key = None
    if M == 0:
        return {"grid": grid, "age": age, "key": None, "n_held": 0}
    views = decoder.decode(held.z.float()).cpu().numpy()            # [M, 5, 5]
    for m in range(M):
        x0, y0 = int(held.pose[m, 0]) - R, int(held.pose[m, 1]) - R
        for dy in range(VIEW):
            for dx in range(VIEW):
                x, y = x0 + dx, y0 + dy
                if 0 <= x < G and 0 <= y < G and views[m, dy, dx] != CELL_OUTSIDE:
                    grid[y, x] = views[m, dy, dx]
                    age[y, x] = held.t[m]
    if heads is not None:
        cls = heads.key_logits(held.z.float()).argmax(-1).cpu().numpy()
        for m in range(M - 1, -1, -1):                                 # newest first
            if cls[m] != NO_KEY:
                kx = int(held.pose[m, 0]) + int(cls[m] % VIEW) - R
                ky = int(held.pose[m, 1]) + int(cls[m] // VIEW) - R
                if 0 <= kx < G and 0 <= ky < G:
                    key = (kx, ky)
                    break
    return {"grid": grid, "age": age, "key": key, "n_held": M}


# --------------------------------------------------------------------------- #
def main(argv=None):
    from brain.heads import encode_split
    from eval.probes import view_cell_labels

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None, help="default: checkpoints/belief_<model>.pt")
    ap.add_argument("--results", default=None, help="default: results/belief_<model>.json")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    device = get_device(args.device)
    model = WorldModel.load(args.ckpt).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mem = model.config["memory"]
    out = args.out or default_belief_path(args.ckpt)
    res = args.results or os.path.join("results", f"belief_{mem}.json")
    # Materialise the npz arrays once (indexing an NpzFile re-reads the array on every access).
    keys = ("obs", "agent_pos", "seeds", "spawn_near_key")
    with np.load(os.path.join(args.data, "train.npz")) as f:
        tr = {k: f[k] for k in keys}
    with np.load(os.path.join(args.data, "val.npz")) as f:
        va = {k: f[k] for k in keys}
    z_tr = encode_split(model, tr["obs"], device)
    z_va = encode_split(model, va["obs"], device)
    lab_tr, mm_tr = view_cell_labels(tr)
    lab_va, mm_va = view_cell_labels(va)
    assert mm_tr == 0 and mm_va == 0, f"label rebuild mismatches: train {mm_tr}, val {mm_va}"
    D = z_tr.shape[-1]
    print(f"model {args.ckpt} (memory={mem}); encoded train {tuple(z_tr.shape)} val {tuple(z_va.shape)} "
          f"and rebuilt labels in {time.time() - t0:.1f}s")
    dec = fit_decoder(z_tr.reshape(-1, D), torch.from_numpy(lab_tr.reshape(-1, VIEW, VIEW)),
                      epochs=args.epochs, seed=args.seed)
    sc_va = score_decoder(dec, z_va.reshape(-1, D), lab_va.reshape(-1, VIEW, VIEW))
    sc_tr = score_decoder(dec, z_tr.reshape(-1, D)[::5], lab_tr.reshape(-1, VIEW, VIEW)[::5])
    n_params = sum(p.numel() for p in dec.parameters())
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    dec.save(out, extra={"world_model": args.ckpt, "args": vars(args)})
    obj = {"world_model": args.ckpt, "memory": mem, "belief_ckpt": out, "params": n_params,
           "train_split": os.path.join(args.data, "train.npz"), "heldout_split": os.path.join(args.data, "val.npz"),
           "inputs": "one frozen encoder latent (no gradient into the world model)",
           "labels": "per-cell class of the 5x5 view from the game's ground truth (visualisation target only)",
           "classes": list(CLASS_NAMES), "heldout": sc_va, "train_every_5th_frame": sc_tr,
           "seconds": time.time() - t0}
    os.makedirs(os.path.dirname(res) or ".", exist_ok=True)
    with open(res, "w") as f:
        json.dump(obj, f, indent=1)
    pc = sc_va["per_class"]
    print(f"held-out per-cell accuracy {sc_va['per_cell_acc']:.4f} (majority class {sc_va['majority_class_baseline']:.3f}); "
          f"in-grid {sc_va['per_cell_acc_in_grid']:.4f}; non-floor cells {sc_va['acc_non_floor_in_grid_cells']:.4f}; "
          f"rug/key cells {sc_va['acc_rug_or_key_cells']:.4f}; whole view exact {sc_va['whole_view_exact']:.4f}")
    print("  recall per class: " + ", ".join(f"{k} {v['recall']:.3f} (n={v['n']})" for k, v in pc.items()
                                              if v["recall"] is not None))
    print(f"decoder params {n_params:,}; saved {out} and {res} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
